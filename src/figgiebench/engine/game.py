"""The deterministic event-driven Figgie engine.

Time is a logical simulation clock, not wall-clock. Decision opportunities are drawn
from a seeded scheduler, actions may be delayed by a configurable latency, and the
whole round is a pure function of ``(seed, config, agent behaviour)``. Agents are
awaited one at a time in event order, which is what makes a game with stochastic
baselines byte-for-byte reproducible.

Concurrency lives one level up: :mod:`figgiebench.runner` runs many games at once, so
LLM latency overlaps across games rather than inside one.
"""

from __future__ import annotations

import heapq
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import IntEnum
from typing import Any, Literal

from figgiebench.engine.actions import Action, NoOp, RejectionReason
from figgiebench.engine.agent import Agent, Decision
from figgiebench.engine.cards import Suit, SuitCounts
from figgiebench.engine.config import GameConfig, GameContext, Scheduler
from figgiebench.engine.deal import Deal, deal_round
from figgiebench.engine.events import (
    ActionRejected,
    GameEnded,
    GameStarted,
    PublicEvent,
    Trade,
    event_record,
)
from figgiebench.engine.rng import SeedStreams
from figgiebench.engine.serde import action_to_dict
from figgiebench.engine.settlement import Settlement, settle
from figgiebench.engine.state import ExecutionOutcome, GameState, Observation, PlayerStats
from figgiebench.engine.view import observation_digest
from figgiebench.inference.posterior import posterior_from_counts
from figgiebench.inference.valuation import ReferenceValuation
from figgiebench.telemetry.usage import TokenUsage, UsageTotals

__all__ = ["DecisionRecord", "GameEngine", "GameResult", "PlayerOutcome", "run_game"]

type PlayerId = str

type EndReason = Literal["time_expired", "decision_budget", "no_activity", "aborted"]
"""Why a round ended. ``aborted`` rounds were stopped from outside and are not scorable."""

type AbortCheck = Callable[[], str | None]
"""Polled before every decision; a non-``None`` return stops the round with that reason."""

_REFERENCE_VALUATION = ReferenceValuation()


class _Phase(IntEnum):
    """Ordering key for same-timestamp events: pending actions land before new looks."""

    APPLY = 0
    CONSIDER = 1


@dataclass(frozen=True, slots=True)
class DecisionRecord:
    """One agent decision, from observation to market outcome.

    This is the row type of ``decisions.parquet`` and the unit of replay.
    """

    decision_index: int
    player_id: PlayerId
    seat: int
    observed_at_ms: int
    applied_at_ms: int
    observation_digest: str
    requested_action: dict[str, Any]
    normalized_action: dict[str, Any]
    accepted: bool
    rejection: str | None
    detail: str
    belief: dict[str, float] | None
    usage: dict[str, Any] | None
    wall_latency_ms: float
    failure: str | None
    metadata: dict[str, Any]
    trade_price: int | None
    trade_suit: str | None
    reference: dict[str, Any]
    raw_response: str | None = None

    def as_dict(self) -> dict[str, Any]:
        """JSON-friendly rendering."""
        return {
            "decision_index": self.decision_index,
            "player_id": self.player_id,
            "seat": self.seat,
            "observed_at_ms": self.observed_at_ms,
            "applied_at_ms": self.applied_at_ms,
            "observation_digest": self.observation_digest,
            "requested_action": self.requested_action,
            "normalized_action": self.normalized_action,
            "accepted": self.accepted,
            "rejection": self.rejection,
            "detail": self.detail,
            "belief": self.belief,
            "usage": self.usage,
            "wall_latency_ms": self.wall_latency_ms,
            "failure": self.failure,
            "metadata": self.metadata,
            "trade_price": self.trade_price,
            "trade_suit": self.trade_suit,
            "reference": self.reference,
            "raw_response": self.raw_response,
        }


@dataclass(frozen=True, slots=True)
class PlayerOutcome:
    """Final accounting for one seat, decomposed into its economic sources."""

    player_id: PlayerId
    seat: int
    agent_kind: str
    initial_hand: SuitCounts
    final_hand: SuitCounts
    starting_cash: int
    final_cash: int
    trading_pnl: int
    goal_cards: int
    card_payout: int
    majority_share: int
    won_majority: bool
    tied_for_majority: bool
    final_wealth: int
    net_profit: int
    stats: PlayerStats
    usage: UsageTotals

    def as_dict(self) -> dict[str, Any]:
        """JSON-friendly rendering."""
        return {
            "player_id": self.player_id,
            "seat": self.seat,
            "agent_kind": self.agent_kind,
            "initial_hand": self.initial_hand.as_dict(),
            "final_hand": self.final_hand.as_dict(),
            "starting_cash": self.starting_cash,
            "final_cash": self.final_cash,
            "trading_pnl": self.trading_pnl,
            "goal_cards": self.goal_cards,
            "card_payout": self.card_payout,
            "majority_share": self.majority_share,
            "won_majority": self.won_majority,
            "tied_for_majority": self.tied_for_majority,
            "final_wealth": self.final_wealth,
            "net_profit": self.net_profit,
            "stats": self.stats.as_dict(),
            "usage": self.usage.as_dict(),
        }


@dataclass(frozen=True, slots=True)
class GameResult:
    """Everything produced by one round."""

    game_id: str
    seed: int
    benchmark_version: str
    config: GameConfig
    deal: Deal
    settlement: Settlement
    outcomes: tuple[PlayerOutcome, ...]
    decisions: tuple[DecisionRecord, ...]
    events: tuple[PublicEvent, ...]
    ended_reason: EndReason
    sim_time_ms: int
    agent_specs: tuple[dict[str, Any], ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    def outcome_for(self, player_id: PlayerId) -> PlayerOutcome:
        """Final accounting for one seat."""
        return next(o for o in self.outcomes if o.player_id == player_id)

    @property
    def trades(self) -> tuple[Trade, ...]:
        """Every print, in time order."""
        return tuple(e for e in self.events if isinstance(e, Trade))

    def as_dict(self) -> dict[str, Any]:
        """JSON-friendly rendering, sufficient for replay."""
        return {
            "game_id": self.game_id,
            "seed": self.seed,
            "benchmark_version": self.benchmark_version,
            "deal": self.deal.as_dict(),
            "goal_suit": self.settlement.goal_suit.value,
            "goal_size": self.settlement.goal_size,
            "ended_reason": self.ended_reason,
            "sim_time_ms": self.sim_time_ms,
            "agents": list(self.agent_specs),
            "outcomes": [outcome.as_dict() for outcome in self.outcomes],
            "decisions": [decision.as_dict() for decision in self.decisions],
            "events": [event_record(event) for event in self.events],
            "metadata": self.metadata,
        }


class GameEngine:
    """Runs one Figgie round to settlement."""

    def __init__(
        self,
        *,
        game_id: str,
        seed: int,
        agents: Sequence[Agent],
        config: GameConfig | None = None,
        deal: Deal | None = None,
        benchmark_version: str | None = None,
        abort_check: AbortCheck | None = None,
    ) -> None:
        """Prepare a round.

        Args:
            game_id: Identifier used in logs and result files.
            seed: Root seed; determines the deal, the schedule and agent randomness.
            agents: Participants, in seat order.
            config: Rules and pacing; defaults to canonical four-player Figgie.
            deal: Force a specific deal, for replays and golden tests.
            benchmark_version: Recorded with the result; defaults to the package value.
            abort_check: Asked before every decision whether the round must stop, e.g.
                because the run's model budget is gone and a seat could only pass.

        Raises:
            ValueError: If the number of agents disagrees with the rules, or two agents
                share an id.
        """
        from figgiebench import BENCHMARK_VERSION  # noqa: PLC0415 - avoids an import cycle

        self.config = config or GameConfig()
        if len(agents) != self.config.rules.num_players:
            msg = f"{len(agents)} agents supplied but rules expect {self.config.rules.num_players}"
            raise ValueError(msg)
        player_ids = tuple(agent.agent_id for agent in agents)
        if len(set(player_ids)) != len(player_ids):
            msg = f"agent ids must be unique, got {player_ids}"
            raise ValueError(msg)

        self.game_id = game_id
        self.seed = int(seed)
        self.benchmark_version = benchmark_version or BENCHMARK_VERSION
        self.agents: dict[PlayerId, Agent] = dict(zip(player_ids, agents, strict=True))
        self.player_ids = player_ids
        self._streams = SeedStreams(self.seed)
        self._forced_deal = deal
        self._abort_check = abort_check
        self._abort_reason: str | None = None
        self._decisions: list[DecisionRecord] = []
        self._usage: dict[PlayerId, UsageTotals] = {p: UsageTotals() for p in player_ids}
        self._decision_counts: dict[PlayerId, int] = dict.fromkeys(player_ids, 0)
        self._queue: list[tuple[int, int, int, PlayerId, int]] = []
        self._sequence = 0

    # ------------------------------------------------------------------ setup

    def _build_state(self) -> tuple[GameState, Deal]:
        rules = self.config.rules
        deal = self._forced_deal or deal_round(
            self._streams.generator("deal"),
            num_players=rules.num_players,
            hand_size=rules.hand_size,
        )
        hands = dict(zip(self.player_ids, deal.hands, strict=True))
        cash = dict.fromkeys(self.player_ids, rules.starting_cash - rules.ante)
        state = GameState(
            game_id=self.game_id,
            rules=rules,
            deck=deal.configuration,
            player_ids=self.player_ids,
            hands=dict(hands),
            cash=cash,
            initial_hands=dict(hands),
        )
        state.events.append(
            GameStarted(
                event_index=state.event_index,
                sim_time_ms=0,
                player_ids=self.player_ids,
                duration_ms=rules.duration_ms,
            )
        )
        state.event_index += 1
        return state, deal

    def _push(self, when_ms: int, phase: _Phase, player_id: PlayerId, token: int = 0) -> None:
        """Enqueue an event. ``token`` links an APPLY back to its pending decision."""
        heapq.heappush(self._queue, (when_ms, int(phase), self._sequence, player_id, token))
        self._sequence += 1

    def _schedule_initial_considerations(self) -> None:
        market = self.config.market
        if market.scheduler is Scheduler.ROUND_ROBIN:
            rng = self._streams.generator("schedule")
            order = list(self.player_ids)
            rng.shuffle(order)
            for position, player_id in enumerate(order):
                self._push(
                    market.round_robin_interval_ms * (position + 1),
                    _Phase.CONSIDER,
                    player_id,
                )
        else:
            rng = self._streams.generator("schedule")
            for player_id in self.player_ids:
                delay = float(rng.exponential(1000.0 / market.consideration_rate_hz))
                self._push(max(1, int(delay)), _Phase.CONSIDER, player_id)

    def _schedule_next_consideration(self, player_id: PlayerId, after_ms: int) -> None:
        market = self.config.market
        if market.scheduler is Scheduler.ROUND_ROBIN:
            delay = market.round_robin_interval_ms * len(self.player_ids)
        else:
            rng = self._streams.generator(f"schedule:{player_id}:{self._sequence}")
            delay = int(rng.exponential(1000.0 / market.consideration_rate_hz))
        self._push(after_ms + max(1, int(delay)), _Phase.CONSIDER, player_id)

    # ------------------------------------------------------------------- run

    async def run(self) -> GameResult:
        """Play the round and settle it."""
        state, deal = self._build_state()
        rules = self.config.rules
        market = self.config.market

        for seat, player_id in enumerate(self.player_ids):
            await self.agents[player_id].reset(
                GameContext(
                    game_id=self.game_id,
                    player_id=player_id,
                    seat=seat,
                    player_ids=self.player_ids,
                    rules=rules,
                    market=market,
                    initial_hand=state.hands[player_id],
                    initial_cash=state.cash[player_id],
                    rng_seed=self._streams.child_seed(f"agent:{player_id}"),
                )
            )
        await self._dispatch(state.events[0])

        self._schedule_initial_considerations()

        ended_reason: EndReason = "time_expired"
        idle_streak = 0
        pending_decisions: dict[int, tuple[Decision, Observation, float]] = {}
        decision_token = 0

        while self._queue and not self._aborted():
            when_ms, phase_value, _, player_id, token = heapq.heappop(self._queue)
            if when_ms > rules.duration_ms:
                break
            phase = _Phase(phase_value)

            if phase is _Phase.CONSIDER:
                if self._global_budget_exhausted():
                    ended_reason = "decision_budget"
                    continue
                if self._player_budget_exhausted(player_id):
                    continue
                observation = state.observe(
                    player_id,
                    sim_time_ms=when_ms,
                    recent_events_window=market.recent_events_window,
                    decisions_remaining=self._decisions_remaining(player_id),
                )
                started = time.perf_counter()
                decision = await self._ask(player_id, observation)
                wall_ms = (time.perf_counter() - started) * 1000.0
                state.decision_index += 1
                self._decision_counts[player_id] += 1
                decision_token += 1
                pending_decisions[decision_token] = (decision, observation, wall_ms)
                self._push(
                    when_ms + market.latency_for(player_id),
                    _Phase.APPLY,
                    player_id,
                    decision_token,
                )
                continue

            record_input = pending_decisions.pop(token, None)
            if record_input is None:  # pragma: no cover - defensive
                continue
            decision, observation, wall_ms = record_input
            outcome = state.apply_action(player_id, decision.action, sim_time_ms=when_ms)
            self._record(
                state=state,
                decision=decision,
                observation=observation,
                outcome=outcome,
                wall_ms=wall_ms,
                applied_at_ms=when_ms,
            )
            for event in outcome.events:
                await self._dispatch(event)
            idle_streak = 0 if outcome.events else idle_streak + 1
            self._schedule_next_consideration(player_id, when_ms)

            if (
                market.stop_after_idle_decisions is not None
                and idle_streak >= market.stop_after_idle_decisions
            ):
                ended_reason = "no_activity"
                break

        if self._abort_reason is not None:
            ended_reason = "aborted"
        # Calls have already been billed even when a halt or the round deadline
        # prevents their actions from reaching the market. Keep them on the tape so
        # diagnostics and resumed budgets include every returned response.
        for decision, observation, wall_ms in pending_decisions.values():
            self._record(
                state=state,
                decision=replace(decision, metadata={**decision.metadata, "unapplied": True}),
                observation=observation,
                outcome=ExecutionOutcome(
                    accepted=False,
                    requested_action=decision.action,
                    normalized_action=NoOp(),
                    detail="round ended before action was applied",
                ),
                wall_ms=wall_ms,
                applied_at_ms=min(rules.duration_ms, observation.sim_time_ms),
            )
        state.sim_time_ms = min(rules.duration_ms, max(state.sim_time_ms, 0))
        state.events.append(
            GameEnded(
                event_index=state.event_index,
                sim_time_ms=state.sim_time_ms,
                reason=ended_reason,
            )
        )
        state.event_index += 1
        return self._finalise(state, deal, ended_reason)

    # -------------------------------------------------------------- internals

    def _aborted(self) -> bool:
        """Poll the abort check; once it has fired, the round stays aborted."""
        if self._abort_reason is None and self._abort_check is not None:
            self._abort_reason = self._abort_check()
        return self._abort_reason is not None

    def _global_budget_exhausted(self) -> bool:
        limit = self.config.market.max_decisions
        return limit is not None and sum(self._decision_counts.values()) >= limit

    def _player_budget_exhausted(self, player_id: PlayerId) -> bool:
        limit = self.config.market.max_decisions_per_player
        return limit is not None and self._decision_counts[player_id] >= limit

    def _decisions_remaining(self, player_id: PlayerId) -> int | None:
        market = self.config.market
        limits: list[int] = []
        if market.max_decisions is not None:
            limits.append(market.max_decisions - sum(self._decision_counts.values()))
        if market.max_decisions_per_player is not None:
            limits.append(market.max_decisions_per_player - self._decision_counts[player_id])
        return min(limits) if limits else None

    async def _ask(self, player_id: PlayerId, observation: Observation) -> Decision:
        """Call an agent, converting any failure into a recorded ``NoOp``."""
        try:
            return await self.agents[player_id].act(observation)
        except Exception as exc:
            return Decision(
                action=NoOp(),
                failure=f"{type(exc).__name__}: {exc}",
                metadata={"failure_kind": RejectionReason.AGENT_ERROR.value},
            )

    async def _dispatch(self, event: PublicEvent) -> None:
        """Deliver an event to every seat entitled to see it."""
        for player_id, agent in self.agents.items():
            if isinstance(event, ActionRejected) and event.actor != player_id:
                continue
            await agent.observe(event)

    def _reference_snapshot(
        self, state: GameState, player_id: PlayerId, action: Action
    ) -> dict[str, Any]:
        """Exact Bayesian view at this decision, for the belief and pricing metrics.

        The posterior is computed from the seat's *dealt* hand, not its current one.
        Ten cards dealt at random are an exchangeable sample, so that posterior is
        exactly correct. Cards acquired by trading are not: an agent that buys the
        suit it already believes in would see its own belief reflected back as
        evidence, and the reference would reward that circularity instead of
        measuring against it.

        Valuation still uses the *current* hand, because the marginal value of a card
        depends on inventory actually held.
        """
        hand = state.hands[player_id]
        posterior = posterior_from_counts(state.initial_hands[player_id])
        beliefs = posterior.goal_probabilities()
        opponent_sizes = tuple(
            state.hands[other].total for other in state.player_ids if other != player_id
        )
        valuations = _REFERENCE_VALUATION.evaluate(
            posterior, hand, rules=state.rules, opponent_hand_sizes=opponent_sizes
        )
        snapshot: dict[str, Any] = {
            "p_goal": {suit.value: round(float(beliefs[suit]), 6) for suit in Suit},
            "true_goal_p": round(float(beliefs[state.deck.goal_suit]), 6),
        }
        suit = getattr(action, "suit", None)
        if isinstance(suit, Suit):
            valuation = valuations[suit]
            snapshot["suit"] = suit.value
            snapshot["ev_buy"] = round(float(valuation.ev_buy), 4)
            snapshot["ev_sell"] = round(float(valuation.ev_sell), 4)
            snapshot["fair_mid"] = round(float(valuation.fair_mid), 4)
        return snapshot

    def _record(
        self,
        *,
        state: GameState,
        decision: Decision,
        observation: Observation,
        outcome: ExecutionOutcome,
        wall_ms: float,
        applied_at_ms: int,
    ) -> None:
        usage: TokenUsage | None = decision.usage
        if usage is not None:
            self._usage[observation.player_id].add(usage)
        trade: Trade | None = outcome.trade
        self._decisions.append(
            DecisionRecord(
                decision_index=len(self._decisions),
                player_id=observation.player_id,
                seat=observation.seat,
                observed_at_ms=observation.sim_time_ms,
                applied_at_ms=applied_at_ms,
                observation_digest=observation_digest(observation),
                requested_action=action_to_dict(outcome.requested_action),
                normalized_action=action_to_dict(outcome.normalized_action),
                accepted=outcome.accepted,
                rejection=outcome.rejection.value if outcome.rejection else None,
                detail=outcome.detail,
                belief=decision.belief.as_dict() if decision.belief else None,
                usage=usage.as_dict() if usage else None,
                wall_latency_ms=wall_ms,
                failure=decision.failure,
                raw_response=decision.raw_response,
                metadata=dict(decision.metadata),
                trade_price=trade.price if trade else None,
                trade_suit=trade.suit.value if trade else None,
                reference=self._reference_snapshot(
                    state, observation.player_id, outcome.requested_action
                ),
            )
        )

    def _finalise(self, state: GameState, deal: Deal, ended_reason: EndReason) -> GameResult:
        rules = self.config.rules
        settlement = settle(
            goal_suit=deal.goal_suit,
            goal_size=deal.configuration.goal_size,
            hands=state.hands,
            player_ids=self.player_ids,
            rules=rules,
        )
        outcomes: list[PlayerOutcome] = []
        for seat, player_id in enumerate(self.player_ids):
            row = settlement.for_player(player_id)
            final_cash = state.cash[player_id]
            wealth = final_cash + row.pot_total
            outcomes.append(
                PlayerOutcome(
                    player_id=player_id,
                    seat=seat,
                    agent_kind=_agent_kind(self.agents[player_id]),
                    initial_hand=state.initial_hands[player_id],
                    final_hand=state.hands[player_id],
                    starting_cash=rules.starting_cash,
                    final_cash=final_cash,
                    trading_pnl=final_cash - (rules.starting_cash - rules.ante),
                    goal_cards=row.goal_cards,
                    card_payout=row.card_payout,
                    majority_share=row.majority_share,
                    won_majority=row.is_majority_winner,
                    tied_for_majority=row.tied_for_majority,
                    final_wealth=wealth,
                    net_profit=wealth - rules.starting_cash,
                    stats=state.stats[player_id],
                    usage=self._usage[player_id],
                )
            )
        return GameResult(
            game_id=self.game_id,
            seed=self.seed,
            benchmark_version=self.benchmark_version,
            config=self.config,
            deal=deal,
            settlement=settlement,
            outcomes=tuple(outcomes),
            decisions=tuple(self._decisions),
            events=tuple(state.events),
            ended_reason=ended_reason,
            sim_time_ms=state.sim_time_ms,
            agent_specs=tuple(_agent_spec(self.agents[p]) for p in self.player_ids),
            metadata={} if self._abort_reason is None else {"abort_reason": self._abort_reason},
        )


def _agent_kind(agent: Agent) -> str:
    return str(getattr(agent, "kind", type(agent).__name__))


def _agent_spec(agent: Agent) -> dict[str, Any]:
    describe = getattr(agent, "describe", None)
    if callable(describe):
        result: dict[str, Any] = describe()
        return result
    return {"id": agent.agent_id, "kind": _agent_kind(agent), "params": {}}


async def run_game(
    *,
    game_id: str,
    seed: int,
    agents: Sequence[Agent],
    config: GameConfig | None = None,
    deal: Deal | None = None,
) -> GameResult:
    """Convenience wrapper around :class:`GameEngine`."""
    engine = GameEngine(game_id=game_id, seed=seed, agents=agents, config=config, deal=deal)
    return await engine.run()


def player_stats_map(result: GameResult) -> Mapping[PlayerId, PlayerStats]:
    """Per-seat execution counters from a finished game."""
    return {outcome.player_id: outcome.stats for outcome in result.outcomes}
