"""End-to-end games, including the edge cases the specification calls out."""

from __future__ import annotations

from typing import ClassVar

import pytest

from figgiebench.agents import build_agent
from figgiebench.agents.base import BaseAgent
from figgiebench.agents.replay import ReplayMismatchError, replay_game
from figgiebench.engine.actions import Bid, NoOp, Offer, RejectionReason
from figgiebench.engine.agent import Decision
from figgiebench.engine.cards import DECK_SIZE, Suit
from figgiebench.engine.config import GameConfig, MarketConfig, Scheduler
from figgiebench.engine.game import GameEngine
from figgiebench.engine.state import GameRules, Observation

pytestmark = pytest.mark.integration

BASELINES = ["fundamentalist", "bottom_feeder", "noise", "seller"]


def engine(seed: int, agents, **market) -> GameEngine:
    market.setdefault("max_decisions", 150)
    config = GameConfig(market=MarketConfig(**market))
    return GameEngine(game_id=f"g{seed}", seed=seed, agents=agents, config=config)


class PassingAgent(BaseAgent):
    """Never trades."""

    kind: ClassVar[str] = "passing"

    async def act(self, observation: Observation) -> Decision:
        del observation
        return Decision(action=NoOp())


class CrashingAgent(BaseAgent):
    """Raises on every decision, to prove a broken agent cannot abort a run."""

    kind: ClassVar[str] = "crashing"

    async def act(self, observation: Observation) -> Decision:
        del observation
        msg = "deliberate agent failure"
        raise RuntimeError(msg)


class OverBidder(BaseAgent):
    """Always bids more than it can pay."""

    kind: ClassVar[str] = "overbidder"

    async def act(self, observation: Observation) -> Decision:
        return Decision(action=Bid(Suit.SPADES, observation.cash + 100))


class PhantomSeller(BaseAgent):
    """Offers a suit it deliberately empties out of."""

    kind: ClassVar[str] = "phantom"

    async def act(self, observation: Observation) -> Decision:
        empty = next((s for s in Suit if observation.hand[s] == 0), Suit.SPADES)
        return Decision(action=Offer(empty, 3))


async def test_a_full_game_settles_and_conserves_value():
    agents = [build_agent(f"{kind}_{i}", kind) for i, kind in enumerate(BASELINES)]
    result = await engine(1042, agents).run()

    rules = GameRules()
    assert sum(o.final_wealth for o in result.outcomes) == rules.starting_cash * 4
    assert sum(o.final_hand.total for o in result.outcomes) == DECK_SIZE
    assert result.settlement.distributed == rules.pot
    assert result.ended_reason in {"time_expired", "decision_budget", "no_activity"}


async def test_profit_decomposition_adds_up():
    agents = [build_agent(f"{kind}_{i}", kind) for i, kind in enumerate(BASELINES)]
    result = await engine(7, agents).run()
    rules = GameRules()
    for outcome in result.outcomes:
        assert outcome.net_profit == (
            outcome.trading_pnl + outcome.card_payout + outcome.majority_share - rules.ante
        )


async def test_a_table_that_never_trades_still_settles():
    agents = [PassingAgent(f"p{i}") for i in range(4)]
    result = await engine(3, agents).run()
    assert result.trades == ()
    assert sum(o.final_wealth for o in result.outcomes) == 1400
    assert all(o.trading_pnl == 0 for o in result.outcomes)


async def test_a_crashing_agent_is_recorded_not_propagated():
    agents = [CrashingAgent("boom"), *[build_agent(f"n{i}", "noise") for i in range(3)]]
    result = await engine(5, agents).run()
    failures = [d for d in result.decisions if d.player_id == "boom"]
    assert failures
    assert all(d.failure is not None and "RuntimeError" in d.failure for d in failures)
    assert all(d.requested_action["type"] == "noop" for d in failures)


async def test_repeated_illegal_actions_are_counted_not_repaired():
    agents = [OverBidder("greedy"), *[build_agent(f"n{i}", "noise") for i in range(3)]]
    result = await engine(11, agents).run()
    greedy = result.outcome_for("greedy")
    assert greedy.stats.illegal_action_rate == 1.0
    assert greedy.stats.rejections[RejectionReason.PRICE_ABOVE_CASH.value] > 0
    assert greedy.trading_pnl == 0


async def test_offering_a_suit_you_do_not_hold_is_rejected():
    agents = [PhantomSeller("phantom"), *[build_agent(f"n{i}", "noise") for i in range(3)]]
    result = await engine(13, agents).run()
    phantom = result.outcome_for("phantom")
    assert phantom.stats.rejections.get(RejectionReason.NO_INVENTORY.value, 0) > 0


@pytest.mark.parametrize("seed", [17, 71, 137])
async def test_a_chartist_feedback_loop_never_reaches_the_book(seed: int):
    """Divergence is measured, not silently absorbed.

    The chartist is expected to produce absurd valuations in this small reflexive
    market -- that is the finding it exists to reproduce. What must never happen is an
    absurd price landing in the book: the engine rejects anything over the ceiling and
    records the rejection, so the feedback loop shows up in the results rather than in
    the prices.
    """
    chartist = build_agent("chartist", "chartist")
    agents = [chartist, *[build_agent(f"n{i}", "noise") for i in range(3)]]
    result = await engine(seed, agents, max_decisions=300).run()
    ceiling = GameRules().max_quote_price

    over_limit = [d for d in result.decisions if (d.requested_action.get("price") or 0) > ceiling]
    assert all(d.rejection == RejectionReason.PRICE_ABOVE_MAX.value for d in over_limit)
    assert all(getattr(event, "price", 0) <= ceiling for event in result.events)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
async def test_games_replay_exactly(seed: int):
    agents = [build_agent(f"{kind}_{i}", kind) for i, kind in enumerate(BASELINES)]
    result = await engine(seed, agents).run()
    replayed = await replay_game(result, verify=True)
    assert [o.final_wealth for o in replayed.outcomes] == [o.final_wealth for o in result.outcomes]
    assert len(replayed.trades) == len(result.trades)


async def test_replay_verification_catches_a_corrupted_log():
    agents = [build_agent(f"{kind}_{i}", kind) for i, kind in enumerate(BASELINES)]
    result = await engine(23, agents).run()
    if not any(d.requested_action["type"] != "noop" for d in result.decisions):
        pytest.skip("game produced no non-trivial actions to corrupt")

    tampered = [
        d.__class__(
            **{**d.as_dict(), "requested_action": {"type": "noop"}, "reference": d.reference}
        )
        if d.requested_action["type"] != "noop"
        else d
        for d in result.decisions
    ]
    corrupted = result.__class__(
        **{
            **{f: getattr(result, f) for f in result.__dataclass_fields__},
            "decisions": tuple(tampered),
        }
    )
    with pytest.raises(ReplayMismatchError):
        await replay_game(corrupted, verify=True)


async def test_latency_delays_an_action_into_a_changed_market():
    """A slow seat acts on a market snapshot that a faster seat has already moved."""
    agents = [build_agent(f"{kind}_{i}", kind) for i, kind in enumerate(BASELINES)]
    latencies = {"fundamentalist_0": 3_000}
    config = GameConfig(
        market=MarketConfig(
            scheduler=Scheduler.ROUND_ROBIN, max_decisions=120, action_latency_ms=latencies
        )
    )
    result = await GameEngine(game_id="lat", seed=31, agents=agents, config=config).run()
    slow = [d for d in result.decisions if d.player_id == "fundamentalist_0"]
    assert slow
    assert all(d.applied_at_ms - d.observed_at_ms == 3_000 for d in slow)
    fast = [d for d in result.decisions if d.player_id != "fundamentalist_0"]
    assert all(d.applied_at_ms == d.observed_at_ms for d in fast)


async def test_decision_budget_is_respected():
    agents = [build_agent(f"n{i}", "noise") for i in range(4)]
    result = await engine(41, agents, max_decisions=37).run()
    assert len(result.decisions) <= 37


async def test_per_player_budget_is_respected():
    agents = [build_agent(f"n{i}", "noise") for i in range(4)]
    config = GameConfig(
        market=MarketConfig(
            scheduler=Scheduler.ROUND_ROBIN, max_decisions=None, max_decisions_per_player=5
        )
    )
    result = await GameEngine(game_id="cap", seed=43, agents=agents, config=config).run()
    for outcome in result.outcomes:
        count = sum(1 for d in result.decisions if d.player_id == outcome.player_id)
        assert count <= 5


async def test_each_decision_records_the_exact_bayesian_reference():
    agents = [build_agent(f"{kind}_{i}", kind) for i, kind in enumerate(BASELINES)]
    result = await engine(53, agents).run()
    for decision in result.decisions:
        reference = decision.reference
        assert set(reference["p_goal"]) == {s.value for s in Suit}
        # stored rounded to six decimals, so the sum can drift a little
        assert sum(reference["p_goal"].values()) == pytest.approx(1.0, abs=1e-5)
        assert 0.0 <= reference["true_goal_p"] <= 1.0


async def test_agent_ids_must_be_unique():
    agents = [build_agent("same", "noise"), *[build_agent(f"n{i}", "noise") for i in range(3)]]
    agents[1] = build_agent("same", "noise")
    with pytest.raises(ValueError, match="unique"):
        engine(1, agents)


async def test_wrong_seat_count_is_rejected():
    with pytest.raises(ValueError, match="agents supplied"):
        engine(1, [build_agent("a", "noise")])
