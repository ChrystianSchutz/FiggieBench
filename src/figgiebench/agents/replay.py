"""Deterministic replay of a recorded game.

Every benchmark result must be reproducible without spending money again. A finished
:class:`~figgiebench.engine.game.GameResult` records each seat's actions in order, so
replacing the agents with :class:`ReplayAgent` and rerunning under the same seed, deal
and config must reproduce the market, the settlement and the final balances exactly.

That is a real check, not a formality: it fails the moment an agent smuggles hidden
state past the engine, the scheduler consumes randomness in a different order, or a
result file loses information needed to reconstruct the round.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

from figgiebench.agents.base import BaseAgent
from figgiebench.engine.actions import Action, NoOp
from figgiebench.engine.agent import Decision
from figgiebench.engine.config import GameContext
from figgiebench.engine.game import GameEngine, GameResult
from figgiebench.engine.serde import action_from_dict
from figgiebench.engine.state import Observation

__all__ = ["ReplayAgent", "ReplayMismatchError", "replay_game"]


class ReplayMismatchError(AssertionError):
    """Raised when a replay does not reproduce the recorded outcome."""


class ReplayAgent(BaseAgent):
    """Emits a fixed sequence of recorded actions.

    Attributes:
        source_kind: The kind of agent whose actions are being replayed, preserved so
            replayed results keep their original agent labels.
    """

    kind: ClassVar[str] = "replay"

    def __init__(
        self,
        agent_id: str,
        actions: Sequence[Action],
        *,
        source_kind: str = "unknown",
    ) -> None:
        super().__init__(agent_id)
        self._actions = list(actions)
        self._cursor = 0
        self.source_kind = source_kind

    async def reset(self, context: GameContext) -> None:
        """Rewind to the first recorded action."""
        await super().reset(context)
        self._cursor = 0

    async def act(self, observation: Observation) -> Decision:
        """Return the next recorded action, or pass once the tape runs out."""
        del observation
        if self._cursor >= len(self._actions):
            return Decision(action=NoOp(), failure="replay_exhausted")
        action = self._actions[self._cursor]
        self._cursor += 1
        return Decision(action=action)

    @property
    def exhausted(self) -> bool:
        """Whether every recorded action has been replayed."""
        return self._cursor >= len(self._actions)

    def params(self) -> dict[str, object]:
        """Configuration recorded in the run manifest."""
        return {"source_kind": self.source_kind, "actions": len(self._actions)}

    def describe(self) -> dict[str, object]:
        """Keep the replayed seat labelled with the strategy that produced it."""
        return {"id": self.agent_id, "kind": self.source_kind, "params": self.params()}


async def replay_game(result: GameResult, *, verify: bool = True) -> GameResult:
    """Re-run a recorded game from its action log.

    Args:
        result: The recorded game.
        verify: Check that final balances, holdings and the trade tape match.

    Returns:
        The replayed result.

    Raises:
        ReplayMismatchError: If ``verify`` is set and the replay diverges.
    """
    by_player: dict[str, list[Action]] = {outcome.player_id: [] for outcome in result.outcomes}
    for decision in result.decisions:
        action = (
            decision.normalized_action
            if decision.metadata.get("unapplied")
            else decision.requested_action
        )
        by_player[decision.player_id].append(action_from_dict(action))

    agents = [
        ReplayAgent(
            outcome.player_id,
            by_player[outcome.player_id],
            source_kind=outcome.agent_kind,
        )
        for outcome in result.outcomes
    ]
    engine = GameEngine(
        game_id=result.game_id,
        seed=result.seed,
        agents=agents,
        config=result.config,
        deal=result.deal,
        benchmark_version=result.benchmark_version,
    )
    replayed = await engine.run()
    if verify:
        _verify(result, replayed)
    return replayed


def _verify(original: GameResult, replayed: GameResult) -> None:
    """Compare the economically meaningful parts of two results.

    Raises:
        ReplayMismatchError: On any divergence.
    """
    problems: list[str] = []
    if original.settlement.goal_suit is not replayed.settlement.goal_suit:
        problems.append("goal suit differs")
    for outcome in original.outcomes:
        other = replayed.outcome_for(outcome.player_id)
        if outcome.final_cash != other.final_cash:
            problems.append(f"{outcome.player_id}: cash {outcome.final_cash} != {other.final_cash}")
        if outcome.final_hand != other.final_hand:
            problems.append(f"{outcome.player_id}: hand {outcome.final_hand} != {other.final_hand}")
        if outcome.final_wealth != other.final_wealth:
            problems.append(
                f"{outcome.player_id}: wealth {outcome.final_wealth} != {other.final_wealth}"
            )
    original_tape = [(t.suit, t.price, t.buyer, t.seller) for t in original.trades]
    replayed_tape = [(t.suit, t.price, t.buyer, t.seller) for t in replayed.trades]
    if original_tape != replayed_tape:
        problems.append(f"trade tape differs: {len(original_tape)} vs {len(replayed_tape)} prints")
    if problems:
        msg = f"replay of {original.game_id} diverged: " + "; ".join(problems)
        raise ReplayMismatchError(msg)
