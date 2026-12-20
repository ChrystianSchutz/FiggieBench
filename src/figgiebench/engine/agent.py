"""The agent contract, owned by the engine.

The protocol lives here rather than in :mod:`figgiebench.agents` so that the engine
depends on the *interface* and never on any implementation. Baselines, LLM adapters and
third-party submissions all import this module; the engine imports none of them.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from figgiebench.engine.actions import Action, NoOp
from figgiebench.engine.config import GameContext
from figgiebench.engine.events import PublicEvent
from figgiebench.engine.state import Observation
from figgiebench.inference.belief import BeliefState
from figgiebench.telemetry.usage import TokenUsage

__all__ = ["Agent", "Decision"]


@dataclass(frozen=True, slots=True)
class Decision:
    """One agent response.

    Attributes:
        action: What the agent wants to do. Never ``None``: an agent that cannot
            decide returns :class:`~figgiebench.engine.actions.NoOp` and sets
            ``failure``.
        belief: Optional goal-suit distribution, scored by the calibration metrics.
        usage: Provider accounting for model-backed agents.
        metadata: Free-form diagnostics stored alongside the decision; used for the
            failure taxonomy and for agent-specific valuations.
        raw_response: Unparsed model output, retained for auditing and replay.
        failure: Set when the agent could not produce a usable decision.
    """

    action: Action = field(default_factory=NoOp)
    belief: BeliefState | None = None
    usage: TokenUsage | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    raw_response: str | None = None
    failure: str | None = None


@runtime_checkable
class Agent(Protocol):
    """Structural contract every participant satisfies.

    The engine must not be able to tell a heuristic from a frontier model, so this is
    the entire surface it uses.
    """

    @property
    def agent_id(self) -> str:
        """Stable identifier used as the player id and in result tables."""
        ...

    async def reset(self, context: GameContext) -> None:
        """Prepare for a new round."""
        ...

    async def act(self, observation: Observation) -> Decision:
        """Choose an action for the current market state."""
        ...

    async def observe(self, event: PublicEvent) -> None:
        """Consume one market event. Called for every event the seat may see."""
        ...

    async def belief(self) -> BeliefState | None:
        """Report the current goal-suit distribution, if the agent maintains one."""
        ...
