"""Base class for agent implementations.

The protocol itself is defined by the engine in :mod:`figgiebench.engine.agent`; it is
re-exported here so implementations have a single import. :class:`BaseAgent` supplies
the bookkeeping every agent needs -- context, a seeded generator, and no-op event
handling -- so a new strategy is one :meth:`BaseAgent.act` method.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

import numpy as np

from figgiebench.engine.agent import Agent, Decision
from figgiebench.engine.config import GameContext
from figgiebench.engine.events import PublicEvent
from figgiebench.engine.state import Observation
from figgiebench.inference.belief import BeliefState

__all__ = ["Agent", "BaseAgent", "Decision"]


class BaseAgent(ABC):
    """Convenience base class handling context, RNG and no-op event consumption.

    Subclasses implement :meth:`act`. Anything stochastic must draw from
    :attr:`rng`, which is seeded per game and per seat, so replays are exact.
    """

    kind: ClassVar[str] = "base"

    def __init__(self, agent_id: str) -> None:
        self._agent_id = agent_id
        self._context: GameContext | None = None
        self._rng: np.random.Generator = np.random.default_rng(0)

    @property
    def agent_id(self) -> str:
        """Stable identifier used as the player id and in result tables."""
        return self._agent_id

    @property
    def context(self) -> GameContext:
        """The context supplied at :meth:`reset`.

        Raises:
            RuntimeError: If accessed before the first reset.
        """
        if self._context is None:
            msg = f"agent {self._agent_id!r} used before reset()"
            raise RuntimeError(msg)
        return self._context

    @property
    def rng(self) -> np.random.Generator:
        """Seeded generator for this agent in this game."""
        return self._rng

    async def reset(self, context: GameContext) -> None:
        """Store the context and reseed the agent's generator."""
        self._context = context
        self._rng = np.random.default_rng(context.rng_seed)

    async def observe(self, event: PublicEvent) -> None:  # noqa: B027 - optional hook
        """Consume one market event. The default implementation ignores it."""

    async def belief(self) -> BeliefState | None:
        """Report the current goal-suit distribution. ``None`` unless overridden."""
        return None

    @abstractmethod
    async def act(self, observation: Observation) -> Decision:
        """Choose an action for the current market state."""
        raise NotImplementedError

    def params(self) -> dict[str, Any]:
        """Configuration of this agent, recorded in the run manifest.

        Two runs with the same seed, config hash and agent params must produce
        identical games, so every tunable knob belongs here.
        """
        return {}

    def describe(self) -> dict[str, Any]:
        """Manifest entry for this agent."""
        return {"id": self.agent_id, "kind": self.kind, "params": self.params()}

    def __repr__(self) -> str:
        """Developer-facing rendering."""
        return f"{type(self).__name__}(id={self._agent_id!r})"
