"""Per-game configuration and the context handed to agents at reset.

Kept separate from :mod:`figgiebench.engine.game` so that agents can depend on the
context types without importing the engine loop (which imports agents in turn).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from figgiebench.engine.cards import SuitCounts
from figgiebench.engine.state import GameRules

__all__ = ["GameConfig", "GameContext", "MarketConfig", "Scheduler"]

type PlayerId = str


class Scheduler(StrEnum):
    """How decision opportunities are allocated across seats.

    Attributes:
        POISSON: Independent exponential inter-arrival times per seat, reproducing the
            continuous-time model of DiSilvio et al. (2021). Realistic, but seats get
            unequal numbers of decisions in any single game.
        ROUND_ROBIN: Fixed cadence with a seeded starting seat. Every seat gets the
            same number of decisions, which is what you want when comparing expensive
            LLM agents at a fixed call budget.
    """

    POISSON = "poisson"
    ROUND_ROBIN = "round_robin"


@dataclass(frozen=True, slots=True)
class MarketConfig:
    """Microstructure and pacing parameters.

    Attributes:
        scheduler: Decision-opportunity allocation policy.
        consideration_rate_hz: Mean decision opportunities per simulated second per
            seat, used by :attr:`Scheduler.POISSON`.
        round_robin_interval_ms: Simulated gap between consecutive decisions under
            :attr:`Scheduler.ROUND_ROBIN`.
        max_decisions: Hard cap on decisions in the game; ``None`` means time-limited.
        max_decisions_per_player: Per-seat cap, mainly a cost guard for LLM runs.
        recent_events_window: How many recent events an observation carries.
        action_latency_ms: Simulated delay between an agent seeing the market and its
            action reaching the book. Non-zero values put the run in the latency track.
        stop_after_idle_decisions: End the round early once this many consecutive
            decisions produce no market change; ``None`` disables the shortcut.
    """

    scheduler: Scheduler = Scheduler.POISSON
    consideration_rate_hz: float = 1.0
    round_robin_interval_ms: int = 500
    max_decisions: int | None = 400
    max_decisions_per_player: int | None = None
    recent_events_window: int = 20
    action_latency_ms: dict[PlayerId, int] = field(default_factory=dict)
    stop_after_idle_decisions: int | None = None

    def __post_init__(self) -> None:
        """Validate pacing parameters."""
        if self.consideration_rate_hz <= 0:
            msg = "consideration_rate_hz must be positive"
            raise ValueError(msg)
        if self.round_robin_interval_ms <= 0:
            msg = "round_robin_interval_ms must be positive"
            raise ValueError(msg)

    def latency_for(self, player_id: PlayerId) -> int:
        """Simulated action latency for one seat, in milliseconds."""
        return self.action_latency_ms.get(player_id, 0)


@dataclass(frozen=True, slots=True)
class GameConfig:
    """Everything needed to run one round, apart from the seed and the agents."""

    rules: GameRules = field(default_factory=GameRules)
    market: MarketConfig = field(default_factory=MarketConfig)


@dataclass(frozen=True, slots=True)
class GameContext:
    """Handed to each agent at :meth:`Agent.reset`.

    Carries only information the seat is entitled to: the table layout, the rules, and
    the agent's own dealt hand.
    """

    game_id: str
    player_id: PlayerId
    seat: int
    player_ids: tuple[PlayerId, ...]
    rules: GameRules
    market: MarketConfig
    initial_hand: SuitCounts
    initial_cash: int
    rng_seed: int

    @property
    def opponents(self) -> tuple[PlayerId, ...]:
        """The other seats, in table order."""
        return tuple(p for p in self.player_ids if p != self.player_id)
