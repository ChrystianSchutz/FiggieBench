"""The Figgie simulation engine: rules, market, state and the deterministic game loop.

``GameEngine`` and friends are exposed lazily (PEP 562). The game loop depends on the
belief types in :mod:`figgiebench.inference`, which in turn depend on the card types
here; importing it eagerly would make ``import figgiebench.inference`` fail whenever it
happened to come first. Lazy access keeps ``from figgiebench.engine import GameEngine``
working without that ordering trap.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from figgiebench.engine.cards import (
    ALL_DECK_CONFIGURATIONS,
    DeckConfiguration,
    Suit,
    SuitCounts,
)
from figgiebench.engine.config import GameConfig, GameContext, MarketConfig, Scheduler
from figgiebench.engine.deal import Deal, deal_round
from figgiebench.engine.settlement import Settlement, settle
from figgiebench.engine.state import GameRules, GameState, Observation

if TYPE_CHECKING:
    from figgiebench.engine.game import GameEngine, GameResult, run_game

__all__ = [
    "ALL_DECK_CONFIGURATIONS",
    "Deal",
    "DeckConfiguration",
    "GameConfig",
    "GameContext",
    "GameEngine",
    "GameResult",
    "GameRules",
    "GameState",
    "MarketConfig",
    "Observation",
    "Scheduler",
    "Settlement",
    "Suit",
    "SuitCounts",
    "deal_round",
    "run_game",
    "settle",
]

_LAZY = {"GameEngine", "GameResult", "PlayerOutcome", "DecisionRecord", "run_game"}


def __getattr__(name: str) -> Any:  # noqa: ANN401 - module-level lazy attribute access
    """Resolve game-loop symbols on first use.

    Raises:
        AttributeError: For names this package does not export.
    """
    if name in _LAZY:
        from figgiebench.engine import game  # noqa: PLC0415 - deliberate lazy import

        return getattr(game, name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
