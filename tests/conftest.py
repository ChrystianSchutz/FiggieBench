"""Shared fixtures."""

from __future__ import annotations

import pytest

from figgiebench.engine.cards import DeckConfiguration, SuitCounts
from figgiebench.engine.state import GameRules, GameState

PLAYERS = ("alice", "bob", "carol", "dave")


@pytest.fixture
def rules() -> GameRules:
    return GameRules()


@pytest.fixture
def deck() -> DeckConfiguration:
    """Spades common (12), clubs goal with 8 cards, so the bonus is 120."""
    return DeckConfiguration.from_counts(spades=12, clubs=8, hearts=10, diamonds=10)


def make_state(
    *,
    deck: DeckConfiguration,
    hands: dict[str, SuitCounts],
    rules: GameRules | None = None,
    cash: dict[str, int] | None = None,
) -> GameState:
    """Build a game state directly, bypassing the dealer."""
    rules = rules or GameRules()
    player_ids = tuple(hands)
    accounts = cash or dict.fromkeys(player_ids, rules.starting_cash - rules.ante)
    return GameState(
        game_id="test",
        rules=rules,
        deck=deck,
        player_ids=player_ids,
        hands=dict(hands),
        cash=dict(accounts),
        initial_hands=dict(hands),
    )


@pytest.fixture
def state(deck: DeckConfiguration, rules: GameRules) -> GameState:
    """Four seats, ten cards each, consistent with ``deck``."""
    hands = {
        "alice": SuitCounts(spades=4, clubs=2, hearts=2, diamonds=2),
        "bob": SuitCounts(spades=3, clubs=2, hearts=3, diamonds=2),
        "carol": SuitCounts(spades=3, clubs=2, hearts=2, diamonds=3),
        "dave": SuitCounts(spades=2, clubs=2, hearts=3, diamonds=3),
    }
    return make_state(deck=deck, hands=hands, rules=rules)
