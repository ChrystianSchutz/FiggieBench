"""Deterministic dealing of a Figgie round."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from figgiebench.engine.cards import (
    ALL_DECK_CONFIGURATIONS,
    DeckConfiguration,
    Suit,
    SuitCounts,
    deck_configuration_index,
)

__all__ = ["Deal", "deal_round"]


@dataclass(frozen=True, slots=True)
class Deal:
    """The privileged outcome of dealing: the deck used and every hand.

    Attributes:
        configuration: The deck composition drawn for this round.
        hands: One hand per seat, in seat order.
    """

    configuration: DeckConfiguration
    hands: tuple[SuitCounts, ...]

    @property
    def goal_suit(self) -> Suit:
        """The paying suit for this deal."""
        return self.configuration.goal_suit

    @property
    def configuration_index(self) -> int:
        """Canonical index (0-11) of the deck configuration."""
        return deck_configuration_index(self.configuration)

    def as_dict(self) -> dict[str, object]:
        """JSON-friendly rendering for the game manifest."""
        return {
            "deck_configuration_index": self.configuration_index,
            "deck_counts": self.configuration.counts.as_dict(),
            "common_suit": self.configuration.common_suit.value,
            "goal_suit": self.goal_suit.value,
            "goal_size": self.configuration.goal_size,
            "hands": [hand.as_dict() for hand in self.hands],
        }


def deal_round(
    rng: np.random.Generator,
    *,
    num_players: int = 4,
    hand_size: int = 10,
    configuration: DeckConfiguration | None = None,
) -> Deal:
    """Draw a deck configuration and deal hands.

    Args:
        rng: Seeded generator; the single source of randomness for the deal.
        num_players: Seats at the table.
        hand_size: Cards per seat. ``num_players * hand_size`` must be 40.
        configuration: Force a specific deck (used by golden tests and replays).

    Returns:
        The deal, including the privileged deck composition.

    Raises:
        ValueError: If the requested table does not consume the full deck.
    """
    if num_players * hand_size != 40:
        msg = f"{num_players} x {hand_size} does not deal the full 40-card deck"
        raise ValueError(msg)

    if configuration is None:
        index = int(rng.integers(0, len(ALL_DECK_CONFIGURATIONS)))
        configuration = ALL_DECK_CONFIGURATIONS[index]

    deck = np.repeat(
        np.arange(len(Suit), dtype=np.int8),
        np.array(configuration.counts.as_tuple(), dtype=np.int64),
    )
    rng.shuffle(deck)

    hands: list[SuitCounts] = []
    for seat in range(num_players):
        chunk = deck[seat * hand_size : (seat + 1) * hand_size]
        counts = np.bincount(chunk, minlength=len(Suit))
        hands.append(SuitCounts.from_tuple(tuple(int(c) for c in counts)))  # type: ignore[arg-type]
    return Deal(configuration=configuration, hands=tuple(hands))
