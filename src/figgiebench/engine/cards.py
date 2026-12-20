"""Card, suit and deck-configuration primitives for Figgie.

Figgie uses a 40-card deck with four suits whose sizes are a permutation of
``(12, 10, 10, 8)``. The 12-card suit is the *common suit*; the *goal suit* is the
other suit of the same colour, and is the only suit that pays out at settlement.

Reference: https://www.figgie.com/how-to-play.html
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Self

__all__ = [
    "ALL_DECK_CONFIGURATIONS",
    "CARD_PAYOUT",
    "COUNTERPART",
    "DECK_SIZE",
    "HAND_SIZE",
    "POT_SIZE",
    "SUIT_COLOUR",
    "SUIT_SIZES",
    "Color",
    "DeckConfiguration",
    "Suit",
    "SuitCounts",
    "deck_configuration_index",
]

DECK_SIZE: Final = 40
"""Total number of cards in a Figgie deck."""

HAND_SIZE: Final = 10
"""Cards dealt to each player in the canonical four-player game."""

SUIT_SIZES: Final = (12, 10, 10, 8)
"""Multiset of suit sizes; every legal deck is a permutation of this tuple."""

POT_SIZE: Final = 200
"""Chips in the pot for a four-player round (four antes of 50)."""

CARD_PAYOUT: Final = 10
"""Chips paid from the pot for each goal-suit card held at settlement."""


class Color(StrEnum):
    """Card colour. The goal suit always shares the common suit's colour."""

    BLACK = "black"
    RED = "red"


class Suit(StrEnum):
    """The four Figgie suits.

    Declaration order is the canonical order used for serialisation, array indexing
    and golden-test fixtures. Do not reorder.
    """

    SPADES = "spades"
    CLUBS = "clubs"
    HEARTS = "hearts"
    DIAMONDS = "diamonds"

    @property
    def color(self) -> Color:
        """Colour of this suit."""
        return SUIT_COLOUR[self]

    @property
    def counterpart(self) -> Suit:
        """The other suit of the same colour."""
        return COUNTERPART[self]

    @property
    def order(self) -> int:
        """Position of this suit in the canonical :class:`Suit` order.

        Named ``order`` rather than ``index`` so it does not shadow ``str.index``.
        """
        return _SUIT_ORDER[self]

    @property
    def symbol(self) -> str:
        """Single-character symbol, used in compact renderings."""
        return _SUIT_SYMBOL[self]


SUIT_COLOUR: Final[Mapping[Suit, Color]] = {
    Suit.SPADES: Color.BLACK,
    Suit.CLUBS: Color.BLACK,
    Suit.HEARTS: Color.RED,
    Suit.DIAMONDS: Color.RED,
}

COUNTERPART: Final[Mapping[Suit, Suit]] = {
    Suit.SPADES: Suit.CLUBS,
    Suit.CLUBS: Suit.SPADES,
    Suit.HEARTS: Suit.DIAMONDS,
    Suit.DIAMONDS: Suit.HEARTS,
}

_SUIT_ORDER: Final[Mapping[Suit, int]] = {suit: i for i, suit in enumerate(Suit)}

_SUIT_SYMBOL: Final[Mapping[Suit, str]] = {
    Suit.SPADES: "S",
    Suit.CLUBS: "C",
    Suit.HEARTS: "H",
    Suit.DIAMONDS: "D",
}


@dataclass(frozen=True, slots=True)
class SuitCounts:
    """An immutable count of cards per suit.

    Used for hands, deck compositions and observed-card tallies alike. Counts may be
    zero but never negative.
    """

    spades: int = 0
    clubs: int = 0
    hearts: int = 0
    diamonds: int = 0

    def __post_init__(self) -> None:
        """Validate that no count is negative."""
        for suit in Suit:
            if self[suit] < 0:
                msg = f"negative card count for {suit.value}: {self[suit]}"
                raise ValueError(msg)

    @classmethod
    def from_mapping(cls, counts: Mapping[Suit, int]) -> Self:
        """Build counts from a (possibly partial) mapping."""
        return cls(**{suit.value: counts.get(suit, 0) for suit in Suit})

    @classmethod
    def from_tuple(cls, counts: tuple[int, int, int, int]) -> Self:
        """Build counts from a 4-tuple in canonical :class:`Suit` order."""
        return cls(*counts)

    def __getitem__(self, suit: Suit) -> int:
        """Return the count for ``suit``."""
        value: int = getattr(self, suit.value)
        return value

    def __iter__(self) -> Iterator[tuple[Suit, int]]:
        """Iterate over ``(suit, count)`` pairs in canonical order."""
        for suit in Suit:
            yield suit, self[suit]

    def __add__(self, other: SuitCounts) -> SuitCounts:
        """Element-wise addition."""
        return SuitCounts(*(self[s] + other[s] for s in Suit))

    @property
    def total(self) -> int:
        """Total number of cards."""
        return self.spades + self.clubs + self.hearts + self.diamonds

    def as_tuple(self) -> tuple[int, int, int, int]:
        """Counts as a 4-tuple in canonical :class:`Suit` order."""
        return (self.spades, self.clubs, self.hearts, self.diamonds)

    def as_dict(self) -> dict[str, int]:
        """Counts as a JSON-friendly mapping keyed by suit name."""
        return {suit.value: self[suit] for suit in Suit}

    def with_delta(self, suit: Suit, delta: int) -> SuitCounts:
        """Return a copy with ``delta`` added to ``suit``.

        Raises:
            ValueError: If the resulting count would be negative.
        """
        values = self.as_dict()
        values[suit.value] += delta
        return SuitCounts(**values)

    def largest_suits(self) -> tuple[Suit, ...]:
        """Suits tied for the largest count, in canonical order."""
        best = max(self[s] for s in Suit)
        return tuple(s for s in Suit if self[s] == best)


@dataclass(frozen=True, slots=True)
class DeckConfiguration:
    """One of the twelve legal Figgie deck compositions.

    Attributes:
        counts: Cards per suit; a permutation of :data:`SUIT_SIZES`.
    """

    counts: SuitCounts

    def __post_init__(self) -> None:
        """Validate that the composition is a legal Figgie deck."""
        if sorted(self.counts.as_tuple(), reverse=True) != sorted(SUIT_SIZES, reverse=True):
            msg = (
                f"illegal deck composition {self.counts.as_tuple()}, "
                f"expected a permutation of {SUIT_SIZES}"
            )
            raise ValueError(msg)

    @classmethod
    def from_counts(cls, spades: int, clubs: int, hearts: int, diamonds: int) -> Self:
        """Build a configuration from explicit per-suit counts."""
        return cls(SuitCounts(spades, clubs, hearts, diamonds))

    @property
    def common_suit(self) -> Suit:
        """The 12-card suit."""
        return next(s for s in Suit if self.counts[s] == 12)

    @property
    def goal_suit(self) -> Suit:
        """The paying suit: the same-colour counterpart of the common suit."""
        return self.common_suit.counterpart

    @property
    def goal_size(self) -> int:
        """Number of goal-suit cards in the deck (8 or 10)."""
        return self.counts[self.goal_suit]

    @property
    def majority_threshold(self) -> int:
        """Smallest holding that guarantees a strict majority of the goal suit.

        With an 8-card goal suit this is 5; with a 10-card goal suit it is 6.
        """
        return self.goal_size // 2 + 1

    @property
    def majority_bonus(self) -> int:
        """Pot remaining after per-card payouts: 120 for an 8-card goal, else 100."""
        return POT_SIZE - CARD_PAYOUT * self.goal_size

    def __str__(self) -> str:
        """Compact rendering, e.g. ``S12/C8/H10/D10 goal=clubs``."""
        body = "/".join(f"{s.symbol}{self.counts[s]}" for s in Suit)
        return f"{body} goal={self.goal_suit.value}"


def _build_all_configurations() -> tuple[DeckConfiguration, ...]:
    """Enumerate the twelve legal decks in the order used by DiSilvio et al. (2021).

    The ordering groups decks by common suit (spades, clubs, hearts, diamonds) and,
    within a group, by the position of the 8-card suit in canonical suit order. It is
    reproduced exactly so posterior vectors can be compared against the paper.
    """
    configurations: list[DeckConfiguration] = []
    for common in Suit:
        for small in Suit:
            if small == common:
                continue
            counts = {common: 12, small: 8}
            for suit in Suit:
                counts.setdefault(suit, 10)
            configurations.append(DeckConfiguration(SuitCounts.from_mapping(counts)))
    return tuple(configurations)


ALL_DECK_CONFIGURATIONS: Final[tuple[DeckConfiguration, ...]] = _build_all_configurations()
"""The twelve legal deck configurations, in canonical benchmark order."""

_CONFIGURATION_INDEX: Final[Mapping[tuple[int, int, int, int], int]] = {
    config.counts.as_tuple(): i for i, config in enumerate(ALL_DECK_CONFIGURATIONS)
}


def deck_configuration_index(configuration: DeckConfiguration) -> int:
    """Return the canonical index (0-11) of a deck configuration."""
    return _CONFIGURATION_INDEX[configuration.counts.as_tuple()]
