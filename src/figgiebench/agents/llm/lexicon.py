"""Naming schemes for the assets a model trades.

Models may already know Figgie. Published strategy advice ("your longest suit is
probably the common suit, so buy its partner") can be recalled rather than derived, and
a benchmark that cannot tell recall from reasoning is measuring the wrong thing.

The *discovery* lexicon renames the suits to A/B/C/D and states the family structure as
mechanics, without the words that make the memory retrievable. This does not guarantee
decontamination -- the structure is still recognisable to a model that thinks about it,
which is precisely the point -- but it removes the shortcut of pattern-matching the
name. Results under the two lexicons belong on separate leaderboards.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

from figgiebench.engine.cards import Suit

__all__ = ["Lexicon", "abstract_lexicon", "standard_lexicon"]

_STANDARD_ALIASES: Final[Mapping[str, Suit]] = {
    "spades": Suit.SPADES,
    "spade": Suit.SPADES,
    "s": Suit.SPADES,
    "♠": Suit.SPADES,
    "clubs": Suit.CLUBS,
    "club": Suit.CLUBS,
    "c": Suit.CLUBS,
    "♣": Suit.CLUBS,
    "hearts": Suit.HEARTS,
    "heart": Suit.HEARTS,
    "h": Suit.HEARTS,
    "♥": Suit.HEARTS,
    "diamonds": Suit.DIAMONDS,
    "diamond": Suit.DIAMONDS,
    "d": Suit.DIAMONDS,
    "♦": Suit.DIAMONDS,
}


@dataclass(frozen=True, slots=True)
class Lexicon:
    """A mapping between engine suits and the labels a model sees.

    Attributes:
        name: Identifier recorded with the run; part of the track definition.
        labels: Engine suit to model-visible label.
        family_word: What the prompt calls a colour pair.
        asset_word: What the prompt calls a suit.
    """

    name: str
    labels: Mapping[Suit, str]
    family_word: str = "colour"
    asset_word: str = "suit"

    def label(self, suit: Suit) -> str:
        """Model-visible label for one suit."""
        return self.labels[suit]

    @property
    def all_labels(self) -> tuple[str, ...]:
        """Labels in canonical suit order; also the JSON-schema enum."""
        return tuple(self.labels[suit] for suit in Suit)

    def families(self) -> tuple[tuple[str, str], ...]:
        """The two same-family label pairs, in canonical order."""
        seen: set[Suit] = set()
        pairs: list[tuple[str, str]] = []
        for suit in Suit:
            if suit in seen:
                continue
            partner = suit.counterpart
            seen.update({suit, partner})
            pairs.append((self.label(suit), self.label(partner)))
        return tuple(pairs)

    def to_suit(self, token: object) -> Suit | None:
        """Resolve a model-supplied label to a suit, or ``None`` if unrecognised.

        Matching is case-insensitive and tolerates surrounding whitespace. Standard
        suit names and symbols are always accepted, so a model that answers "hearts"
        under the discovery lexicon is understood -- and the fact that it did is
        recorded as a coercion rather than hidden.
        """
        if not isinstance(token, str):
            return None
        cleaned = token.strip().lower()
        if not cleaned:
            return None
        for suit, label in self.labels.items():
            if cleaned == label.lower():
                return suit
        return _STANDARD_ALIASES.get(cleaned)

    def describe(self) -> dict[str, object]:
        """Manifest entry for this lexicon."""
        return {
            "name": self.name,
            "labels": {suit.value: label for suit, label in self.labels.items()},
        }


def standard_lexicon() -> Lexicon:
    """Real suit names. The default for every published track except discovery."""
    return Lexicon(name="standard", labels={suit: suit.value for suit in Suit})


def abstract_lexicon() -> Lexicon:
    """A/B/C/D asset labels, preserving the family structure.

    ``A``/``B`` are one family and ``C``/``D`` the other, mirroring the black and red
    pairs exactly, so the inference problem is unchanged while the name is not.
    """
    return Lexicon(
        name="discovery",
        labels={Suit.SPADES: "A", Suit.CLUBS: "B", Suit.HEARTS: "C", Suit.DIAMONDS: "D"},
        family_word="family",
        asset_word="asset",
    )


LEXICONS: Final[Mapping[str, Lexicon]] = {
    "standard": standard_lexicon(),
    "discovery": abstract_lexicon(),
}
"""Lexicons selectable by name from a config."""
