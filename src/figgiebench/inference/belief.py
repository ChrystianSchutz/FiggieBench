"""Belief representations shared by algorithmic and LLM agents.

Two levels of belief are supported:

``DeckPosterior``
    A distribution over the twelve legal deck configurations. This is the sufficient
    statistic: goal-suit probabilities are a deterministic function of it.

``BeliefState``
    A distribution over which suit is the goal suit. This is what LLM agents report
    and what the calibration metrics score, because asking a language model for a
    12-way deck posterior mostly measures its arithmetic, not its inference.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from figgiebench.engine.cards import ALL_DECK_CONFIGURATIONS, Suit

__all__ = ["PROBABILITY_TOLERANCE", "BeliefState", "DeckPosterior", "uniform_belief"]

PROBABILITY_TOLERANCE = 1e-6
"""How far a reported distribution may sum from 1.0 before it is rejected."""


class BeliefState(BaseModel):
    """A probability distribution over which suit is the goal suit."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    spades: float = Field(ge=0.0, le=1.0)
    clubs: float = Field(ge=0.0, le=1.0)
    hearts: float = Field(ge=0.0, le=1.0)
    diamonds: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_normalised(self) -> BeliefState:
        total = self.spades + self.clubs + self.hearts + self.diamonds
        if abs(total - 1.0) > PROBABILITY_TOLERANCE:
            msg = f"goal-suit probabilities must sum to 1, got {total!r}"
            raise ValueError(msg)
        return self

    def __getitem__(self, suit: Suit) -> float:
        """Probability that ``suit`` is the goal suit."""
        value: float = getattr(self, suit.value)
        return value

    @classmethod
    def from_mapping(cls, values: Mapping[Suit | str, float]) -> BeliefState:
        """Build a belief from a mapping keyed by suit or suit name."""
        resolved = {
            suit.value: float(values.get(suit, values.get(suit.value, 0.0))) for suit in Suit
        }
        return cls(**resolved)

    @classmethod
    def coerce(cls, values: Mapping[Suit | str, float]) -> tuple[BeliefState, bool]:
        """Build a belief, renormalising if needed.

        Language models routinely emit probabilities that sum to 0.99 or 1.01.
        Renormalising is applied identically to every model and the fact that it
        happened is recorded, so it cannot silently favour one model over another.

        Returns:
            The belief and whether renormalisation was necessary.

        Raises:
            ValueError: If any value is negative or they sum to zero.
        """
        raw = {suit: float(values.get(suit, values.get(suit.value, 0.0))) for suit in Suit}
        if any(v < 0 for v in raw.values()):
            msg = f"negative probability in {raw}"
            raise ValueError(msg)
        total = sum(raw.values())
        if total <= 0:
            msg = "goal-suit probabilities sum to zero"
            raise ValueError(msg)
        renormalised = abs(total - 1.0) > PROBABILITY_TOLERANCE
        return cls(**{suit.value: raw[suit] / total for suit in Suit}), renormalised

    def as_array(self) -> np.ndarray:
        """Probabilities as a length-4 array in canonical suit order."""
        return np.array([self[suit] for suit in Suit], dtype=np.float64)

    def as_dict(self) -> dict[str, float]:
        """JSON-friendly rendering."""
        return {suit.value: self[suit] for suit in Suit}

    @property
    def argmax_suit(self) -> Suit:
        """Most likely goal suit; ties break in canonical suit order."""
        return max(Suit, key=lambda suit: (self[suit], -suit.order))

    @property
    def entropy_bits(self) -> float:
        """Shannon entropy in bits; 2.0 for a uniform belief, 0.0 for certainty."""
        probabilities = self.as_array()
        nonzero = probabilities[probabilities > 0]
        return float(-(nonzero * np.log2(nonzero)).sum())


def uniform_belief() -> BeliefState:
    """The belief held before seeing any cards."""
    return BeliefState(spades=0.25, clubs=0.25, hearts=0.25, diamonds=0.25)


class DeckPosterior(BaseModel):
    """A distribution over the twelve legal deck configurations."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    probabilities: tuple[float, ...] = Field(min_length=12, max_length=12)

    @model_validator(mode="after")
    def _check_normalised(self) -> DeckPosterior:
        if any(p < 0 for p in self.probabilities):
            msg = f"negative probability in {self.probabilities}"
            raise ValueError(msg)
        total = sum(self.probabilities)
        if abs(total - 1.0) > PROBABILITY_TOLERANCE:
            msg = f"deck posterior must sum to 1, got {total!r}"
            raise ValueError(msg)
        return self

    @classmethod
    def uniform(cls) -> DeckPosterior:
        """The prior before any cards are seen."""
        return cls(probabilities=tuple([1.0 / 12] * 12))

    @classmethod
    def from_array(cls, values: Sequence[float] | np.ndarray) -> DeckPosterior:
        """Build from an array of unnormalised non-negative weights."""
        array = np.asarray(values, dtype=np.float64)
        if array.shape != (12,):
            msg = f"expected 12 weights, got shape {array.shape}"
            raise ValueError(msg)
        total = array.sum()
        if total <= 0:
            msg = "deck posterior weights sum to zero: the evidence is impossible"
            raise ValueError(msg)
        return cls(probabilities=tuple(float(v) for v in array / total))

    def as_array(self) -> np.ndarray:
        """Probabilities as a length-12 array in canonical deck order."""
        return np.array(self.probabilities, dtype=np.float64)

    def goal_probabilities(self) -> BeliefState:
        """Marginalise the deck posterior down to goal-suit probabilities."""
        marginal = dict.fromkeys(Suit, 0.0)
        for probability, configuration in zip(
            self.probabilities, ALL_DECK_CONFIGURATIONS, strict=True
        ):
            marginal[configuration.goal_suit] += probability
        return BeliefState.from_mapping({suit.value: marginal[suit] for suit in Suit})

    def as_dict(self) -> dict[str, float]:
        """JSON-friendly rendering keyed by deck index."""
        return {f"deck_{i}": p for i, p in enumerate(self.probabilities)}
