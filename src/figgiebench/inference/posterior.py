r"""Exact Bayesian inference over Figgie deck configurations.

Given a multiset of observed cards, the posterior over the twelve legal decks follows
from the multivariate hypergeometric likelihood

.. math::

    P(\\text{observed} \\mid \\text{deck}) =
        \\frac{\\prod_s \\binom{d_s}{o_s}}{\\binom{40}{n}}

where :math:`d_s` is the deck's count of suit :math:`s`, :math:`o_s` the observed count
and :math:`n` the number of observed cards. The denominator does not depend on the
deck, so it cancels during normalisation and the computation is exact in integers.

Two evidence sources feed this:

*Own hand.* Ten cards dealt uniformly at random. The exchangeability assumption holds
exactly, so :func:`posterior_from_hand` is an exact posterior.

*Order flow.* Trades reveal that specific cards exist outside your hand. Cards revealed
by trading are **not** a uniform random sample -- a fundamentalist buys the suit it
believes is the goal suit -- so treating them as one overstates confidence. FiggieBench
follows DiSilvio et al. (2021) in using the hypergeometric likelihood anyway, and the
resulting bias is measured rather than assumed away: ``belief_regret`` in the
evaluation layer compares every agent, including this one, against the hand-only
posterior that *is* exact.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import comb, prod

import numpy as np

from figgiebench.engine.cards import (
    ALL_DECK_CONFIGURATIONS,
    DECK_SIZE,
    Suit,
    SuitCounts,
)
from figgiebench.inference.belief import BeliefState, DeckPosterior

__all__ = [
    "CardCounter",
    "ImpossibleEvidenceError",
    "deck_likelihood_weights",
    "goal_probabilities",
    "posterior_from_counts",
    "posterior_from_hand",
]

type PlayerId = str


class ImpossibleEvidenceError(ValueError):
    """Raised when observed cards are inconsistent with every legal deck."""


def deck_likelihood_weights(observed: SuitCounts) -> list[int]:
    """Unnormalised likelihood of ``observed`` under each of the twelve decks.

    Computed in exact integer arithmetic. A weight of zero means the deck is ruled
    out: more cards of some suit were seen than that deck contains.
    """
    return [
        prod(comb(configuration.counts[suit], observed[suit]) for suit in Suit)
        for configuration in ALL_DECK_CONFIGURATIONS
    ]


def posterior_from_counts(
    observed: SuitCounts,
    *,
    prior: np.ndarray | None = None,
) -> DeckPosterior:
    """Posterior over deck configurations given a multiset of observed cards.

    Args:
        observed: Cards known to exist, aggregated by suit.
        prior: Optional length-12 prior over decks; defaults to uniform.

    Raises:
        ImpossibleEvidenceError: If the evidence is inconsistent with every deck.
        ValueError: If more than 40 cards are claimed to have been observed.
    """
    if observed.total > DECK_SIZE:
        msg = f"observed {observed.total} cards, deck holds {DECK_SIZE}"
        raise ValueError(msg)

    weights = np.array(deck_likelihood_weights(observed), dtype=np.float64)
    if prior is not None:
        prior_array = np.asarray(prior, dtype=np.float64)
        if prior_array.shape != (12,):
            msg = f"prior must have shape (12,), got {prior_array.shape}"
            raise ValueError(msg)
        if np.any(prior_array < 0):
            msg = "prior must be non-negative"
            raise ValueError(msg)
        weights = weights * prior_array

    if weights.sum() <= 0:
        msg = f"no legal deck can produce {observed.as_dict()}"
        raise ImpossibleEvidenceError(msg)
    return DeckPosterior.from_array(weights)


def posterior_from_hand(hand: SuitCounts) -> DeckPosterior:
    """Exact posterior over decks given only the dealt hand.

    This is the reference belief used to score every agent's calibration: it is the
    mathematically correct posterior for the information set every seat starts with.
    """
    return posterior_from_counts(hand)


def goal_probabilities(observed: SuitCounts, *, prior: np.ndarray | None = None) -> BeliefState:
    """Marginal probability that each suit is the goal suit."""
    return posterior_from_counts(observed, prior=prior).goal_probabilities()


@dataclass(slots=True)
class CardCounter:
    """Track how many distinct cards of each suit have been revealed.

    Implements Algorithm 3 of DiSilvio et al. (2021). Each player has a per-suit tally
    of cards *known* to be in their possession, seeded with the observer's own hand.
    When a seller delivers more cards of a suit than the observer knew they held, the
    surplus is new information: previously unseen cards have been revealed.

    The aggregate tally across players is the observed multiset fed to
    :func:`posterior_from_counts`.
    """

    owner: PlayerId
    player_ids: tuple[PlayerId, ...]
    known: dict[PlayerId, SuitCounts] = field(default_factory=dict)

    @classmethod
    def create(
        cls, owner: PlayerId, player_ids: tuple[PlayerId, ...], own_hand: SuitCounts
    ) -> CardCounter:
        """Start a counter from the observer's dealt hand."""
        known = {player_id: SuitCounts() for player_id in player_ids}
        known[owner] = own_hand
        return cls(owner=owner, player_ids=player_ids, known=known)

    def record_trade(self, buyer: PlayerId, seller: PlayerId, suit: Suit, volume: int = 1) -> None:
        """Update tallies after a print of ``volume`` cards of ``suit``."""
        seller_known = self.known[seller][suit]
        self.known[buyer] = self.known[buyer].with_delta(suit, volume)
        self.known[seller] = self.known[seller].with_delta(suit, -min(seller_known, volume))

    def observed(self) -> SuitCounts:
        """Total distinct cards revealed so far, by suit."""
        total = SuitCounts()
        for counts in self.known.values():
            total = total + counts
        return total

    def posterior(self) -> DeckPosterior:
        """Posterior implied by everything revealed so far.

        Falls back to the observer's own hand if order flow has produced evidence that
        no legal deck can explain, which can happen because the hypergeometric
        likelihood ignores the strategic selection behind trades.
        """
        try:
            return posterior_from_counts(self.observed())
        except ImpossibleEvidenceError:
            return posterior_from_counts(self.known[self.owner])
