"""The deck posterior, checked against brute force and Monte Carlo."""

from __future__ import annotations

from collections import Counter
from math import comb

import numpy as np
import pytest
from scipy.stats import multivariate_hypergeom

from figgiebench.engine.cards import (
    ALL_DECK_CONFIGURATIONS,
    Suit,
    SuitCounts,
)
from figgiebench.inference.belief import DeckPosterior
from figgiebench.inference.posterior import (
    CardCounter,
    ImpossibleEvidenceError,
    deck_likelihood_weights,
    goal_probabilities,
    posterior_from_counts,
    posterior_from_hand,
)

PLAYERS = ("alice", "bob", "carol", "dave")


def test_no_evidence_leaves_the_uniform_prior():
    posterior = posterior_from_counts(SuitCounts())
    assert posterior.as_array() == pytest.approx(np.full(12, 1 / 12))
    assert goal_probabilities(SuitCounts()).as_dict() == pytest.approx(
        dict.fromkeys((s.value for s in Suit), 0.25)
    )


def test_posterior_sums_to_one_and_marginalises_consistently():
    hand = SuitCounts(spades=6, clubs=2, hearts=1, diamonds=1)
    posterior = posterior_from_hand(hand)
    assert sum(posterior.probabilities) == pytest.approx(1.0)
    belief = posterior.goal_probabilities()
    assert sum(belief.as_dict().values()) == pytest.approx(1.0)


def test_a_long_suit_raises_its_partners_goal_probability():
    """Six spades makes spades the likely 12-card suit, so clubs becomes the favourite."""
    belief = goal_probabilities(SuitCounts(spades=6, clubs=2, hearts=1, diamonds=1))
    assert belief.argmax_suit is Suit.CLUBS
    assert belief[Suit.CLUBS] > 0.5
    assert belief[Suit.HEARTS] == pytest.approx(belief[Suit.DIAMONDS])


def test_impossible_evidence_is_reported_not_silently_renormalised():
    with pytest.raises(ImpossibleEvidenceError):
        posterior_from_counts(SuitCounts(spades=11, clubs=11, hearts=10, diamonds=8))


def test_seeing_more_than_a_deck_is_rejected():
    with pytest.raises(ValueError, match="deck holds 40"):
        posterior_from_counts(SuitCounts(spades=12, clubs=12, hearts=12, diamonds=12))


def test_likelihood_matches_the_hypergeometric_formula_by_hand():
    observed = SuitCounts(spades=3, clubs=1)
    weights = deck_likelihood_weights(observed)
    for weight, configuration in zip(weights, ALL_DECK_CONFIGURATIONS, strict=True):
        expected = comb(configuration.counts[Suit.SPADES], 3) * comb(
            configuration.counts[Suit.CLUBS], 1
        )
        assert weight == expected


@pytest.mark.parametrize(
    "hand",
    [
        SuitCounts(spades=4, clubs=3, hearts=2, diamonds=1),
        SuitCounts(spades=3, clubs=3, hearts=2, diamonds=2),
        SuitCounts(spades=5, clubs=3, hearts=1, diamonds=1),
    ],
)
@pytest.mark.slow
def test_posterior_matches_monte_carlo(hand: SuitCounts):
    """Differential test: deal many random hands and count which decks produce this one."""
    rng = np.random.default_rng(20260905)
    trials = 300_000
    counts: Counter[int] = Counter()
    deck_arrays = [np.array(c.counts.as_tuple()) for c in ALL_DECK_CONFIGURATIONS]
    target = np.array(hand.as_tuple())

    for _ in range(trials):
        index = int(rng.integers(0, 12))
        deck = np.repeat(np.arange(4), deck_arrays[index])
        rng.shuffle(deck)
        drawn = np.bincount(deck[: hand.total], minlength=4)
        if np.array_equal(drawn, target):
            counts[index] += 1

    observed_total = sum(counts.values())
    assert observed_total > 200, "hand is too rare for a reliable Monte Carlo check"
    empirical = np.array([counts[i] / observed_total for i in range(12)])
    exact = posterior_from_hand(hand).as_array()
    # Sampling error on ~1e3-1e5 hits; 0.03 absolute is comfortably outside the noise
    # for any real disagreement between the formula and the deal.
    assert np.max(np.abs(empirical - exact)) < 0.03


@pytest.mark.parametrize(
    "hand",
    [
        SuitCounts(spades=10),
        SuitCounts(spades=8, clubs=1, hearts=1),
        SuitCounts(spades=4, clubs=3, hearts=2, diamonds=1),
        SuitCounts(spades=3, clubs=3, hearts=2, diamonds=2),
        SuitCounts(spades=2, clubs=2, hearts=3, diamonds=3),
    ],
)
def test_posterior_matches_an_independent_implementation(hand: SuitCounts):
    """Differential test against SciPy's multivariate hypergeometric PMF.

    Covers the hands that are too rare to reach by sampling, which is precisely where
    a combinatorial slip would hide.
    """
    likelihoods = np.array(
        [
            multivariate_hypergeom.pmf(
                x=list(hand.as_tuple()),
                m=list(configuration.counts.as_tuple()),
                n=hand.total,
            )
            for configuration in ALL_DECK_CONFIGURATIONS
        ]
    )
    expected = likelihoods / likelihoods.sum()
    assert posterior_from_hand(hand).as_array() == pytest.approx(expected, abs=1e-12)


def test_posterior_is_invariant_to_suit_relabelling_within_a_colour():
    a = goal_probabilities(SuitCounts(spades=6, clubs=2, hearts=1, diamonds=1))
    b = goal_probabilities(SuitCounts(spades=2, clubs=6, hearts=1, diamonds=1))
    assert a[Suit.CLUBS] == pytest.approx(b[Suit.SPADES])
    assert a[Suit.SPADES] == pytest.approx(b[Suit.CLUBS])


def test_prior_is_applied():
    prior = np.zeros(12)
    prior[3] = 1.0
    posterior = posterior_from_counts(SuitCounts(spades=1), prior=prior)
    assert posterior.as_array()[3] == pytest.approx(1.0)


def test_prior_must_be_well_formed():
    with pytest.raises(ValueError, match="shape"):
        posterior_from_counts(SuitCounts(), prior=np.ones(5))
    with pytest.raises(ValueError, match="non-negative"):
        posterior_from_counts(SuitCounts(), prior=-np.ones(12))


class TestCardCounter:
    def test_starts_from_the_owners_hand(self):
        hand = SuitCounts(spades=4, clubs=3, hearts=2, diamonds=1)
        counter = CardCounter.create("alice", PLAYERS, hand)
        assert counter.observed() == hand

    def test_a_sale_by_an_unknown_holder_reveals_a_new_card(self):
        counter = CardCounter.create("alice", PLAYERS, SuitCounts(spades=10))
        counter.record_trade(buyer="bob", seller="carol", suit=Suit.HEARTS)
        assert counter.observed()[Suit.HEARTS] == 1

    def test_recirculating_the_same_card_is_not_double_counted(self):
        counter = CardCounter.create("alice", PLAYERS, SuitCounts(spades=10))
        counter.record_trade(buyer="bob", seller="carol", suit=Suit.HEARTS)
        counter.record_trade(buyer="dave", seller="bob", suit=Suit.HEARTS)
        counter.record_trade(buyer="carol", seller="dave", suit=Suit.HEARTS)
        assert counter.observed()[Suit.HEARTS] == 1

    def test_repeated_sales_by_the_same_holder_reveal_more_cards(self):
        counter = CardCounter.create("alice", PLAYERS, SuitCounts(spades=10))
        counter.record_trade(buyer="bob", seller="carol", suit=Suit.HEARTS)
        counter.record_trade(buyer="dave", seller="carol", suit=Suit.HEARTS)
        assert counter.observed()[Suit.HEARTS] == 2

    def test_observations_never_exceed_the_deck(self):
        counter = CardCounter.create("alice", PLAYERS, SuitCounts(spades=10))
        for i in range(60):
            buyer, seller = PLAYERS[i % 4], PLAYERS[(i + 1) % 4]
            counter.record_trade(buyer=buyer, seller=seller, suit=Suit.HEARTS)
        assert counter.observed().total <= 40

    def test_falls_back_to_the_hand_when_flow_implies_an_impossible_deck(self):
        counter = CardCounter.create("alice", PLAYERS, SuitCounts(spades=10))
        for i in range(11):
            counter.record_trade(buyer=PLAYERS[i % 3 + 1], seller="dave", suit=Suit.CLUBS)
            counter.known["dave"] = SuitCounts()
        posterior = counter.posterior()
        assert isinstance(posterior, DeckPosterior)
        assert sum(posterior.probabilities) == pytest.approx(1.0)
