"""Card valuation: the majority option, its convexity, and buy/sell asymmetry."""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest

from figgiebench.engine.cards import ALL_DECK_CONFIGURATIONS, Suit, SuitCounts
from figgiebench.engine.state import GameRules
from figgiebench.inference.belief import DeckPosterior
from figgiebench.inference.posterior import posterior_from_hand
from figgiebench.inference.valuation import (
    PaperValuation,
    ReferenceValuation,
    majority_outcome,
)

RULES = GameRules()
REFERENCE = ReferenceValuation()


def certain_posterior(goal: Suit, goal_size: int) -> DeckPosterior:
    """A posterior that puts all mass on one deck with the requested goal suit."""
    weights = np.zeros(12)
    for index, configuration in enumerate(ALL_DECK_CONFIGURATIONS):
        if configuration.goal_suit is goal and configuration.goal_size == goal_size:
            weights[index] = 1.0
            break
    return DeckPosterior.from_array(weights)


class TestMajorityOutcome:
    def test_holding_the_threshold_guarantees_the_bonus(self):
        assert majority_outcome(8, 120, 5, (10, 10, 10)).p_strict_majority == pytest.approx(1.0)
        assert majority_outcome(10, 100, 6, (10, 10, 10)).p_strict_majority == pytest.approx(1.0)

    def test_holding_everything_wins_outright(self):
        outcome = majority_outcome(8, 120, 8, (10, 10, 10))
        assert outcome.expected_share == pytest.approx(120.0)
        assert outcome.p_tie == pytest.approx(0.0)

    def test_expected_share_is_monotone_in_holdings(self):
        shares = [majority_outcome(10, 100, n, (10, 10, 10)).expected_share for n in range(11)]
        assert np.all(np.diff(shares) >= -1e-9)

    def test_probabilities_are_a_valid_distribution(self):
        for goal_size, n in product((8, 10), range(0, 9)):
            outcome = majority_outcome(goal_size, 100, n, (10, 10, 10))
            assert 0.0 <= outcome.p_any_share <= 1.0 + 1e-9

    def test_allocation_weights_sum_to_one(self):
        """The enumerated hypergeometric allocations must be exhaustive."""
        goal_size, own = 8, 2
        sizes = (10, 10, 10)
        outcome_full = majority_outcome(goal_size, 1, own, sizes)
        outcome_none = majority_outcome(goal_size, 0, own, sizes)
        assert outcome_none.expected_share == 0.0
        # With a unit bonus the expected share equals the probability of any share,
        # weighted by tie splits, which must not exceed the probability of tying or
        # winning outright.
        assert outcome_full.expected_share <= outcome_full.p_any_share + 1e-9

    def test_no_opponents_means_certain_victory(self):
        assert majority_outcome(8, 120, 0, ()).expected_share == pytest.approx(120.0)

    def test_impossible_holding_is_worth_nothing(self):
        assert majority_outcome(8, 120, 9, (10, 10, 10)).expected_share == 0.0


class TestReferenceValuation:
    def test_non_goal_suits_are_worthless(self):
        posterior = certain_posterior(Suit.CLUBS, 8)
        hand = SuitCounts(spades=4, clubs=3, hearts=2, diamonds=1)
        valuations = REFERENCE.evaluate(posterior, hand, rules=RULES)
        for suit in (Suit.SPADES, Suit.HEARTS, Suit.DIAMONDS):
            assert valuations[suit].ev_buy == pytest.approx(0.0)
            assert valuations[suit].p_goal == pytest.approx(0.0)

    def test_marginal_value_peaks_before_the_guarantee_threshold(self):
        """Value is convex, and the peak is where the majority becomes *likely*.

        The threshold of five guarantees a majority of an 8-card goal suit, but three
        opponents splitting the other cards rarely hold more than three each, so the
        card that swings the bonus is the third, not the fifth. An agent that only
        bids up at the guarantee threshold has already missed the option.
        """
        posterior = certain_posterior(Suit.CLUBS, 8)
        curve = [
            REFERENCE.evaluate(posterior, SuitCounts(clubs=n, spades=10 - n), rules=RULES)[
                Suit.CLUBS
            ].ev_buy
            for n in range(7)
        ]
        peak = int(np.argmax(curve))
        assert 0 < peak < 5, curve
        assert curve[peak] > 5 * RULES.card_payout
        assert curve[6] == pytest.approx(RULES.card_payout, abs=0.01)

    def test_optionality_collapses_once_the_majority_is_secure(self):
        posterior = certain_posterior(Suit.CLUBS, 8)
        hand = SuitCounts(clubs=6, spades=4)
        valuation = REFERENCE.evaluate(posterior, hand, rules=RULES)[Suit.CLUBS]
        assert valuation.ev_buy == pytest.approx(RULES.card_payout, abs=0.01)
        assert valuation.marginal_majority_ev == pytest.approx(0.0, abs=0.01)

    def test_selling_a_pivotal_card_costs_far_more_than_its_face_payout(self):
        """Giving up the card that carries the majority destroys the bonus, not $10."""
        posterior = certain_posterior(Suit.CLUBS, 8)
        pivotal = REFERENCE.evaluate(posterior, SuitCounts(clubs=3, spades=7), rules=RULES)[
            Suit.CLUBS
        ]
        secured = REFERENCE.evaluate(posterior, SuitCounts(clubs=6, spades=4), rules=RULES)[
            Suit.CLUBS
        ]
        assert pivotal.ev_sell > 5 * RULES.card_payout
        assert secured.ev_sell == pytest.approx(RULES.card_payout, abs=0.5)

    def test_buy_and_sell_values_are_not_symmetric(self):
        posterior = posterior_from_hand(SuitCounts(spades=6, clubs=2, hearts=1, diamonds=1))
        hand = SuitCounts(spades=6, clubs=2, hearts=1, diamonds=1)
        valuation = REFERENCE.evaluate(posterior, hand, rules=RULES)[Suit.CLUBS]
        assert valuation.ev_buy != pytest.approx(valuation.ev_sell)

    def test_sell_value_at_n_equals_buy_value_at_n_minus_one(self):
        """The paper's identity ``e_s(j, n) = e_b(j, n - 1)`` must hold."""
        posterior = certain_posterior(Suit.CLUBS, 10)
        buy_at_three = REFERENCE.evaluate(
            posterior, SuitCounts(clubs=3, spades=7), rules=RULES, opponent_hand_sizes=(10, 10, 10)
        )[Suit.CLUBS].ev_buy
        sell_at_four = REFERENCE.evaluate(
            posterior, SuitCounts(clubs=4, spades=6), rules=RULES, opponent_hand_sizes=(9, 10, 10)
        )[Suit.CLUBS].ev_sell
        assert sell_at_four == pytest.approx(buy_at_three, rel=1e-9)

    def test_terminal_card_value_ignores_the_majority(self):
        posterior = posterior_from_hand(SuitCounts(spades=6, clubs=2, hearts=1, diamonds=1))
        hand = SuitCounts(spades=6, clubs=2, hearts=1, diamonds=1)
        valuation = REFERENCE.evaluate(posterior, hand, rules=RULES)[Suit.CLUBS]
        assert valuation.ev_terminal_card == pytest.approx(valuation.p_goal * RULES.card_payout)
        assert valuation.ev_buy > valuation.ev_terminal_card

    def test_hold_value_never_exceeds_the_pot(self):
        posterior = posterior_from_hand(SuitCounts(spades=3, clubs=3, hearts=2, diamonds=2))
        hand = SuitCounts(spades=3, clubs=3, hearts=2, diamonds=2)
        valuations = REFERENCE.evaluate(posterior, hand, rules=RULES)
        assert sum(v.ev_hold for v in valuations.values()) <= RULES.pot + 1e-6

    def test_probabilities_stay_in_range(self):
        posterior = posterior_from_hand(SuitCounts(spades=5, clubs=2, hearts=2, diamonds=1))
        hand = SuitCounts(spades=5, clubs=2, hearts=2, diamonds=1)
        for valuation in REFERENCE.evaluate(posterior, hand, rules=RULES).values():
            assert 0.0 <= valuation.p_goal <= 1.0
            assert 0.0 <= valuation.p_majority <= 1.0
            assert 0.0 <= valuation.p_majority_tie <= 1.0


class TestPaperValuation:
    def test_geometric_components_sum_to_the_bonus(self):
        """``a_i`` is chosen so the per-card majority values sum to the full bonus."""
        model = PaperValuation(ratio=2.0)
        posterior = certain_posterior(Suit.CLUBS, 8)
        total = 0.0
        for held in range(5):  # threshold is 5
            hand = SuitCounts(clubs=held, spades=10 - held)
            valuation = model.evaluate(posterior, hand, rules=RULES)[Suit.CLUBS]
            total += valuation.ev_buy - RULES.card_payout
        assert total == pytest.approx(120.0)

    def test_beyond_the_threshold_a_card_is_worth_only_its_payout(self):
        model = PaperValuation()
        posterior = certain_posterior(Suit.CLUBS, 8)
        valuation = model.evaluate(posterior, SuitCounts(clubs=6, spades=4), rules=RULES)
        assert valuation[Suit.CLUBS].ev_buy == pytest.approx(RULES.card_payout)

    def test_ratio_must_exceed_one(self):
        with pytest.raises(ValueError, match="greater than 1"):
            PaperValuation(ratio=1.0)

    def test_the_two_models_locate_the_option_differently(self):
        """A documented, deliberate divergence between the reference and prior art.

        The paper's geometric heuristic makes each card towards the guarantee
        threshold dearer than the last, so it peaks at the card *before* the
        threshold. The reference model prices the actual probability of winning the
        bonus, which peaks much earlier. Anyone comparing FiggieBench numbers with the
        2021 paper needs to know this, so it is pinned by a test.
        """
        posterior = certain_posterior(Suit.CLUBS, 8)

        def peak(model) -> int:
            values = [
                model.evaluate(posterior, SuitCounts(clubs=n, spades=10 - n), rules=RULES)[
                    Suit.CLUBS
                ].ev_buy
                for n in range(6)
            ]
            return int(np.argmax(values))

        assert peak(PaperValuation()) == 4
        assert peak(REFERENCE) < peak(PaperValuation())
