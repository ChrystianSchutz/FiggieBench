"""Card valuation: turning a deck posterior into buy and sell prices.

A goal card is *not* worth ``P(goal) * $10``. The majority bonus makes value convex
and inventory-dependent:

* the first goal card is worth roughly its ``$10`` terminal payout,
* the card that takes a holding from 4 to 5 against an 8-card goal suit can be worth
  many times that, because it buys the bonus,
* once a strict majority is mathematically secured the optionality collapses back to
  ``$10`` per card,
* selling a pivotal card can cost far more than ``$10``, because it gives the bonus
  away.

Consequently buy value and sell value differ, exactly as DiSilvio et al. (2021)
observed. Two models are provided:

:class:`ReferenceValuation`
    The benchmark's reference. Computes the majority bonus exactly under an explicit
    opponent model, so ``EV_buy`` and ``EV_sell`` follow from the posterior with no
    free parameters. Used to score every agent's pricing quality.

:class:`PaperValuation`
    A faithful reimplementation of the 2021 paper's geometric heuristic, retained so
    the published fundamentalist baseline reproduces prior art rather than a
    reimagined version of it.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import comb
from typing import Protocol

import numpy as np

from figgiebench.engine.cards import (
    ALL_DECK_CONFIGURATIONS,
    DECK_SIZE,
    DeckConfiguration,
    Suit,
    SuitCounts,
)
from figgiebench.engine.state import GameRules
from figgiebench.inference.belief import DeckPosterior

__all__ = [
    "MajorityOutcome",
    "PaperValuation",
    "ReferenceValuation",
    "SuitValuation",
    "ValuationModel",
    "Valuations",
    "majority_outcome",
]


@dataclass(frozen=True, slots=True)
class MajorityOutcome:
    """Distribution of the majority bonus for one hypothetical holding."""

    expected_share: float
    p_strict_majority: float
    p_tie: float

    @property
    def p_any_share(self) -> float:
        """Probability of receiving any part of the bonus."""
        return self.p_strict_majority + self.p_tie


def _compositions(total: int, capacities: tuple[int, ...]) -> list[tuple[int, ...]]:
    """Every way to split ``total`` items into bins bounded by ``capacities``."""
    if not capacities:
        return [()] if total == 0 else []
    head, *rest = capacities
    rest_tuple = tuple(rest)
    remaining_capacity = sum(rest_tuple)
    results: list[tuple[int, ...]] = []
    low = max(0, total - remaining_capacity)
    for count in range(low, min(head, total) + 1):
        results.extend((count, *tail) for tail in _compositions(total - count, rest_tuple))
    return results


@lru_cache(maxsize=8192)
def majority_outcome(
    goal_size: int,
    majority_bonus: int,
    own_goal_cards: int,
    opponent_hand_sizes: tuple[int, ...],
) -> MajorityOutcome:
    """Exact distribution of the majority bonus under the exchangeable opponent model.

    The ``goal_size - own_goal_cards`` goal cards the agent does not hold are assumed
    to be located uniformly at random among the opponents' card slots -- a multivariate
    hypergeometric draw. This is exactly right at the deal and remains a well-defined
    reference afterwards; it deliberately ignores the (unobservable) information that
    an opponent's trading might carry about *their* holdings.

    Args:
        goal_size: Goal-suit cards in the deck (8 or 10).
        majority_bonus: Chips awarded to the majority holder(s).
        own_goal_cards: Hypothetical own holding of the goal suit.
        opponent_hand_sizes: Cards held by each opponent, in table order.

    Returns:
        Expected bonus, probability of a strict majority, and probability of a tie.
    """
    remaining = goal_size - own_goal_cards
    if remaining < 0:
        return MajorityOutcome(0.0, 0.0, 0.0)
    if not opponent_hand_sizes:
        return MajorityOutcome(float(majority_bonus), 1.0, 0.0)

    total_slots = sum(opponent_hand_sizes)
    denominator = comb(total_slots, remaining)
    if denominator == 0:
        return MajorityOutcome(0.0, 0.0, 0.0)

    expected = 0.0
    p_strict = 0.0
    p_tie = 0.0
    for allocation in _compositions(remaining, opponent_hand_sizes):
        weight = 1
        for size, count in zip(opponent_hand_sizes, allocation, strict=True):
            weight *= comb(size, count)
        if weight == 0:
            continue
        probability = weight / denominator
        best_opponent = max(allocation)
        if own_goal_cards > best_opponent:
            expected += probability * majority_bonus
            p_strict += probability
        elif own_goal_cards == best_opponent:
            tied = 1 + sum(1 for count in allocation if count == best_opponent)
            expected += probability * majority_bonus / tied
            p_tie += probability
    return MajorityOutcome(expected, p_strict, p_tie)


@dataclass(frozen=True, slots=True)
class SuitValuation:
    """Valuation of one suit at the agent's current inventory.

    Attributes:
        suit: The suit valued.
        holding: Cards of ``suit`` currently held.
        p_goal: Probability this suit is the goal suit.
        ev_hold: Expected settlement value of the current holding of this suit.
        ev_buy: Expected value added by acquiring one more card. The most a rational
            agent should pay.
        ev_sell: Expected value destroyed by giving one card away. The least a rational
            agent should accept.
        ev_terminal_card: The naive ``P(goal) * card_payout`` view, ignoring majority
            optionality. The gap to ``ev_buy`` is what "majority-value failure" means.
        p_majority: Probability of winning the bonus outright with the current holding.
        p_majority_tie: Probability of tying for the bonus.
        marginal_majority_ev: Part of ``ev_buy`` attributable to majority optionality.
    """

    suit: Suit
    holding: int
    p_goal: float
    ev_hold: float
    ev_buy: float
    ev_sell: float
    ev_terminal_card: float
    p_majority: float
    p_majority_tie: float
    marginal_majority_ev: float

    @property
    def fair_mid(self) -> float:
        """Midpoint of buy and sell value; the reference price for quote-error metrics."""
        return (self.ev_buy + self.ev_sell) / 2

    def as_dict(self) -> dict[str, float | int | str]:
        """JSON-friendly rendering used in tool responses and decision logs."""
        return {
            "suit": self.suit.value,
            "holding": int(self.holding),
            "p_goal": round(float(self.p_goal), 6),
            "ev_hold": round(float(self.ev_hold), 4),
            "ev_buy": round(float(self.ev_buy), 4),
            "ev_sell": round(float(self.ev_sell), 4),
            "ev_terminal_card": round(float(self.ev_terminal_card), 4),
            "p_majority": round(float(self.p_majority), 6),
            "p_majority_tie": round(float(self.p_majority_tie), 6),
            "marginal_majority_ev": round(float(self.marginal_majority_ev), 4),
        }


class Valuations(dict[Suit, SuitValuation]):
    """Per-suit valuations with a couple of convenience accessors."""

    def best_buy(self) -> SuitValuation:
        """Suit with the highest acquisition value."""
        return max(self.values(), key=lambda v: (v.ev_buy, -v.suit.order))

    def as_dict(self) -> dict[str, dict[str, float | int | str]]:
        """JSON-friendly rendering in canonical suit order."""
        return {suit.value: self[suit].as_dict() for suit in Suit if suit in self}


class ValuationModel(Protocol):
    """Maps a posterior plus an inventory to per-suit buy and sell values."""

    def evaluate(
        self,
        posterior: DeckPosterior,
        hand: SuitCounts,
        *,
        rules: GameRules,
        opponent_hand_sizes: tuple[int, ...] | None = None,
    ) -> Valuations:
        """Value every suit at the agent's current inventory."""
        ...


def _default_opponent_sizes(hand: SuitCounts, rules: GameRules) -> tuple[int, ...]:
    """Even split of the cards the agent does not hold across the other seats."""
    opponents = rules.num_players - 1
    if opponents <= 0:
        return ()
    remaining = DECK_SIZE - hand.total
    base, extra = divmod(remaining, opponents)
    return tuple(base + (1 if i < extra else 0) for i in range(opponents))


def _remove_one_card(sizes: tuple[int, ...]) -> tuple[int, ...]:
    """Opponent hand sizes after the agent buys one card from the largest holder."""
    if not sizes:
        return sizes
    index = max(range(len(sizes)), key=lambda i: sizes[i])
    if sizes[index] == 0:
        return sizes
    return tuple(size - 1 if i == index else size for i, size in enumerate(sizes))


def _add_one_card(sizes: tuple[int, ...]) -> tuple[int, ...]:
    """Opponent hand sizes after the agent sells one card to the smallest holder."""
    if not sizes:
        return sizes
    index = min(range(len(sizes)), key=lambda i: sizes[i])
    return tuple(size + 1 if i == index else size for i, size in enumerate(sizes))


@dataclass(frozen=True, slots=True)
class ReferenceValuation:
    """Exact expected-value model used as the benchmark reference.

    For each deck configuration the terminal value of holding ``n`` cards of suit
    ``s`` is ``card_payout * n + E[majority bonus]``, zero when ``s`` is not that
    deck's goal suit. Buy and sell values are the forward and backward differences of
    that quantity, averaged over the posterior.
    """

    def evaluate(
        self,
        posterior: DeckPosterior,
        hand: SuitCounts,
        *,
        rules: GameRules,
        opponent_hand_sizes: tuple[int, ...] | None = None,
    ) -> Valuations:
        """Value every suit at the agent's current inventory."""
        sizes = (
            _default_opponent_sizes(hand, rules)
            if opponent_hand_sizes is None
            else tuple(opponent_hand_sizes)
        )
        sizes_after_buy = _remove_one_card(sizes)
        sizes_after_sell = _add_one_card(sizes)
        weights = posterior.as_array()

        valuations = Valuations()
        for suit in Suit:
            holding = hand[suit]
            p_goal = 0.0
            ev_hold = ev_buy = ev_sell = 0.0
            p_majority = p_tie = 0.0
            for weight, configuration in zip(weights, ALL_DECK_CONFIGURATIONS, strict=True):
                if weight == 0.0 or configuration.goal_suit is not suit:
                    continue
                p_goal += weight
                goal_size = configuration.goal_size
                bonus = rules.majority_bonus(goal_size)

                current = majority_outcome(goal_size, bonus, holding, sizes)
                value_now = rules.card_payout * holding + current.expected_share
                ev_hold += weight * value_now
                p_majority += weight * current.p_strict_majority
                p_tie += weight * current.p_tie

                if holding + 1 <= goal_size:
                    after_buy = majority_outcome(goal_size, bonus, holding + 1, sizes_after_buy)
                    value_up = rules.card_payout * (holding + 1) + after_buy.expected_share
                else:
                    value_up = value_now
                ev_buy += weight * (value_up - value_now)

                if holding >= 1:
                    after_sell = majority_outcome(goal_size, bonus, holding - 1, sizes_after_sell)
                    value_down = rules.card_payout * (holding - 1) + after_sell.expected_share
                    ev_sell += weight * (value_now - value_down)

            terminal = p_goal * rules.card_payout
            valuations[suit] = SuitValuation(
                suit=suit,
                holding=holding,
                p_goal=p_goal,
                ev_hold=ev_hold,
                ev_buy=ev_buy,
                ev_sell=ev_sell if holding >= 1 else ev_buy,
                ev_terminal_card=terminal,
                p_majority=p_majority,
                p_majority_tie=p_tie,
                marginal_majority_ev=ev_buy - terminal,
            )
        return valuations


@dataclass(frozen=True, slots=True)
class PaperValuation:
    """Geometric majority heuristic from DiSilvio et al. (2021), section 2.3.

    The value a card contributes towards a majority is ``a_i * r**n`` for a holding of
    ``n``, zero once the majority threshold ``x_i`` is reached, with ``a_i`` chosen so
    the geometric series sums to the full bonus::

        a_i = p_i * (1 - r) / (1 - r ** x_i)

    Attributes:
        ratio: The ``r > 1`` growth factor. The paper does not publish its value, so it
            is treated as a swept parameter; the default reproduces the qualitative
            shape of the paper's Figure 2.
    """

    ratio: float = 2.0

    def __post_init__(self) -> None:
        """Validate the growth factor."""
        if self.ratio <= 1.0:
            msg = f"ratio must be greater than 1, got {self.ratio}"
            raise ValueError(msg)

    def _majority_component(
        self, configuration: DeckConfiguration, holding: int, bonus: int
    ) -> float:
        threshold = configuration.majority_threshold
        if holding >= threshold:
            return 0.0
        scale = bonus * (1.0 - self.ratio) / (1.0 - self.ratio**threshold)
        return float(scale * self.ratio**holding)

    def evaluate(
        self,
        posterior: DeckPosterior,
        hand: SuitCounts,
        *,
        rules: GameRules,
        opponent_hand_sizes: tuple[int, ...] | None = None,
    ) -> Valuations:
        """Value every suit at the agent's current inventory."""
        del opponent_hand_sizes  # the paper's heuristic does not model opponents
        weights = posterior.as_array()
        valuations = Valuations()
        for suit in Suit:
            holding = hand[suit]
            p_goal = 0.0
            ev_buy = ev_sell = ev_hold = 0.0
            for weight, configuration in zip(weights, ALL_DECK_CONFIGURATIONS, strict=True):
                if weight == 0.0 or configuration.goal_suit is not suit:
                    continue
                p_goal += weight
                bonus = rules.majority_bonus(configuration.goal_size)
                buy_value = rules.card_payout + self._majority_component(
                    configuration, holding, bonus
                )
                ev_buy += weight * buy_value
                if holding >= 1:
                    sell_value = rules.card_payout + self._majority_component(
                        configuration, holding - 1, bonus
                    )
                    ev_sell += weight * sell_value
                ev_hold += weight * rules.card_payout * holding

            terminal = p_goal * rules.card_payout
            valuations[suit] = SuitValuation(
                suit=suit,
                holding=holding,
                p_goal=p_goal,
                ev_hold=ev_hold,
                ev_buy=ev_buy,
                ev_sell=ev_sell if holding >= 1 else ev_buy,
                ev_terminal_card=terminal,
                p_majority=float("nan"),
                p_majority_tie=float("nan"),
                marginal_majority_ev=ev_buy - terminal,
            )
        return valuations


def reference_fair_values(
    posterior: DeckPosterior,
    hand: SuitCounts,
    rules: GameRules,
) -> dict[Suit, float]:
    """Convenience wrapper returning the reference mid price per suit."""
    valuations = ReferenceValuation().evaluate(posterior, hand, rules=rules)
    return {suit: valuations[suit].fair_mid for suit in Suit}


def posterior_entropy_bits(posterior: DeckPosterior) -> float:
    """Shannon entropy of a deck posterior, in bits."""
    probabilities = posterior.as_array()
    nonzero = probabilities[probabilities > 0]
    return float(-(nonzero * np.log2(nonzero)).sum())
