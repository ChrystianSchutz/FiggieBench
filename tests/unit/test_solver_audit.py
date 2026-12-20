"""Exhaust all possible terminal goal-card transfers against the engine's settlement."""

from itertools import combinations_with_replacement
from math import comb, prod

import numpy as np
import pytest

from figgiebench.agents.algorithmic.solver import _payoff_table, _worlds
from figgiebench.engine.cards import ALL_DECK_CONFIGURATIONS, Suit, SuitCounts
from figgiebench.engine.settlement import settle
from figgiebench.engine.state import GameRules


@pytest.mark.parametrize("size", [8, 10])
@pytest.mark.parametrize("rules", [GameRules(), GameRules(ante=51, card_payout=7)])
def test_every_feasible_named_transfer_matches_pot_delta(size: int, rules: GameRules) -> None:
    players = ("a", "b", "c", "d")
    payouts: dict[tuple[int, ...], tuple[int, ...]] = {}
    for a, b, c in combinations_with_replacement(range(size + 1), 3):
        counts: tuple[int, ...] = (a, b - a, c - b, size - c)
        settlement = settle(
            goal_suit=Suit.CLUBS,
            goal_size=size,
            hands={p: SuitCounts(clubs=n) for p, n in zip(players, counts, strict=True)},
            player_ids=players,
            rules=rules,
        )
        payouts[counts] = tuple(s.pot_total for s in settlement.per_player)
    for counts, chips in payouts.items():
        for seat, own in enumerate(counts):
            opponents = [i for i in range(4) if i != seat]
            key = counts[opponents[0]], counts[opponents[1]]
            buy, sell = _payoff_table(
                size, own, rules.majority_bonus(size), seat, rules.card_payout, majority_weight=1
            )
            for col, other in enumerate(opponents):
                if counts[other]:
                    received = list(counts)
                    received[seat] += 1
                    received[other] -= 1
                    assert buy[key][col] == payouts[tuple(received)][seat] - chips[seat]
                else:
                    assert buy[key][col] == 0
                if own:
                    given = list(counts)
                    given[seat] -= 1
                    given[other] += 1
                    assert sell[key][col] == chips[seat] - payouts[tuple(given)][seat]
                else:
                    assert sell[key][col] == 0
            eligible = [col for col, other in enumerate(opponents) if counts[other]]
            assert buy[key][3] == (np.mean(buy[key][eligible]) if eligible else 0)
            assert sell[key][3] == np.mean(sell[key][:3])


def test_two_distinct_sellers_for_every_possible_private_hand() -> None:
    # Of 30 unseen positions, ten belong to each opponent. Inclusion-exclusion
    # gives the probability that each of two named hands contains this suit.
    for a, b, c in combinations_with_replacement(range(11), 3):
        hand = SuitCounts(a, b - a, c - b, 10 - c)
        for suit in Suit:
            expected = np.zeros(4)
            for deck in ALL_DECK_CONFIGURATIONS:
                hand_mass = prod(comb(deck.counts[s], hand[s]) for s in Suit)
                if not hand_mass:
                    continue
                unseen = deck.counts[suit] - hand[suit]
                total = comb(30, unseen)
                joint = total - 2 * comb(20, unseen) + comb(10, unseen)
                expected[deck.goal_suit.order] += hand_mass * joint / total
            floors = tuple((1, 1, 0) if s == suit else (0, 0, 0) for s in Suit)
            actual = np.zeros(4)
            for world in _worlds(hand, floors):
                actual[world.suit.order] += world.mass.sum()
            np.testing.assert_allclose(actual, expected / expected.sum(), atol=1e-13, rtol=1e-12)
