"""Pot distribution, including the awkward ties."""

from __future__ import annotations

import pytest

from figgiebench.engine.cards import Suit, SuitCounts
from figgiebench.engine.settlement import settle
from figgiebench.engine.state import GameRules

PLAYERS = ("alice", "bob", "carol", "dave")
GOAL = Suit.CLUBS


def hands(*counts: int) -> dict[str, SuitCounts]:
    """Build hands where each seat holds ``counts[i]`` clubs, padded with spades."""
    return {
        player: SuitCounts(clubs=goal, spades=10 - goal)
        for player, goal in zip(PLAYERS, counts, strict=True)
    }


def test_eight_card_goal_pays_ten_each_and_a_120_bonus(rules: GameRules):
    settlement = settle(
        goal_suit=GOAL, goal_size=8, hands=hands(5, 1, 1, 1), player_ids=PLAYERS, rules=rules
    )
    alice = settlement.for_player("alice")
    assert settlement.majority_bonus == 120
    assert alice.card_payout == 50
    assert alice.majority_share == 120
    assert alice.pot_total == 170
    assert settlement.distributed == 200


def test_ten_card_goal_pays_a_100_bonus(rules: GameRules):
    settlement = settle(
        goal_suit=GOAL, goal_size=10, hands=hands(6, 2, 1, 1), player_ids=PLAYERS, rules=rules
    )
    assert settlement.majority_bonus == 100
    assert settlement.for_player("alice").majority_share == 100
    assert settlement.distributed == 200


def test_two_way_tie_splits_the_bonus(rules: GameRules):
    settlement = settle(
        goal_suit=GOAL, goal_size=8, hands=hands(3, 3, 1, 1), player_ids=PLAYERS, rules=rules
    )
    assert settlement.for_player("alice").majority_share == 60
    assert settlement.for_player("bob").majority_share == 60
    assert settlement.for_player("carol").majority_share == 0
    assert all(settlement.for_player(p).tied_for_majority for p in ("alice", "bob"))
    assert settlement.distributed == 200


def test_indivisible_tie_conserves_the_pot(rules: GameRules):
    """A three-way tie on a 10-card goal splits 100, which is not divisible by three."""
    settlement = settle(
        goal_suit=GOAL, goal_size=10, hands=hands(3, 3, 3, 1), player_ids=PLAYERS, rules=rules
    )
    shares = [settlement.for_player(p).majority_share for p in PLAYERS]
    assert shares == [34, 33, 33, 0]
    assert sum(shares) == 100
    assert settlement.distributed == 200


def test_four_way_tie(rules: GameRules):
    settlement = settle(
        goal_suit=GOAL, goal_size=8, hands=hands(2, 2, 2, 2), player_ids=PLAYERS, rules=rules
    )
    assert [settlement.for_player(p).majority_share for p in PLAYERS] == [30, 30, 30, 30]
    assert settlement.distributed == 200


def test_one_player_holds_the_entire_goal_suit(rules: GameRules):
    settlement = settle(
        goal_suit=GOAL, goal_size=8, hands=hands(8, 0, 0, 0), player_ids=PLAYERS, rules=rules
    )
    alice = settlement.for_player("alice")
    assert (alice.card_payout, alice.majority_share) == (80, 120)
    assert settlement.distributed == 200


def test_a_seat_with_no_goal_cards_can_still_tie_only_if_everyone_has_none(rules: GameRules):
    """All 40 cards are dealt, so someone always holds the goal suit."""
    with pytest.raises(ValueError, match="goal cards in play"):
        settle(
            goal_suit=GOAL, goal_size=8, hands=hands(0, 0, 0, 0), player_ids=PLAYERS, rules=rules
        )


def test_mismatched_goal_card_count_is_a_bug_not_a_game_state(rules: GameRules):
    with pytest.raises(ValueError, match="expected 8 goal cards"):
        settle(
            goal_suit=GOAL, goal_size=8, hands=hands(5, 5, 0, 0), player_ids=PLAYERS, rules=rules
        )


def test_settlement_is_seat_order_stable(rules: GameRules):
    settlement = settle(
        goal_suit=GOAL, goal_size=8, hands=hands(2, 2, 2, 2), player_ids=PLAYERS, rules=rules
    )
    assert [row.player_id for row in settlement.per_player] == list(PLAYERS)
    assert [row.seat for row in settlement.per_player] == [0, 1, 2, 3]
