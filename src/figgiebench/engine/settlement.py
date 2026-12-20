"""End-of-round settlement.

Each goal-suit card pays :attr:`GameRules.card_payout` from the pot; whatever remains
goes to the holder of the most goal-suit cards, split evenly on a tie.

Indivisible ties: the official rules say ties "split the remainder of the pot evenly",
which is not always an integer number of chips (a three-way tie on a 10-card goal suit
splits 100). FiggieBench keeps chips integral and conserves the pot exactly by giving
the ``remainder`` leftover chips to the tied players in seat order. This is a
documented deviation; see ``docs/game-rules.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

from figgiebench.engine.cards import Suit, SuitCounts
from figgiebench.engine.state import GameRules

__all__ = ["PlayerSettlement", "Settlement", "settle"]

type PlayerId = str


@dataclass(frozen=True, slots=True)
class PlayerSettlement:
    """Settlement outcome for one seat."""

    player_id: PlayerId
    seat: int
    goal_cards: int
    card_payout: int
    majority_share: int
    is_majority_winner: bool
    tied_for_majority: bool

    @property
    def pot_total(self) -> int:
        """Total chips this seat drew from the pot."""
        return self.card_payout + self.majority_share


@dataclass(frozen=True, slots=True)
class Settlement:
    """Full settlement of a round."""

    goal_suit: Suit
    goal_size: int
    pot: int
    majority_bonus: int
    per_player: tuple[PlayerSettlement, ...]

    def for_player(self, player_id: PlayerId) -> PlayerSettlement:
        """Settlement row for one seat."""
        return next(row for row in self.per_player if row.player_id == player_id)

    @property
    def distributed(self) -> int:
        """Chips paid out; must equal :attr:`pot`."""
        return sum(row.pot_total for row in self.per_player)


def settle(
    *,
    goal_suit: Suit,
    goal_size: int,
    hands: dict[PlayerId, SuitCounts],
    player_ids: tuple[PlayerId, ...],
    rules: GameRules,
) -> Settlement:
    """Distribute the pot for a finished round.

    Args:
        goal_suit: The paying suit revealed at settlement.
        goal_size: Number of goal-suit cards in the deck (8 or 10).
        hands: Final holdings per seat.
        player_ids: Seats in table order; also the tie-break order for indivisible
            majority splits.
        rules: Economic parameters of the round.

    Returns:
        The settlement, which always distributes exactly ``rules.pot`` chips.

    Raises:
        ValueError: If the pot cannot be distributed, which indicates a bug in the
            engine rather than a legal game state.
    """
    goal_cards = {player_id: hands[player_id][goal_suit] for player_id in player_ids}
    dealt_goal_cards = sum(goal_cards.values())
    if dealt_goal_cards != goal_size:
        msg = f"expected {goal_size} goal cards in play, found {dealt_goal_cards}"
        raise ValueError(msg)

    majority_bonus = rules.majority_bonus(goal_size)
    best = max(goal_cards.values())
    winners = [player_id for player_id in player_ids if goal_cards[player_id] == best]

    base, leftover = divmod(majority_bonus, len(winners))
    shares = dict.fromkeys(player_ids, 0)
    for rank, player_id in enumerate(winners):
        shares[player_id] = base + (1 if rank < leftover else 0)

    rows = tuple(
        PlayerSettlement(
            player_id=player_id,
            seat=seat,
            goal_cards=goal_cards[player_id],
            card_payout=rules.card_payout * goal_cards[player_id],
            majority_share=shares[player_id],
            is_majority_winner=player_id in winners,
            tied_for_majority=player_id in winners and len(winners) > 1,
        )
        for seat, player_id in enumerate(player_ids)
    )

    settlement = Settlement(
        goal_suit=goal_suit,
        goal_size=goal_size,
        pot=rules.pot,
        majority_bonus=majority_bonus,
        per_player=rows,
    )
    if settlement.distributed != rules.pot:
        msg = f"settlement distributed {settlement.distributed} of a {rules.pot} pot"
        raise ValueError(msg)
    return settlement
