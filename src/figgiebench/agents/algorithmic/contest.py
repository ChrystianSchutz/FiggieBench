"""Trade for the majority while accounting for the buyer's public accumulation."""

from typing import ClassVar

from figgiebench.agents.algorithmic.solver import InventorySolver, SolverPrices
from figgiebench.agents.base import Decision
from figgiebench.agents.registry import register_agent
from figgiebench.engine.actions import Action, Bid, Buy, NoOp, Offer, Sell
from figgiebench.engine.cards import Suit
from figgiebench.engine.state import Observation


@register_agent("contest")
class ContestTrader(InventorySolver):
    """Bid for pivotal cards and charge a premium for helping a rival concentrate.

    The solver prices the immediate change in our own settlement. An additional
    hurdle for sales accounts for the buyer potentially gaining the majority
    even when we had no chance to win it ourselves. Only public net purchases
    count toward that hurdle. Quotes never cross a resting offer.
    """

    kind: ClassVar[str] = "contest"
    bid_scale: float = 1.0
    sale_pressure: float = 1.0
    offer_weight: float = 0.0

    def __init__(self, agent_id: str) -> None:
        super().__init__(agent_id, quote_weight=0, market_weight=0.35)

    def params(self) -> dict[str, object]:
        """This policy has no configurable switches."""
        return {}

    async def act(self, observation: Observation) -> Decision:
        """Compare taking a visible price with competing for the next fill."""
        marks = self.prices(observation)
        unit = observation.rules.card_payout / 10
        candidates: list[tuple[float, Action]] = [(0.0, NoOp())]
        for suit in Suit:
            i = suit.order
            book = observation.quote_view(suit)
            held = observation.hand[suit]
            value = float(marks.buy[i, -1])
            if book.ask is not None and book.ask_owner in self._seat:
                seller = self._seat[book.ask_owner]
                column = seller if len(self._seat) == 3 else -1
                if book.ask <= observation.cash:
                    candidates.append((float(marks.buy[i, column]) - book.ask, Buy(suit)))
            if held:
                candidates.extend(self._sales(observation, suit, marks))
            if book.bid_owner == self.agent_id or observation.decisions_remaining == 1:
                continue
            low = (book.bid or 0) + 1
            high = min(observation.cash, observation.rules.max_quote_price)
            if book.ask is not None:
                high = min(high, book.ask - 1)
            # A second card has continuation value on the way to a majority.
            if held == 1 and (observation.decisions_remaining or 0) >= 8:
                value += 6 * unit * marks.belief[suit]
            # Higher bids get more fills. Saturate at nine to avoid paying the
            # full value of the bonus before the goal suit is known.
            for target, fill in ((5, 0.30), (7, 0.60), (9, 0.78)):
                price = max(low, round(target * unit * self.bid_scale))
                if price <= high:
                    candidates.append((fill * (value - price), Bid(suit, price)))
        return Decision(action=max(candidates, key=lambda pair: pair[0])[1], belief=marks.belief)

    def _sales(
        self, observation: Observation, suit: Suit, marks: SolverPrices
    ) -> list[tuple[float, Action]]:
        book = observation.quote_view(suit)
        i = suit.order
        payout = observation.rules.card_payout
        # A buyer can already be close to a tie. Protect the fourth or
        # fifth card against a half-bonus swing.
        floor = 0.0
        if observation.hand[suit] in (4, 5):
            floor = marks.belief[suit] * (payout + observation.rules.majority_bonus(10) / 2)
        candidates: list[tuple[float, Action]] = []
        if book.bid is not None and book.bid_owner in self._seat:
            buyer = self._seat[book.bid_owner]
            column = buyer if len(self._seat) == 3 else -1
            acquired = max(0, int(self._delta[i, buyer]))
            premium = payout / 10 * marks.belief[suit] * (7 + 7 * min(2, acquired))
            cost = max(floor, float(marks.sell[i, column]) + self.sale_pressure * premium)
            candidates.append((book.bid - cost, Sell(suit)))
        if (
            self.offer_weight
            and book.ask_owner != self.agent_id
            and observation.decisions_remaining != 1
        ):
            cost = max(
                floor, float(marks.sell[i, -1]) + self.sale_pressure * payout * marks.belief[suit]
            )
            limit = observation.rules.max_quote_price
            if book.ask is not None:
                limit = min(limit, book.ask - 1)
            for target, fill in ((6, 0.45), (8, 0.32), (11, 0.18), (14, 0.08)):
                price = min(limit, round(target * payout / 10))
                if price > (book.bid or 0):
                    candidates.append(
                        (self.offer_weight * fill * (price - cost), Offer(suit, price))
                    )
        return candidates
