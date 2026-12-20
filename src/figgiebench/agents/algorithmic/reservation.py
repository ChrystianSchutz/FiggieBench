"""Price passive quotes at the reservation prices rivals have revealed in this deal."""

from __future__ import annotations

from typing import ClassVar, Literal

import numpy as np

from figgiebench.agents.algorithmic.hybrid import HybridTrader
from figgiebench.agents.algorithmic.solver import FloatArray, _holding_tails
from figgiebench.agents.base import Decision
from figgiebench.agents.registry import register_agent
from figgiebench.engine.actions import Bid, Offer, Side
from figgiebench.engine.cards import Suit
from figgiebench.engine.config import GameContext
from figgiebench.engine.events import PublicEvent, QuotePosted, Trade
from figgiebench.engine.state import Observation

# Prior acceptance ladders, matching the adaptive maker's opening willingness curves.
_SUPPLY_LADDER = (1, 2, 4, 7, 12)
_DEMAND_LADDER = (2, 5, 8, 12, 18)
# A rival's revealed buying interest is "standing" for this many public events.
_BUY_MEMORY = 12


@register_agent("reservation_maker")
class ReservationMaker(HybridTrader):
    """Hybrid's choice of what to quote, repriced at rivals' revealed reservation prices.

    Liquidating rivals hit any bid above a low floor, so a bid priced on a generic
    willingness ladder pays them more than they need. Every public sale into a bid
    and every posted ask bounds that rival's selling reservation from above; every
    posted bid and lifted ask bounds its buying reservation from below. When Hybrid
    would rest a quote, this policy keeps the suit and side and picks the price that
    maximises expected surplus summed over the three rivals: a rival accepts surely
    at or beyond its revealed bound and otherwise with the generic ladder probability.
    A bid is never raised and an offer is never lowered relative to Hybrid's price.
    All evidence is public and resets every deal.
    """

    kind: ClassVar[str] = "reservation_maker"

    def __init__(
        self,
        agent_id: str,
        *,
        gate: Literal["fixed", "online"] = "online",
        maker_weight: float = 0.55,
        flow_weight: float = 0.0,
        shade_bids: bool = True,
        shade_offers: bool = True,
    ) -> None:
        super().__init__(agent_id, gate=gate, maker_weight=maker_weight, flow_weight=flow_weight)
        self.shade_bids = shade_bids
        self.shade_offers = shade_offers
        self._sell_floor: dict[tuple[str, Suit], int] = {}
        self._hit_floor: dict[str, int] = {}
        self._buy_interest: dict[tuple[str, Suit], tuple[int, int]] = {}
        self._event_count = 0

    def params(self) -> dict[str, object]:
        """Record Hybrid's switches and which quote sides are repriced."""
        return {
            **super().params(),
            "shade_bids": self.shade_bids,
            "shade_offers": self.shade_offers,
        }

    async def reset(self, context: GameContext) -> None:
        """Forget every revealed reservation from the previous deal."""
        await super().reset(context)
        self._sell_floor = {}
        self._hit_floor = {}
        self._buy_interest = {}
        self._event_count = 0

    def _lower_sell_floor(self, actor: str, suit: Suit, price: int) -> None:
        key = actor, suit
        self._sell_floor[key] = min(price, self._sell_floor.get(key, price))
        self._buy_interest.pop(key, None)

    async def observe(self, event: PublicEvent) -> None:
        """Bound each rival's selling and buying reservations from its public actions."""
        await super().observe(event)
        self._event_count += 1
        if isinstance(event, QuotePosted) and event.actor in self._seat:
            if event.side is Side.ASK:
                self._lower_sell_floor(event.actor, event.suit, event.price)
            else:
                self._buy_interest[event.actor, event.suit] = (event.price, self._event_count)
        elif isinstance(event, Trade):
            if event.aggressor == event.seller and event.seller in self._seat:
                self._lower_sell_floor(event.seller, event.suit, event.price)
                self._hit_floor[event.seller] = min(
                    event.price, self._hit_floor.get(event.seller, event.price)
                )
            if event.aggressor == event.buyer and event.buyer in self._seat:
                self._buy_interest[event.buyer, event.suit] = (event.price, self._event_count)

    def _standing_bid(self, rival: str, suit: Suit) -> int | None:
        interest = self._buy_interest.get((rival, suit))
        if interest is None or self._event_count - interest[1] > _BUY_MEMORY:
            return None
        return interest[0]

    def _delivery(self, observation: Observation) -> FloatArray:
        """Probability that each rival still holds at least one card of each suit."""
        if len(self._seat) == 3 and self.inventory_evidence:
            floors = tuple(tuple(map(int, row)) for row in self._floor)
            tails = _holding_tails(self.context.initial_hand, floors)
            minimum = np.clip(1 - self._delta, 0, tails.shape[-1] - 1)
            current = np.take_along_axis(tails, minimum[None, :, :, None], axis=-1)
            belief = self.prices(observation).belief.as_array()
            delivery: FloatArray = np.einsum("g,gij->ij", belief, current[..., 0])
            return delivery
        present = [float(observation.card_counts[p] > 0) for p in self._seat]
        return np.tile(present, (4, 1))

    def _column(self, rival: str) -> int:
        return self._seat[rival] if len(self._seat) == 3 else -1

    def _bid_price(self, observation: Observation, suit: Suit, price: int) -> int:
        view = observation.quote_view(suit)
        low = (view.bid or 0) + 1
        if self._marks is None or low >= price:
            return price
        delivery = self._delivery(observation)
        best_score, best_price = 0.0, price
        for candidate in range(low, price + 1):
            prior = sum(step <= candidate for step in _SUPPLY_LADDER) / len(_SUPPLY_LADDER)
            score = 0.0
            for rival in self._seat:
                if self._standing_bid(rival, suit) is not None:
                    continue  # A rival currently bidding for this suit is not selling it.
                floor = self._sell_floor.get((rival, suit), self._hit_floor.get(rival))
                accept = 1.0 if floor is not None and candidate >= floor else prior
                mark = float(self._marks.buy[suit.order, self._column(rival)])
                score += delivery[suit.order, self._seat[rival]] * accept * (mark - candidate)
            if score > best_score:
                best_score, best_price = score, candidate
        return best_price

    def _offer_price(self, observation: Observation, suit: Suit, price: int) -> int:
        view = observation.quote_view(suit)
        ceiling = observation.rules.max_quote_price
        high = min(ceiling, view.ask - 1 if view.ask is not None else ceiling)
        if self._marks is None:
            return price
        standing = {rival: self._standing_bid(rival, suit) for rival in self._seat}
        candidates = {price} | {b for b in standing.values() if b is not None and price < b <= high}
        best_score, best_price = 0.0, price
        for candidate in sorted(candidates):
            prior = sum(step >= candidate for step in _DEMAND_LADDER) / len(_DEMAND_LADDER)
            score = 0.0
            for rival, bid in standing.items():
                accept = 1.0 if bid is not None and bid >= candidate else prior
                mark = float(self._marks.sell[suit.order, self._column(rival)])
                score += accept * (candidate - mark)
            if score > best_score:
                best_score, best_price = score, candidate
        return best_price

    async def act(self, observation: Observation) -> Decision:
        """Keep Hybrid's chosen action and reprice a resting quote at revealed reservations."""
        decision = await super().act(observation)
        action = decision.action
        if isinstance(action, Bid) and self.shade_bids:
            price = self._bid_price(observation, action.suit, action.price)
            if price != action.price:
                return Decision(action=Bid(action.suit, price), belief=decision.belief)
        if isinstance(action, Offer) and self.shade_offers and observation.hand[action.suit]:
            price = self._offer_price(observation, action.suit, action.price)
            if price != action.price:
                return Decision(action=Offer(action.suit, price), belief=decision.belief)
        return decision
