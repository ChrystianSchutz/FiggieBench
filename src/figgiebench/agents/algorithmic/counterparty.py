"""Quote prices against the opponents most likely to accept each price."""

from collections import deque
from typing import ClassVar

import numpy as np

from figgiebench.agents.algorithmic.solver import FloatArray, InventorySolver, _holding_tails
from figgiebench.agents.registry import register_agent
from figgiebench.engine.actions import Action, Bid, Offer, Side
from figgiebench.engine.cards import Suit
from figgiebench.engine.config import GameContext
from figgiebench.engine.events import PublicEvent, Trade
from figgiebench.engine.state import Observation


@register_agent("counterparty_maker")
class CounterpartyMaker(InventorySolver):
    """Combine an executable-price sample with the value of a transfer to its taker.

    Buying from a majority rival can be worth more than buying the same card
    from a third player. A quote therefore integrates *joint* price and transfer
    values. Recent aggressive fills update both the price and taker identity.
    """

    kind: ClassVar[str] = "counterparty_maker"

    async def reset(self, context: GameContext) -> None:
        """Give each opponent equal prior weight and forget the previous table."""
        await super().reset(context)
        self._deliveries: FloatArray | None = None
        self._fills: dict[tuple[Suit, Side], deque[tuple[int, int]]] = {
            (suit, side): deque(maxlen=24) for suit in Suit for side in Side
        }

    async def observe(self, event: PublicEvent) -> None:
        """Record the opposing player who actually crossed the spread."""
        await super().observe(event)
        if self._prices is None:
            self._deliveries = None
        if isinstance(event, Trade) and event.aggressor in self._seat:
            side = Side.ASK if event.aggressor_side is Side.BID else Side.BID
            col = self._seat[event.aggressor]
            self._fills[event.suit, side].append((event.price, col))

    def _delivery(self, observation: Observation) -> FloatArray:
        if self._deliveries is None:
            if self.inventory_evidence and len(self._seat) == 3:
                floors = tuple(tuple(map(int, row)) for row in self._floor)
                tails = _holding_tails(self.context.initial_hand, floors)
                minimum = np.clip(1 - self._delta, 0, tails.shape[-1] - 1)
                current = np.take_along_axis(tails, minimum[None, :, :, None], axis=-1)
                belief = self.prices(observation).belief.as_array()
                self._deliveries = np.einsum("g,gij->ij", belief, current[..., 0])
            else:
                # The exchangeable mark already conditions on a deliverable transfer.
                present = [float(observation.card_counts[p] > 0) for p in self._seat]
                self._deliveries = np.tile(present, (4, 1))
        return self._deliveries

    def _quotes(
        self, observation: Observation, suit: Suit, buy: float, sell: float
    ) -> list[tuple[float, Action]]:
        view = observation.quote_view(suit)
        low = (view.bid or 0) + 1
        ceiling = observation.rules.max_quote_price
        high = min(ceiling, view.ask - 1 if view.ask is not None else ceiling)
        prices = self.prices(observation)
        result: list[tuple[float, Action]] = []
        for side in Side:
            bidding = side is Side.BID
            if bidding and view.bid_owner == self.agent_id:
                continue
            if not bidding and (not observation.hand[suit] or view.ask_owner == self.agent_id):
                continue
            upper = min(high, observation.cash) if bidding else high
            if low > upper:
                continue
            marks = (prices.buy if bidding else prices.sell)[suit.order]
            ladder = (1, 2, 4, 7, 12) if bidding else (2, 5, 9, 16, 28)
            # Each sample is a threshold at which this opponent might execute.
            bins: dict[int, tuple[float, float]] = {}
            samples = [
                (max(1, round(p * observation.rules.card_payout / 10)), col)
                for p in ladder
                for col in self._seat.values()
            ]
            samples.extend(self._fills[suit, side])
            for threshold, col in samples:
                if (bidding and threshold > upper) or (not bidding and threshold < low):
                    continue
                price = min(upper, max(low, threshold))
                probability = self._delivery(observation)[suit.order, col] if bidding else 1.0
                if not probability:
                    continue
                mark = marks[col] if len(self._seat) == 3 else marks[-1]
                count, total = bins.get(price, (0.0, 0.0))
                bins[price] = count + probability, total + float(mark)
            count, total = 0.0, 0.0
            for price in sorted(bins, reverse=not bidding):
                n, value = bins[price]
                count += n
                total += value
                surplus = total - price * count if bidding else price * count - total
                if surplus > 0:
                    score = self.quote_weight * 0.55 * surplus / len(samples)
                    result.append((score, Bid(suit, price) if bidding else Offer(suit, price)))
        return result
