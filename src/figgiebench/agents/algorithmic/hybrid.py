"""Counterparty-specific taking and empirical market making with online fill calibration."""

from __future__ import annotations

from collections import deque
from math import sqrt
from typing import ClassVar, Literal

from figgiebench.agents.algorithmic.adaptive import AdaptiveMarketMaker
from figgiebench.agents.algorithmic.solver import InventorySolver, SolverPrices
from figgiebench.agents.base import Decision
from figgiebench.agents.registry import register_agent
from figgiebench.engine.actions import Action, Bid, Buy, Offer, Sell, Side
from figgiebench.engine.cards import Suit
from figgiebench.engine.config import GameContext
from figgiebench.engine.events import PublicEvent, QuoteCancelled, QuotePosted, QuotesCleared, Trade
from figgiebench.engine.state import Observation


@register_agent("hybrid")
class HybridTrader(InventorySolver):
    """Compare the best immediately executable transfer with empirical passive quotes.

    The fixed gate applies a constant maker weight. The online gate discounts
    orders lost to better prices and market clears. A fill is scored against
    the last pre-posting reservation for its actual counterparty. This is a
    causal mark-to-model surrogate for fill quality, not settled profit.
    A separate opportunity-rate estimate raises the hurdle for posting when
    attractive immediate trades are frequent. Both estimates reset every game.
    """

    kind: ClassVar[str] = "hybrid"

    def __init__(
        self,
        agent_id: str,
        *,
        gate: Literal["fixed", "online"] = "online",
        maker_weight: float = 0.55,
        flow_weight: float = 0.65,
    ) -> None:
        super().__init__(agent_id, quote_weight=0.0)
        if gate not in ("fixed", "online") or not 0 <= maker_weight <= 1:
            raise ValueError("Expected gate 'fixed' or 'online' and maker_weight in [0, 1]")
        self.gate = gate
        self.maker_weight = maker_weight
        self._maker = AdaptiveMarketMaker(agent_id, flow_weight=flow_weight, maker_weight=1.0)
        self._live: dict[tuple[Suit, Side], tuple[float, ...]] = {}
        self._fills = {side: deque[float](maxlen=24) for side in Side}
        self._takes: deque[bool] = deque(maxlen=24)
        self._marks: SolverPrices | None = None

    def params(self) -> dict[str, object]:
        """Record policy switches and the empirical price-learning weight."""
        return {
            "gate": self.gate,
            "maker_weight": self.maker_weight,
            "flow_weight": self._maker.flow_weight,
        }

    async def reset(self, context: GameContext) -> None:
        """Clear pending orders, both base policies and every learned statistic."""
        await super().reset(context)
        await self._maker.reset(context)
        self._live.clear()
        self._marks = None
        self._takes.clear()
        for history in self._fills.values():
            history.clear()

    def _expired(self, key: tuple[Suit, Side]) -> None:
        if self._live.pop(key, None) is not None:
            self._fills[key[1]].append(0.0)

    def _record_fill(self, event: Trade) -> None:
        if event.aggressor == self.agent_id or self.agent_id not in (event.buyer, event.seller):
            return
        buying = event.buyer == self.agent_id
        side = Side.BID if buying else Side.ASK
        marks = self._live.pop((event.suit, side), None)
        if marks is None:
            return
        column = self._seat[event.aggressor] if len(self._seat) == 3 else -1
        margin = marks[column] - event.price if buying else event.price - marks[column]
        full_credit = max(1.0, self.context.rules.card_payout / 4)
        self._fills[side].append(max(0.0, min(1.0, margin / full_credit)))

    async def observe(self, event: PublicEvent) -> None:
        """Score each accepted resting order once, including displaced and cleared orders."""
        await super().observe(event)
        await self._maker.observe(event)
        if self.gate == "fixed":
            return
        if isinstance(event, QuotePosted):
            key = event.suit, event.side
            self._expired(key)
            if event.actor == self.agent_id and self._marks is not None:
                values = self._marks.buy if event.side is Side.BID else self._marks.sell
                self._live[key] = tuple(map(float, values[event.suit.order]))
        elif isinstance(event, Trade):
            self._record_fill(event)
        elif isinstance(event, QuotesCleared):
            for key in tuple(self._live):
                self._expired(key)
        elif isinstance(event, QuoteCancelled) and event.actor == self.agent_id:
            self._expired((event.suit, event.side))

    def _weight(self, side: Side) -> float:
        if self.gate == "fixed":
            return self.maker_weight
        fills = self._fills[side]
        # Both rates start at 1/4 with eight effective prior observations.
        quality = (2.0 + sum(fills)) / (8 + len(fills))
        take_rate = (2.0 + sum(self._takes)) / (8 + len(self._takes))
        factor = sqrt(quality / 0.25) * (1.0 - 0.5 * take_rate) / 0.875
        return min(1.0, self.maker_weight * factor)

    def _take_edge(self, action: Action, prices: SolverPrices, observation: Observation) -> float:
        if isinstance(action, Buy):
            view = observation.quote_view(action.suit)
            if view.ask is not None and view.ask_owner in self._seat:
                column = self._seat[view.ask_owner] if len(self._seat) == 3 else -1
                return float(prices.buy[action.suit.order, column]) - view.ask
        if isinstance(action, Sell):
            view = observation.quote_view(action.suit)
            if view.bid is not None and view.bid_owner in self._seat:
                column = self._seat[view.bid_owner] if len(self._seat) == 3 else -1
                return view.bid - float(prices.sell[action.suit.order, column])
        return 0.0

    async def act(self, observation: Observation) -> Decision:
        """Choose the highest-valued available execution using online or fixed calibration."""
        taker = await super().act(observation)
        if not self.maker_weight:
            return taker
        self._marks = self.prices(observation)
        take_edge = self._take_edge(taker.action, self._marks, observation)
        best_score, best_action = take_edge, taker.action
        bid_weight, ask_weight = self._weight(Side.BID), self._weight(Side.ASK)
        continuation = self._maker._continuation(observation)
        fundamentals = self._maker.valuations(observation)
        for suit in Suit:
            for score, action in self._maker._orders(
                observation, suit, fundamentals[suit], continuation
            ):
                if isinstance(action, Bid):
                    adjusted = score * bid_weight
                elif isinstance(action, Offer):
                    adjusted = score * ask_weight
                else:
                    continue
                if adjusted > best_score:
                    best_score, best_action = adjusted, action
        if self.gate == "online":
            self._takes.append(take_edge >= max(1.0, observation.rules.card_payout / 4))
        return Decision(action=best_action, belief=taker.belief)
