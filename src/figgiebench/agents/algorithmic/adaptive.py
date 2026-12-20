"""A market maker that estimates executable spreads from revealed willingness to trade."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from math import ceil, floor
from typing import ClassVar

from figgiebench.agents.algorithmic.fundamentalist import FundamentalistAgent
from figgiebench.agents.base import Decision
from figgiebench.agents.registry import register_agent
from figgiebench.engine.actions import Action, Bid, Buy, NoOp, Offer, Sell, Side
from figgiebench.engine.cards import Suit
from figgiebench.engine.config import GameContext, Scheduler
from figgiebench.engine.events import PublicEvent, QuotePosted, Trade
from figgiebench.engine.state import Observation
from figgiebench.inference.valuation import SuitValuation


class _Willingness:
    """Recent opposing prices on one side, shrunk towards a broad starting ladder."""

    def __init__(self, opening_prices: tuple[int, ...]) -> None:
        self.opening_prices = opening_prices
        self.samples: deque[tuple[int, float]] = deque(maxlen=16)

    def distribution(self, flow_weight: float) -> dict[int, float]:
        """Return a discrete willingness curve, treating each print as a censored bound.

        A buyer revealed willingness to pay *at least* the observed price. Using
        that price as its maximum gives a conservative proxy for repeat fills.
        A seller provides the opposite bound.
        """
        mass = dict.fromkeys(self.opening_prices, 1.0)
        if flow_weight:
            for price, weight in self.samples:
                mass[price] = mass.get(price, 0.0) + flow_weight * weight
        total = sum(mass.values())
        return {price: weight / total for price, weight in mass.items()}


def _passive_orders(
    suit: Suit,
    side: Side,
    fair: float,
    distribution: dict[int, float],
    *,
    low: int,
    high: int,
) -> Iterator[tuple[float, Action]]:
    """Score every distinct feasible step on the opposite side's willingness curve."""
    if low > high:
        return
    buying = side is Side.BID
    # Integrate the empirical CDF (bid) or survival function (offer). On each
    # plateau only its most profitable endpoint can maximise expected surplus.
    probability = 0.0
    adverse_margin = 0.5 + 0.12 * abs(fair)
    for price in sorted(distribution, reverse=not buying):
        probability += distribution[price]
        if (buying and price > high) or (not buying and price < low):
            break
        feasible = min(high, max(low, price))
        edge = (fair - feasible if buying else feasible - fair) - adverse_margin
        if edge > 0:
            yield edge * probability, Bid(suit, feasible) if buying else Offer(suit, feasible)


@register_agent("adaptive")
class AdaptiveMarketMaker(FundamentalistAgent):
    """Price terminal inventory and the option of trading it again before close.

    Settlement values come from the reference fundamentalist. Public bids, asks,
    and executed trades separately estimate which resale and replacement prices
    are feasible. Passive quotes compete with immediate trades on estimated
    expected surplus, with a haircut for adverse selection and execution risk.
    """

    kind: ClassVar[str] = "adaptive"

    def __init__(
        self, agent_id: str, *, flow_weight: float = 0.65, maker_weight: float = 0.55
    ) -> None:
        super().__init__(agent_id)
        if not (0.0 <= flow_weight <= 1.0 and 0.0 <= maker_weight <= 1.0):
            msg = "flow_weight and maker_weight must both be in [0, 1]"
            raise ValueError(msg)
        self.flow_weight = flow_weight
        self.maker_weight = maker_weight
        self._demand: dict[Suit, _Willingness] = {}
        self._supply: dict[Suit, _Willingness] = {}

    async def reset(self, context: GameContext) -> None:
        """Start each table with the same willingness prior and its private dealt hand."""
        await super().reset(context)
        self._demand = {suit: _Willingness((2, 5, 8, 12, 18)) for suit in Suit}
        self._supply = {suit: _Willingness((1, 2, 4, 7, 12)) for suit in Suit}

    async def observe(self, event: PublicEvent) -> None:
        """Record public commitments and weight executed prices more heavily."""
        await super().observe(event)
        if isinstance(event, QuotePosted) and event.actor != self.agent_id:
            curve = self._demand if event.side is Side.BID else self._supply
            curve[event.suit].samples.append((event.price, 0.5))
        elif isinstance(event, Trade):
            if event.buyer != self.agent_id:
                self._demand[event.suit].samples.append((event.price, 2.0))
            if event.seller != self.agent_id:
                self._supply[event.suit].samples.append((event.price, 2.0))

    def _continuation(self, observation: Observation) -> float:
        """Discount next-trade optionality as the clock and decision budgets expire."""
        market = self.context.market
        decisions = (1.0 - observation.elapsed_fraction) * (
            observation.duration_ms * market.consideration_rate_hz / 1000
        )
        if market.scheduler is Scheduler.ROUND_ROBIN:
            decisions = observation.time_remaining_ms / (
                market.round_robin_interval_ms * observation.rules.num_players
            )
        if market.max_decisions is not None:
            decisions = min(
                decisions,
                max(0, market.max_decisions - observation.decision_index - 1)
                / observation.rules.num_players,
            )
        if observation.decisions_remaining is not None:
            decisions = min(decisions, max(0, observation.decisions_remaining - 1))
        return 0.65 * min(1.0, decisions / 8.0)

    def _orders(
        self, observation: Observation, suit: Suit, value: SuitValuation, continuation: float
    ) -> Iterator[tuple[float, Action]]:
        view = observation.quote_view(suit)
        demand = self._demand[suit].distribution(self.flow_weight)
        supply = self._supply[suit].distribution(self.flow_weight)
        # A card can be sold or replaced only with some probability. Bound the
        # option by the table's pot to prevent a single extravagant noise quote
        # from becoming an unbounded inventory valuation.
        cap = observation.rules.pot
        resale = sum(p * max(0.0, min(price, cap) - value.ev_buy) for price, p in demand.items())
        replace = sum(p * max(0.0, value.ev_sell - price) for price, p in supply.items())
        buy_value = value.ev_buy + continuation * resale
        sell_value = value.ev_sell - continuation * replace
        if (
            view.ask is not None
            and view.ask_owner != self.agent_id
            and view.ask <= observation.cash
        ):
            yield buy_value - view.ask, Buy(suit)
        if value.holding and view.bid is not None and view.bid_owner != self.agent_id:
            yield view.bid - sell_value, Sell(suit)
        if self.maker_weight == 0.0:
            return
        low = (view.bid or 0) + 1
        high = min(
            observation.rules.max_quote_price,
            view.ask - 1 if view.ask is not None else observation.rules.max_quote_price,
        )
        if view.bid_owner != self.agent_id:
            for score, action in _passive_orders(
                suit,
                Side.BID,
                buy_value,
                supply,
                low=low,
                high=min(observation.cash, high, floor(buy_value)),
            ):
                yield self.maker_weight * score, action
        if value.holding and view.ask_owner != self.agent_id:
            for score, action in _passive_orders(
                suit, Side.ASK, sell_value, demand, low=max(low, ceil(sell_value)), high=high
            ):
                yield self.maker_weight * score, action

    async def act(self, observation: Observation) -> Decision:
        """Choose the highest-scoring executable trade or resting order across all suits."""
        best_score = 0.0
        best_action: Action = NoOp()
        values = self.valuations(observation)
        continuation = self._continuation(observation)
        for suit in Suit:
            for score, action in self._orders(observation, suit, values[suit], continuation):
                if score > best_score:
                    best_score, best_action = score, action
        return Decision(action=best_action, belief=self.current_belief())

    def params(self) -> dict[str, object]:
        """Describe both learning and passive execution treatments."""
        return {"flow_weight": self.flow_weight, "maker_weight": self.maker_weight}
