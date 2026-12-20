"""Finite-horizon per-suit planning against public quote arrivals."""

from __future__ import annotations

from collections import Counter, deque
from functools import cache, lru_cache
from math import comb
from typing import ClassVar

from figgiebench.agents.algorithmic.solver import InventorySolver, SolverPrices
from figgiebench.agents.registry import register_agent
from figgiebench.engine.actions import Side
from figgiebench.engine.cards import ALL_DECK_CONFIGURATIONS, DECK_SIZE, Suit
from figgiebench.engine.config import GameContext, Scheduler
from figgiebench.engine.events import PublicEvent, QuotePosted
from figgiebench.engine.state import Observation
from figgiebench.inference.posterior import posterior_from_hand

type Ladder = tuple[tuple[int, int], ...]


@lru_cache(maxsize=128)
def _bonus_curve(size: int, players: int, pot: int) -> tuple[float, ...]:
    """Exchangeable expected tie-split bonus for hypothetical inventories 0..12.

    Count uniformly distributed goal cards in balanced opposing hands. The
    polynomial state tracks cards allocated so far and the number tied with us.
    Configurations beating our holding have zero reward and can be omitted.
    """
    curve = []
    for own in range(13):
        remaining = size - own
        if remaining < own:
            curve.append(float(pot))
            continue
        if own * (players - 1) < remaining:
            curve.append(0.0)
            continue
        slots, extra = divmod(DECK_SIZE - own, players - 1)
        ways = {(0, 0): 1}
        for seat in range(players - 1):
            capacity = slots + int(seat < extra)
            next_ways: Counter[tuple[int, int]] = Counter()
            for (allocated, ties), weight in ways.items():
                for cards in range(min(own, remaining - allocated, capacity) + 1):
                    key = allocated + cards, ties + int(cards == own)
                    next_ways[key] += weight * comb(capacity, cards)
            ways = next_ways
        payout = sum(
            weight * pot / (1 + ties)
            for (total, ties), weight in ways.items()
            if total == remaining
        )
        curve.append(payout / comb(DECK_SIZE - own, remaining))
    return tuple(curve)


def _future_options(
    terminal: tuple[float, ...],
    held: int,
    cash: int,
    *,
    buy_cost: int,
    sell_proceeds: int,
    asks: Ladder,
    bids: Ladder,
    denominator: int,
    depth: int,
) -> tuple[float, float]:
    """Difference in future trading gains after buying or selling one card now.

    Each epoch samples one public quote from the empirical tape, with remaining
    probability assigned to no opportunity. A decision may accept or pass.
    Cash deltas are explicit, and terminal values exclude cash. Cash above the
    cost of buying on every remaining epoch is equivalent for all actions.
    """
    top = len(terminal) - 1
    largest_ask = max((price for price, _ in asks), default=0)

    @cache
    def value(steps: int, inventory: int, balance: int) -> float:
        if not steps:
            return terminal[inventory]
        next_cap = (steps - 1) * largest_ask
        wait = value(steps - 1, inventory, min(balance, next_cap))
        upside = 0.0
        if inventory < top:
            for price, count in asks:
                if price <= balance:
                    take = value(steps - 1, inventory + 1, min(balance - price, next_cap)) - price
                    upside += count * max(0, take - wait)
        if inventory:
            for price, count in bids:
                take = value(steps - 1, inventory - 1, min(balance + price, next_cap)) + price
                upside += count * max(0, take - wait)
        return wait + upside / denominator

    def option(inventory: int, balance: int) -> float:
        return value(depth, inventory, min(balance, depth * largest_ask)) - terminal[inventory]

    now = option(held, cash)
    buy = option(held + 1, max(0, cash - buy_cost)) - now if held < top else 0.0
    sell = now - option(held - 1, cash + sell_proceeds) if held else 0.0
    value.cache_clear()
    return buy, sell


@register_agent("planner")
class InventoryPlanner(InventorySolver):
    """Add a public-price continuation premium to each immediate transfer valuation.

    Planning freezes the current posterior and treats suits independently. The
    terminal curve uses hand-conditional goal sizes and an exchangeable model
    for distant inventories, anchored at both adjacent holdings to the solver's
    current generic transfer values. Immediate prices retain counterparty effects.
    """

    kind: ClassVar[str] = "planner"

    def __init__(
        self,
        agent_id: str,
        *,
        depth: int = 2,
        inventory_evidence: bool = True,
        majority_weight: float = 1.0,
        quote_weight: float = 1.0,
        market_weight: float = 0.0,
    ) -> None:
        super().__init__(
            agent_id,
            inventory_evidence=inventory_evidence,
            majority_weight=majority_weight,
            quote_weight=quote_weight,
            market_weight=market_weight,
        )
        if type(depth) is not int or not 0 <= depth <= 8:
            raise ValueError("depth must be an integer in [0, 8]")
        self.depth = depth
        self._quotes_seen: deque[tuple[Suit, Side, int]] = deque(maxlen=24)
        self._terminal: dict[Suit, tuple[float, ...]] = {}

    def params(self) -> dict[str, object]:
        """Record the planning horizon alongside the underlying valuation settings."""
        return {**super().params(), "depth": self.depth}

    async def reset(self, context: GameContext) -> None:
        """Reset observations and precompute the initial hand's conditional goal-size mixture."""
        await super().reset(context)
        self._quotes_seen.clear()
        self._terminal.clear()
        if not self.depth:
            return
        sizes: dict[Suit, dict[int, float]] = {suit: {} for suit in Suit}
        prior = posterior_from_hand(context.initial_hand)
        for deck, probability in zip(ALL_DECK_CONFIGURATIONS, prior.probabilities, strict=True):
            mass = sizes[deck.goal_suit]
            mass[deck.goal_size] = mass.get(deck.goal_size, 0.0) + probability
        rules = context.rules
        for suit, mass in sizes.items():
            total = sum(mass.values())
            curve = [0.0] * 13
            for size, weight in mass.items():
                if weight <= 0:
                    continue
                bonus = _bonus_curve(size, rules.num_players, rules.majority_bonus(size))
                for n in range(13):
                    payoff = min(n, size) * rules.card_payout + self.majority_weight * bonus[n]
                    curve[n] += weight * payoff / total
            self._terminal[suit] = tuple(curve)

    async def observe(self, event: PublicEvent) -> None:
        """Learn arrival prices from displayed opposing commitments only."""
        await super().observe(event)
        if self.depth and isinstance(event, QuotePosted) and event.actor != self.agent_id:
            self._quotes_seen.append((event.suit, event.side, event.price))

    def _horizon(self, observation: Observation) -> int:
        market = self.context.market
        players = observation.rules.num_players
        horizon = self.depth
        if observation.decisions_remaining is not None:
            horizon = min(horizon, observation.decisions_remaining - 1)
        if market.max_decisions is not None:
            horizon = min(
                horizon, (market.max_decisions - observation.decision_index - 1) // players
            )
        if market.scheduler is Scheduler.ROUND_ROBIN:
            horizon = min(
                horizon, observation.time_remaining_ms // (players * market.round_robin_interval_ms)
            )
        else:
            horizon = min(
                horizon, int(observation.time_remaining_ms * market.consideration_rate_hz / 1000)
            )
        return max(0, horizon)

    def prices(self, observation: Observation) -> SolverPrices:
        """Add inventory- and cash-dependent continuation value to immediate transfer EV."""
        base = super().prices(observation)
        depth = self._horizon(observation)
        if not depth or not self._quotes_seen:
            return base
        buy, sell = base.buy.copy(), base.sell.copy()
        counts = Counter(self._quotes_seen)
        denominator = len(self._quotes_seen) + 2  # two quiet pseudo-observations
        for suit in Suit:
            i, held = suit.order, observation.hand[suit]
            asks = tuple(
                (p, n) for (s, side, p), n in counts.items() if s is suit and side is Side.ASK
            )
            bids = tuple(
                (p, n) for (s, side, p), n in counts.items() if s is suit and side is Side.BID
            )
            if not asks and not bids:
                continue
            terminal = [base.belief[suit] * value for value in self._terminal[suit]]
            # Match the two observed local marginal values without changing the
            # slope of the distant inventory curve on either side.
            if held < len(terminal) - 1:
                shift = base.buy[i, -1] - (terminal[held + 1] - terminal[held])
                for n in range(held + 1, len(terminal)):
                    terminal[n] += shift
            if held:
                shift = (terminal[held] - terminal[held - 1]) - base.sell[i, -1]
                for n in range(held):
                    terminal[n] += shift
            view = observation.quote_view(suit)
            # Use the displayed price when executing now and the generic
            # reservation value as a cash approximation for a resting order.
            cost = view.ask if view.ask_owner != self.agent_id else None
            proceeds = view.bid if view.bid_owner != self.agent_id else None
            more, less = _future_options(
                tuple(terminal),
                held,
                observation.cash,
                buy_cost=cost if cost is not None else max(0, round(base.buy[i, -1])),
                sell_proceeds=proceeds if proceeds is not None else max(0, round(base.sell[i, -1])),
                asks=asks,
                bids=bids,
                denominator=denominator,
                depth=depth,
            )
            buy[i] += more
            sell[i] += less
        return SolverPrices(base.belief, buy, sell)
