"""Bottom-feeder: infer value from what other people are willing to pay.

From DiSilvio et al. (2021), where it is the strategy that limits the fundamentalist's
edge. It holds no view of its own. For each suit it takes the ``k`` most recent bids
and the ``k`` most recent offers from each of its designated *prey*, averages them, and
treats the result as the asset's value::

    p*_j = (1 / |A|) * sum_{i in A} 0.5 * (mean of last k bids + mean of last k offers)

An agent that has not yet posted ``k`` quotes on both sides is excluded, so a table of
nothing but bottom-feeders never trades -- a degenerate equilibrium the paper reports
and the benchmark reproduces.

This is the order-flow baseline. It is what an LLM is implicitly attempting whenever it
reasons "someone keeps bidding hearts up, hearts must be the goal suit", so it makes
that heuristic's standalone value measurable.
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import ClassVar

from figgiebench.agents.algorithmic.ev_trader import ExpectedValues, ExpectedValueTrader
from figgiebench.agents.registry import register_agent
from figgiebench.engine.actions import Side
from figgiebench.engine.cards import Suit
from figgiebench.engine.config import GameContext
from figgiebench.engine.events import PublicEvent, QuotePosted, Trade
from figgiebench.engine.state import Observation

__all__ = ["BottomFeeder"]

PlayerId = str


@register_agent("bottom_feeder")
class BottomFeeder(ExpectedValueTrader):
    """Estimate a suit's value from the recent order prices of chosen prey.

    Attributes:
        window: The ``k`` of the paper; how many recent orders per side are averaged.
        prey: Player ids to imitate. ``None`` means every opponent.
        include_trades: Also treat an aggressive trade as an order at its print price.
            The paper only observes orders; Figgie's take actions carry the same
            information, so this is on by default and can be disabled for fidelity.
    """

    kind: ClassVar[str] = "bottom_feeder"

    def __init__(
        self,
        agent_id: str,
        *,
        window: int = 4,
        prey: list[str] | None = None,
        include_trades: bool = True,
        aggression: float = 1.0,
    ) -> None:
        super().__init__(agent_id, aggression=aggression)
        if window < 1:
            msg = f"window must be at least 1, got {window}"
            raise ValueError(msg)
        self.window = window
        self.prey = list(prey) if prey else None
        self.include_trades = include_trades
        self._orders: dict[tuple[PlayerId, Suit, Side], deque[int]] = defaultdict(
            lambda: deque(maxlen=self.window)
        )
        self._prey_ids: tuple[PlayerId, ...] = ()

    async def reset(self, context: GameContext) -> None:
        """Resolve the prey list and clear observed order history."""
        await super().reset(context)
        self._orders = defaultdict(lambda: deque(maxlen=self.window))
        if self.prey is None:
            self._prey_ids = context.opponents
        else:
            self._prey_ids = tuple(p for p in self.prey if p in context.player_ids)

    async def observe(self, event: PublicEvent) -> None:
        """Record prey order prices."""
        if isinstance(event, QuotePosted) and event.actor in self._prey_ids:
            self._orders[event.actor, event.suit, event.side].append(event.price)
        elif self.include_trades and isinstance(event, Trade) and event.aggressor in self._prey_ids:
            self._orders[event.aggressor, event.suit, event.aggressor_side].append(event.price)

    def estimate(self, suit: Suit) -> float | None:
        """Averaged prey valuation for ``suit``, or ``None`` if no prey qualifies."""
        estimates: list[float] = []
        for prey_id in self._prey_ids:
            bids = self._orders.get((prey_id, suit, Side.BID))
            asks = self._orders.get((prey_id, suit, Side.ASK))
            if not bids or not asks or len(bids) < self.window or len(asks) < self.window:
                continue
            estimates.append(0.5 * (sum(bids) / len(bids) + sum(asks) / len(asks)))
        if not estimates:
            return None
        return sum(estimates) / len(estimates)

    def expected_values(self, observation: Observation, suit: Suit) -> ExpectedValues:
        """Value the suit at the prey's average, or zero to stay out of the market."""
        del observation
        estimate = self.estimate(suit)
        return ExpectedValues.symmetric(estimate if estimate is not None else 0.0)

    def params(self) -> dict[str, object]:
        """Configuration recorded in the run manifest."""
        return {
            "window": self.window,
            "prey": self.prey,
            "include_trades": self.include_trades,
            "aggression": self.aggression,
        }
