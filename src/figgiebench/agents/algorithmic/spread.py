"""Spread market maker: profit without ever identifying the goal suit.

This baseline separates two skills the leaderboard would otherwise conflate. A model
can make money in Figgie purely by quoting a spread around whatever the market is
doing and capturing the difference -- no Bayesian inference required. If a language
model cannot beat this agent, its profits are not evidence of latent-state inference.

Quotes are skewed against inventory: the more cards of a suit the agent holds, the
lower both of its quotes go, which pushes it back towards flat.
"""

from __future__ import annotations

from typing import ClassVar

from figgiebench.agents.algorithmic.reference import DEFAULT_FALLBACK_PRICE, reference_price
from figgiebench.agents.base import BaseAgent, Decision
from figgiebench.agents.registry import register_agent
from figgiebench.engine.actions import Action, Bid, NoOp, Offer
from figgiebench.engine.cards import Suit
from figgiebench.engine.state import Observation

__all__ = ["SpreadMarketMaker"]


@register_agent("spread")
class SpreadMarketMaker(BaseAgent):
    """Two-sided quoting with inventory skew.

    One action is allowed per decision, so the agent cycles suit-by-suit and
    side-by-side, refreshing whichever quote is furthest from where it wants it.

    Attributes:
        half_spread: Chips quoted either side of the reference price.
        inventory_skew: Chips the quote moves down per card held.
        max_inventory: Stop bidding in a suit once holding this many cards.
        fallback_price: Reference price when the market is silent.
    """

    kind: ClassVar[str] = "spread"

    def __init__(
        self,
        agent_id: str,
        *,
        half_spread: float = 2.0,
        inventory_skew: float = 0.8,
        max_inventory: int = 6,
        fallback_price: float = DEFAULT_FALLBACK_PRICE,
    ) -> None:
        super().__init__(agent_id)
        if half_spread <= 0:
            msg = f"half_spread must be positive, got {half_spread}"
            raise ValueError(msg)
        self.half_spread = half_spread
        self.inventory_skew = inventory_skew
        self.max_inventory = max_inventory
        self.fallback_price = fallback_price

    def _targets(self, observation: Observation, suit: Suit) -> tuple[int, int]:
        """Desired ``(bid, ask)`` for one suit."""
        anchor = reference_price(observation, suit, fallback=self.fallback_price)
        skew = self.inventory_skew * observation.hand[suit]
        bid = round(anchor - self.half_spread - skew)
        ask = round(anchor + self.half_spread - skew)
        return max(1, bid), max(bid + 1, ask, 1)

    async def act(self, observation: Observation) -> Decision:
        """Refresh the quote that is furthest from target."""
        return Decision(action=self._choose(observation))

    def _choose(self, observation: Observation) -> Action:
        best_action: Action = NoOp()
        best_gain = 0.0
        for suit in Suit:
            view = observation.quote_view(suit)
            target_bid, target_ask = self._targets(observation, suit)

            if (
                observation.hand[suit] < self.max_inventory
                and target_bid <= observation.cash
                and (view.ask is None or target_bid < view.ask)
            ):
                gain = float(target_bid - (view.bid or 0))
                if gain > best_gain:
                    best_action, best_gain = Bid(suit, target_bid), gain

            if observation.hand[suit] >= 1 and (view.bid is None or target_ask > view.bid):
                gain = float(view.ask - target_ask) if view.ask is not None else self.half_spread
                if gain > best_gain:
                    best_action, best_gain = Offer(suit, target_ask), gain
        return best_action

    def params(self) -> dict[str, object]:
        """Configuration recorded in the run manifest."""
        return {
            "half_spread": self.half_spread,
            "inventory_skew": self.inventory_skew,
            "max_inventory": self.max_inventory,
            "fallback_price": self.fallback_price,
        }
