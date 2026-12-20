"""Passive seller: monetise the dealt hand and let someone else carry the risk.

The ante is a sunk 50 chips, and a player who never trades recovers it only by luck.
The passive seller instead treats its ten cards as inventory to be liquidated, walking
its offer down over the round and accepting any bid above a floor.

It exists to answer one question about every other agent: *do you overpay?* A table
that keeps lifting this agent's declining offers is a table full of agents that price
cards above their marginal value.
"""

from __future__ import annotations

from typing import ClassVar

from figgiebench.agents.base import BaseAgent, Decision
from figgiebench.agents.registry import register_agent
from figgiebench.engine.actions import Action, NoOp, Offer, Sell
from figgiebench.engine.cards import Suit
from figgiebench.engine.state import Observation

__all__ = ["PassiveSeller"]


@register_agent("seller")
class PassiveSeller(BaseAgent):
    """Liquidate inventory on a time-decaying offer schedule.

    Attributes:
        opening_ask: Offer price at the start of the round.
        closing_ask: Offer price as the round expires.
        min_accept: Lowest bid the agent will hit.
    """

    kind: ClassVar[str] = "seller"

    def __init__(
        self,
        agent_id: str,
        *,
        opening_ask: int = 12,
        closing_ask: int = 3,
        min_accept: int = 2,
    ) -> None:
        super().__init__(agent_id)
        if opening_ask < closing_ask:
            msg = f"opening_ask {opening_ask} must not be below closing_ask {closing_ask}"
            raise ValueError(msg)
        if closing_ask < 1 or min_accept < 1:
            msg = "prices must be positive"
            raise ValueError(msg)
        self.opening_ask = opening_ask
        self.closing_ask = closing_ask
        self.min_accept = min_accept

    def target_ask(self, observation: Observation) -> int:
        """Offer price for the current point in the round."""
        span = self.opening_ask - self.closing_ask
        return max(1, round(self.opening_ask - span * observation.elapsed_fraction))

    async def act(self, observation: Observation) -> Decision:
        """Hit a good bid if there is one, otherwise post the scheduled offer."""
        return Decision(action=self._choose(observation))

    def _choose(self, observation: Observation) -> Action:
        holdings = [suit for suit in Suit if observation.hand[suit] > 0]
        if not holdings:
            return NoOp()

        best_bid_suit: Suit | None = None
        best_bid_price = self.min_accept - 1
        for suit in holdings:
            view = observation.quote_view(suit)
            if (
                view.bid is not None
                and view.bid_owner != observation.player_id
                and view.bid > best_bid_price
            ):
                best_bid_suit, best_bid_price = suit, view.bid
        if best_bid_suit is not None:
            return Sell(best_bid_suit)

        ask = self.target_ask(observation)
        # Offer the suit the agent is longest in: it carries the most dead weight.
        suit = max(holdings, key=lambda s: (observation.hand[s], -s.order))
        view = observation.quote_view(suit)
        if view.ask is not None and ask >= view.ask:
            return NoOp()
        if view.bid is not None and ask <= view.bid:
            return Sell(suit)
        return Offer(suit, ask)

    def params(self) -> dict[str, object]:
        """Configuration recorded in the run manifest."""
        return {
            "opening_ask": self.opening_ask,
            "closing_ask": self.closing_ask,
            "min_accept": self.min_accept,
        }
