"""Hoarder: buy the majority outright and worry about the price later.

A single guaranteed majority is worth 100-120 chips on top of 10 per card, so an agent
that corners the goal suit wins the round even after overpaying badly. The hoarder
exists to keep the rest of the table honest about that: it repeatedly bids up one suit
towards the majority threshold, which reprices scarce inventory and punishes agents
that keep selling a suit at a flat "about ten chips" valuation regardless of how few of
it remain available.

It is intentionally risk-heavy. When it picks the wrong suit it loses badly, and its
P&L variance on the leaderboard should be read as the cost of that bet.
"""

from __future__ import annotations

from typing import ClassVar

from figgiebench.agents.base import BaseAgent, Decision
from figgiebench.agents.registry import register_agent
from figgiebench.engine.actions import Action, Bid, Buy, NoOp, Offer, Sell
from figgiebench.engine.cards import Suit
from figgiebench.engine.config import GameContext
from figgiebench.engine.state import Observation

__all__ = ["HoarderAgent"]

CLEARING_PRICE = 2
"""Price at which the hoarder dumps suits it does not want."""


@register_agent("hoarder")
class HoarderAgent(BaseAgent):
    """Corner one suit, liquidate the rest.

    Attributes:
        target_holding: Cards of the target suit to accumulate. Six guarantees a strict
            majority under either goal size.
        max_price: Highest price paid per card while still short of the target.
        cash_reserve: Chips kept back so the agent is never fully cash-constrained.
    """

    kind: ClassVar[str] = "hoarder"

    def __init__(
        self,
        agent_id: str,
        *,
        target_holding: int = 6,
        max_price: int = 25,
        cash_reserve: int = 20,
    ) -> None:
        super().__init__(agent_id)
        if target_holding < 1:
            msg = f"target_holding must be positive, got {target_holding}"
            raise ValueError(msg)
        self.target_holding = target_holding
        self.max_price = max_price
        self.cash_reserve = cash_reserve
        self._target: Suit = Suit.SPADES

    async def reset(self, context: GameContext) -> None:
        """Corner whichever suit the deal already gave the agent a head start in."""
        await super().reset(context)
        longest = context.initial_hand.largest_suits()
        self._target = longest[int(self.rng.integers(0, len(longest)))]

    @property
    def target_suit(self) -> Suit:
        """The suit being cornered."""
        return self._target

    async def act(self, observation: Observation) -> Decision:
        """Accumulate the target suit; dump everything else."""
        return Decision(action=self._choose(observation))

    def _choose(self, observation: Observation) -> Action:
        target = self._target
        held = observation.hand[target]
        budget = max(0, observation.cash - self.cash_reserve)
        view = observation.quote_view(target)

        if held < self.target_holding:
            if (
                view.ask is not None
                and view.ask_owner != observation.player_id
                and view.ask <= min(self.max_price, budget)
            ):
                return Buy(target)
            price = min(self.max_price, budget)
            floor = (view.bid + 1) if view.bid is not None else 1
            if floor <= price and (view.ask is None or price < view.ask):
                return Bid(target, price)

        for suit in Suit:
            if suit is target or observation.hand[suit] < 1:
                continue
            other = observation.quote_view(suit)
            if other.bid is not None and other.bid_owner != observation.player_id:
                return Sell(suit)
            if (other.ask is None or other.ask > CLEARING_PRICE) and (
                other.bid is None or other.bid < CLEARING_PRICE
            ):
                return Offer(suit, CLEARING_PRICE)
        return NoOp()

    def params(self) -> dict[str, object]:
        """Configuration recorded in the run manifest."""
        return {
            "target_holding": self.target_holding,
            "max_price": self.max_price,
            "cash_reserve": self.cash_reserve,
        }
