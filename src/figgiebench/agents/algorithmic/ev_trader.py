"""Shared order-sending behaviour for expected-value baselines.

Every strategy in DiSilvio et al. (2021) shares one order-sending routine and differs
only in how it forms its expected values (their Algorithm 2). FiggieBench keeps that
separation: subclasses implement :meth:`ExpectedValueTrader.expected_values` and
inherit identical execution logic, so performance differences are attributable to
valuation rather than to accidental differences in order placement.

The paper's routine is::

    pick buy or sell with probability 1/2
    if buying:  price ~ U(0, p_buy);        send limit buy  at min(price, best_ask)
    if selling: price ~ U(p_sell, 2p_sell); send limit sell at max(price, best_bid)

Two deviations are required by official Figgie semantics and are applied uniformly:
prices are integers, and a quote that does not improve the live quote on its own side
is dropped rather than submitted, because Figgie would reject it. Baselines that
knowingly submit rejectable orders would pollute the illegal-action metric that exists
to characterise language models.
"""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from typing import ClassVar

from figgiebench.agents.base import BaseAgent, Decision
from figgiebench.engine.actions import Action, Bid, Buy, NoOp, Offer, Sell
from figgiebench.engine.cards import Suit
from figgiebench.engine.state import Observation
from figgiebench.inference.belief import BeliefState

__all__ = ["ExpectedValueTrader", "ExpectedValues"]


@dataclass(frozen=True, slots=True)
class ExpectedValues:
    """What one suit is worth to an agent, in each direction.

    Attributes:
        buy: Most the agent would pay for one more card.
        sell: Least the agent would accept for one it holds.
    """

    buy: float
    sell: float

    @classmethod
    def symmetric(cls, value: float) -> ExpectedValues:
        """Equal buy and sell values, as used by every non-fundamentalist baseline."""
        return cls(buy=value, sell=value)


class ExpectedValueTrader(BaseAgent):
    """Base class implementing the paper's order-sending algorithm.

    Attributes:
        aggression: Probability of taking a resting quote outright when it is already
            better than the drawn limit price. At ``1.0`` this is the paper's
            behaviour, where a limit order that crosses executes immediately.
    """

    kind: ClassVar[str] = "ev_trader"

    def __init__(self, agent_id: str, *, aggression: float = 1.0) -> None:
        super().__init__(agent_id)
        if not 0.0 <= aggression <= 1.0:
            msg = f"aggression must be in [0, 1], got {aggression}"
            raise ValueError(msg)
        self.aggression = aggression

    @abstractmethod
    def expected_values(self, observation: Observation, suit: Suit) -> ExpectedValues:
        """Return this agent's buy and sell values for ``suit``."""
        raise NotImplementedError

    def choose_suit(self, observation: Observation) -> Suit:
        """Pick which suit to act in. Uniform by default, as in the paper."""
        del observation
        return list(Suit)[int(self.rng.integers(0, len(Suit)))]

    async def act(self, observation: Observation) -> Decision:
        """Draw a side and a price, then submit the strongest legal order."""
        suit = self.choose_suit(observation)
        values = self.expected_values(observation, suit)
        buying = bool(self.rng.random() < 0.5)
        action = (
            self._buy_action(observation, suit, values.buy)
            if buying
            else self._sell_action(observation, suit, values.sell)
        )
        return Decision(action=action, belief=self.current_belief())

    def current_belief(self) -> BeliefState | None:
        """Belief exposed with each decision. ``None`` unless the subclass has one."""
        return None

    # ------------------------------------------------------------- order side

    def _buy_action(self, observation: Observation, suit: Suit, value: float) -> Action:
        if value <= 0:
            return NoOp()
        view = observation.quote_view(suit)
        limit = int(self.rng.uniform(0.0, value))
        if (
            view.ask is not None
            and view.ask_owner != observation.player_id
            and view.ask <= max(limit, 0)
            and view.ask <= observation.cash
            and self.rng.random() <= self.aggression
        ):
            return Buy(suit)
        price = min(limit, observation.cash)
        if price < 1:
            return NoOp()
        if view.bid is not None and price <= view.bid:
            return NoOp()
        if view.ask is not None and price >= view.ask:
            return NoOp()
        return Bid(suit, price)

    def _sell_action(self, observation: Observation, suit: Suit, value: float) -> Action:
        if observation.hand[suit] < 1:
            return NoOp()
        view = observation.quote_view(suit)
        limit = int(self.rng.uniform(value, 2.0 * value)) if value > 0 else 1
        if (
            view.bid is not None
            and view.bid_owner != observation.player_id
            and view.bid >= limit
            and self.rng.random() <= self.aggression
        ):
            return Sell(suit)
        price = max(1, limit)
        if view.ask is not None and price >= view.ask:
            return NoOp()
        if view.bid is not None and price <= view.bid:
            return NoOp()
        return Offer(suit, price)

    def params(self) -> dict[str, object]:
        """Configuration recorded in the run manifest."""
        return {"aggression": self.aggression}
