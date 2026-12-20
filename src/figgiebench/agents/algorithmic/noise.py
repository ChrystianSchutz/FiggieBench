"""Noise baselines: the benchmark's lower bound and its liquidity of last resort.

Two variants are provided because they answer different questions. ``random`` is a
sanity floor -- any agent that cannot beat uniformly random legal play is broken.
``noise`` is the price-noise trader of DiSilvio et al. (2021), which anchors on the
market and perturbs it lognormally; it supplies exploitable but not absurd liquidity,
which is what makes the exploitation metrics meaningful.
"""

from __future__ import annotations

from math import exp
from typing import ClassVar

from figgiebench.agents.algorithmic.ev_trader import ExpectedValues, ExpectedValueTrader
from figgiebench.agents.algorithmic.reference import DEFAULT_FALLBACK_PRICE, reference_price
from figgiebench.agents.base import BaseAgent, Decision
from figgiebench.agents.registry import register_agent
from figgiebench.engine.actions import Action, Bid, Buy, Cancel, NoOp, Offer, Sell
from figgiebench.engine.cards import Suit
from figgiebench.engine.state import Observation

__all__ = ["NoiseTrader", "RandomAgent"]


@register_agent("noise")
class NoiseTrader(ExpectedValueTrader):
    """Price-noise trader: ``p* = reference * exp(Z)`` with ``Z ~ N(0, sigma^2)``.

    Follows the paper, which anchors on the best bid. FiggieBench anchors on
    :func:`~figgiebench.agents.algorithmic.reference.reference_price` instead, because
    Figgie clears all quotes after every trade and the best bid is frequently absent;
    falling back to the last print keeps the agent trading rather than idling.

    Attributes:
        sigma: Standard deviation of the log-price shock.
        fallback_price: Anchor used when the market is silent.
    """

    kind: ClassVar[str] = "noise"

    def __init__(
        self,
        agent_id: str,
        *,
        sigma: float = 1.0,
        fallback_price: float = DEFAULT_FALLBACK_PRICE,
        aggression: float = 1.0,
    ) -> None:
        super().__init__(agent_id, aggression=aggression)
        if sigma <= 0:
            msg = f"sigma must be positive, got {sigma}"
            raise ValueError(msg)
        self.sigma = sigma
        self.fallback_price = fallback_price

    def expected_values(self, observation: Observation, suit: Suit) -> ExpectedValues:
        """Perturb the reference price lognormally."""
        anchor = reference_price(observation, suit, fallback=self.fallback_price)
        shock = float(self.rng.normal(0.0, self.sigma))
        return ExpectedValues.symmetric(anchor * exp(shock))

    def params(self) -> dict[str, object]:
        """Configuration recorded in the run manifest."""
        return {
            "sigma": self.sigma,
            "fallback_price": self.fallback_price,
            "aggression": self.aggression,
        }


@register_agent("random")
class RandomAgent(BaseAgent):
    """Uniformly random legal action.

    Deliberately dumb, and deliberately *legal*: it samples from the actions the engine
    would accept given the current market, so a non-zero illegal-action rate for this
    agent means the engine's validation and the agent's view of legality disagree.
    """

    kind: ClassVar[str] = "random"

    def __init__(
        self, agent_id: str, *, max_price: int = 20, pass_probability: float = 0.1
    ) -> None:
        super().__init__(agent_id)
        if max_price < 1:
            msg = f"max_price must be at least 1, got {max_price}"
            raise ValueError(msg)
        if not 0.0 <= pass_probability <= 1.0:
            msg = f"pass_probability must be in [0, 1], got {pass_probability}"
            raise ValueError(msg)
        self.max_price = max_price
        self.pass_probability = pass_probability

    async def act(self, observation: Observation) -> Decision:
        """Choose uniformly among the actions that are legal right now."""
        if self.rng.random() < self.pass_probability:
            return Decision(action=NoOp())
        candidates = self._legal_actions(observation)
        if not candidates:
            return Decision(action=NoOp())
        index = int(self.rng.integers(0, len(candidates)))
        return Decision(action=candidates[index])

    def _legal_actions(self, observation: Observation) -> list[Action]:
        actions: list[Action] = []
        ceiling = min(self.max_price, observation.cash)
        for suit in Suit:
            view = observation.quote_view(suit)
            if (
                view.ask is not None
                and view.ask_owner != observation.player_id
                and view.ask <= observation.cash
            ):
                actions.append(Buy(suit))
            if (
                view.bid is not None
                and view.bid_owner != observation.player_id
                and observation.hand[suit] >= 1
            ):
                actions.append(Sell(suit))
            floor = (view.bid + 1) if view.bid is not None else 1
            cap = (view.ask - 1) if view.ask is not None else ceiling
            if floor <= min(cap, ceiling):
                price = int(self.rng.integers(floor, min(cap, ceiling) + 1))
                actions.append(Bid(suit, price))
            if observation.hand[suit] >= 1:
                sell_floor = (view.bid + 1) if view.bid is not None else 1
                sell_cap = (view.ask - 1) if view.ask is not None else self.max_price
                if sell_floor <= sell_cap:
                    price = int(self.rng.integers(sell_floor, sell_cap + 1))
                    actions.append(Offer(suit, price))
        if observation.own_quotes:
            actions.append(Cancel())
        return actions

    def params(self) -> dict[str, object]:
        """Configuration recorded in the run manifest."""
        return {"max_price": self.max_price, "pass_probability": self.pass_probability}
