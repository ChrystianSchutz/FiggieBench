"""TiltInventory: the naive structural heuristic, kept honest about being naive.

Inspired by the ``TiltInventory`` archetype in ``0xDub/figgie-auto``. The agent takes
its longest suit to be the common suit, concludes that the same-colour counterpart is
the goal suit, and then accumulates that suit while liquidating everything else.

This is exactly the inference the requirements warn against hard-coding as truth: the
longest suit in a ten-card hand is often *not* the 12-card suit. The agent is included
precisely so the leaderboard can show what that shortcut costs relative to the
Bayesian baseline, which represents the same intuition probabilistically.
"""

from __future__ import annotations

from typing import ClassVar

from figgiebench.agents.base import BaseAgent, Decision
from figgiebench.agents.registry import register_agent
from figgiebench.engine.actions import Action, Bid, Buy, NoOp, Offer, Sell
from figgiebench.engine.cards import Suit
from figgiebench.engine.config import GameContext
from figgiebench.engine.state import Observation
from figgiebench.inference.belief import BeliefState

__all__ = ["TiltInventoryAgent"]


@register_agent("tilt")
class TiltInventoryAgent(BaseAgent):
    """Accumulate the presumed goal suit; dump the rest.

    Attributes:
        max_buy_price: Highest price the agent will pay for a presumed goal card.
        dump_price: Price at which it offers the suits it does not want.
        confidence: Probability mass the reported belief puts on its guess. Reporting a
            belief makes the agent's overconfidence visible in the calibration metrics
            rather than hidden inside its trading.
    """

    kind: ClassVar[str] = "tilt"

    def __init__(
        self,
        agent_id: str,
        *,
        max_buy_price: int = 14,
        dump_price: int = 4,
        confidence: float = 0.7,
    ) -> None:
        super().__init__(agent_id)
        if not 0.25 <= confidence <= 1.0:
            msg = f"confidence must be in [0.25, 1], got {confidence}"
            raise ValueError(msg)
        self.max_buy_price = max_buy_price
        self.dump_price = dump_price
        self.confidence = confidence
        self._target: Suit = Suit.SPADES

    async def reset(self, context: GameContext) -> None:
        """Fix the target suit from the dealt hand and never revise it."""
        await super().reset(context)
        longest = context.initial_hand.largest_suits()
        index = int(self.rng.integers(0, len(longest)))
        self._target = longest[index].counterpart

    @property
    def target_suit(self) -> Suit:
        """The suit this agent believes is the goal suit."""
        return self._target

    async def belief(self) -> BeliefState | None:
        """Report the agent's fixed, deliberately overconfident belief."""
        return self._belief()

    def _belief(self) -> BeliefState:
        rest = (1.0 - self.confidence) / 3.0
        return BeliefState.from_mapping(
            {suit.value: (self.confidence if suit is self._target else rest) for suit in Suit}
        )

    async def act(self, observation: Observation) -> Decision:
        """Buy the target suit, sell everything else."""
        return Decision(action=self._choose(observation), belief=self._belief())

    def _choose(self, observation: Observation) -> Action:
        target = self._target
        view = observation.quote_view(target)
        if (
            view.ask is not None
            and view.ask_owner != observation.player_id
            and view.ask <= min(self.max_buy_price, observation.cash)
        ):
            return Buy(target)

        for suit in Suit:
            if suit is target or observation.hand[suit] < 1:
                continue
            other = observation.quote_view(suit)
            if (
                other.bid is not None
                and other.bid_owner != observation.player_id
                and other.bid >= 1
            ):
                return Sell(suit)

        if observation.cash >= 1:
            price = min(self.max_buy_price, observation.cash)
            floor = (view.bid + 1) if view.bid is not None else 1
            if floor <= price and (view.ask is None or price < view.ask):
                return Bid(target, max(floor, min(price, self.max_buy_price)))

        for suit in Suit:
            if suit is target or observation.hand[suit] < 1:
                continue
            other = observation.quote_view(suit)
            if (other.ask is None or self.dump_price < other.ask) and (
                other.bid is None or self.dump_price > other.bid
            ):
                return Offer(suit, self.dump_price)
        return NoOp()

    def params(self) -> dict[str, object]:
        """Configuration recorded in the run manifest."""
        return {
            "max_buy_price": self.max_buy_price,
            "dump_price": self.dump_price,
            "confidence": self.confidence,
        }
