"""Pick-off trader: punish quotes that the tape has already contradicted.

The agent forms no view on the goal suit. It maintains an exponentially weighted mean
of printed prices per suit and takes any quote far enough away from it. That makes it
the benchmark's adverse-selection instrument: an agent that leaves quotes standing
after the information state has moved -- a slow model, or one that forgets it is
quoting -- pays this agent for the privilege.
"""

from __future__ import annotations

from typing import ClassVar

from figgiebench.agents.algorithmic.reference import DEFAULT_FALLBACK_PRICE
from figgiebench.agents.base import BaseAgent, Decision
from figgiebench.agents.registry import register_agent
from figgiebench.engine.actions import Action, Buy, NoOp, Sell
from figgiebench.engine.cards import Suit
from figgiebench.engine.config import GameContext
from figgiebench.engine.events import PublicEvent, Trade
from figgiebench.engine.state import Observation

__all__ = ["PickOffTrader"]


@register_agent("pickoff")
class PickOffTrader(BaseAgent):
    """Take quotes that deviate from the recent printed price by more than a margin.

    Attributes:
        margin: Relative distance from the reference price required to act.
        decay: Weight of the newest print in the exponential mean, in ``(0, 1]``.
        fallback_price: Reference used before any print exists.
    """

    kind: ClassVar[str] = "pickoff"

    def __init__(
        self,
        agent_id: str,
        *,
        margin: float = 0.35,
        decay: float = 0.4,
        fallback_price: float = DEFAULT_FALLBACK_PRICE,
    ) -> None:
        super().__init__(agent_id)
        if not 0.0 < decay <= 1.0:
            msg = f"decay must be in (0, 1], got {decay}"
            raise ValueError(msg)
        if margin < 0:
            msg = f"margin must be non-negative, got {margin}"
            raise ValueError(msg)
        self.margin = margin
        self.decay = decay
        self.fallback_price = fallback_price
        self._value: dict[Suit, float] = {}

    async def reset(self, context: GameContext) -> None:
        """Forget the previous round's tape."""
        await super().reset(context)
        self._value = {}

    async def observe(self, event: PublicEvent) -> None:
        """Fold prints into the per-suit exponential mean."""
        if isinstance(event, Trade):
            previous = self._value.get(event.suit, float(event.price))
            self._value[event.suit] = self.decay * event.price + (1.0 - self.decay) * previous

    def value_of(self, suit: Suit) -> float:
        """Current reference value for ``suit``."""
        return self._value.get(suit, self.fallback_price)

    async def act(self, observation: Observation) -> Decision:
        """Take the most mispriced quote available, if any clears the margin."""
        return Decision(action=self._choose(observation))

    def _choose(self, observation: Observation) -> Action:
        best_action: Action = NoOp()
        best_edge = 0.0
        for suit in Suit:
            view = observation.quote_view(suit)
            value = self.value_of(suit)
            if (
                view.ask is not None
                and view.ask_owner != observation.player_id
                and view.ask <= observation.cash
                and view.ask < value * (1.0 - self.margin)
            ):
                edge = value - view.ask
                if edge > best_edge:
                    best_action, best_edge = Buy(suit), edge
            if (
                view.bid is not None
                and view.bid_owner != observation.player_id
                and observation.hand[suit] >= 1
                and view.bid > value * (1.0 + self.margin)
            ):
                edge = view.bid - value
                if edge > best_edge:
                    best_action, best_edge = Sell(suit), edge
        return best_action

    def params(self) -> dict[str, object]:
        """Configuration recorded in the run manifest."""
        return {
            "margin": self.margin,
            "decay": self.decay,
            "fallback_price": self.fallback_price,
        }
