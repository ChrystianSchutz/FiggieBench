"""A bounded order-flow signal layered on the inventory posterior."""

from typing import ClassVar

import numpy as np

from figgiebench.agents.algorithmic.solver import InventorySolver, SolverPrices
from figgiebench.agents.registry import register_agent
from figgiebench.engine.actions import Side
from figgiebench.engine.cards import Suit
from figgiebench.engine.config import GameContext
from figgiebench.engine.events import PublicEvent, QuotePosted, Trade
from figgiebench.engine.state import Observation
from figgiebench.inference.belief import BeliefState


@register_agent("consensus_trader")
class ConsensusTrader(InventorySolver):
    """Reprice the goal suits when distinct players reveal willingness to trade.

    An expensive bid or cheap offer is informative. A trade initiated at that
    price gets more weight than a posted order. Each rival has one replaceable
    signal per suit, so a player repeating a quote cannot manufacture consensus.
    """

    kind: ClassVar[str] = "consensus_trader"

    async def reset(self, context: GameContext) -> None:
        """Start with no behavioral evidence and the private-hand prior."""
        await super().reset(context)
        self._signals = np.zeros((len(context.opponents), len(Suit)))

    async def observe(self, event: PublicEvent) -> None:
        """Update inventory evidence first, then the public actor's directional signal."""
        await super().observe(event)
        if isinstance(event, Trade):
            self._signal(
                event.buyer,
                event.suit,
                Side.BID,
                event.price,
                1.0 if event.buyer == event.aggressor else 0.75,
            )
            self._signal(
                event.seller,
                event.suit,
                Side.ASK,
                event.price,
                1.0 if event.seller == event.aggressor else 0.75,
            )
        elif isinstance(event, QuotePosted):
            self._signal(event.actor, event.suit, event.side, event.price, 0.5)

    def _signal(self, actor: str, suit: Suit, side: Side, price: int, weight: float) -> None:
        if actor not in self._seat:
            return
        scale = max(1, self.context.rules.card_payout)
        relative = (price - scale / 2) / (price + scale / 2)
        signal = weight * (max(0.0, relative) if side is Side.BID else min(0.0, relative))
        index = self._seat[actor], suit.order
        if self._signals[index] != signal:
            self._signals[index] = signal
            self._prices = None

    def prices(self, observation: Observation) -> SolverPrices:
        """Tilt only supported suits and reweight every conditional marginal once."""
        if self._prices is None:
            base = super().prices(observation)
            weights = np.exp2(np.clip(self._signals.sum(axis=0), -1.5, 1.5))
            weights /= base.belief.as_array() @ weights
            belief = BeliefState.from_mapping(
                {s: min(1.0, base.belief[s] * weights[s.order]) for s in Suit}
            )
            self._prices = SolverPrices(
                belief, base.buy * weights[:, None], base.sell * weights[:, None]
            )
            self._last_belief = belief
        return self._prices
