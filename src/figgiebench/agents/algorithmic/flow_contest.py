"""Reweight feasible four-seat deals using public buying and selling decisions."""

from functools import lru_cache
from math import factorial, isfinite, prod
from typing import ClassVar

import numpy as np

from figgiebench.agents.algorithmic.contest import ContestTrader
from figgiebench.agents.algorithmic.order_signals import ORDER_SIGNALS
from figgiebench.agents.algorithmic.solver import IntArray, SolverPrices, _payoff_table
from figgiebench.agents.registry import register_agent
from figgiebench.engine.actions import Side
from figgiebench.engine.cards import ALL_DECK_CONFIGURATIONS, COUNTERPART, Suit, SuitCounts
from figgiebench.engine.config import GameContext
from figgiebench.engine.events import PublicEvent, QuotePosted, Trade
from figgiebench.engine.state import Observation
from figgiebench.inference.belief import BeliefState

# All possible ten-card hands. A particular suit allocation has as many
# ordered realisations as the product of the three multinomial coefficients.
# Our hand is fixed and every deck is a permutation of the same four sizes.
_HANDS = np.array(
    [
        (a, b, c, 10 - a - b - c)
        for a in range(11)
        for b in range(11 - a)
        for c in range(11 - a - b)
    ],
    dtype=np.int64,
)
_WAYS = np.array([factorial(10) / prod(factorial(k) for k in row) for row in _HANDS])
_RADIX = np.array([1, 32, 1024, 0])
_CODES = _HANDS @ _RADIX
_PAIRS = _CODES[:, None] + _CODES
_INDEX = np.full(32**3, -1, dtype=np.int64)
_INDEX[_CODES] = np.arange(len(_HANDS))
_LOG_RATIOS = np.asarray(ORDER_SIGNALS)


@lru_cache(maxsize=12)
def _layouts(hand: SuitCounts) -> tuple[tuple[IntArray, IntArray, IntArray], ...]:
    """Enumerate all ordered opposing hands compatible with each legal deck."""
    layouts = []
    for deck in ALL_DECK_CONFIGURATIONS:
        rest = np.array([deck.counts[s] - hand[s] for s in Suit])
        if np.any(rest < 0):
            empty = np.empty(0, dtype=np.int64)
            layouts.append((empty, empty, empty))
            continue
        # A negative remainder in any digit borrows into 11..31, which
        # cannot denote a ten-card hand. The fourth count follows from 30.
        third = _INDEX[(rest @ _RADIX - _PAIRS) % len(_INDEX)]
        a, b = np.nonzero(third >= 0)
        layouts.append((a, b, third[a, b]))
    return tuple(layouts)


@register_agent("flow_contest")
class FlowContest(ContestTrader):
    """Infer hidden holdings under a soft, opponent-independent action model.

    Bidders tend to hold two to four cards and a strong same-colour partner.
    Sellers tend to have little chance of the bonus or a spare card. Each
    rival contributes only their latest signal per suit. Public inventory
    constraints remain hard even when an action looks very unlikely.
    """

    kind: ClassVar[str] = "flow_contest"

    def __init__(
        self,
        agent_id: str,
        *,
        strength: float = 1.0,
        bid_scale: float = 1.0,
        sale_pressure: float = 1.0,
        offer_weight: float = 0.0,
        fitted: bool = False,
    ) -> None:
        super().__init__(agent_id)
        if not all(
            isfinite(x) and 0 <= x <= 4 for x in (strength, bid_scale, sale_pressure, offer_weight)
        ):
            raise ValueError("Flow policy weights must be finite and between zero and four")
        self.strength = strength
        self.bid_scale = bid_scale
        self.sale_pressure = sale_pressure
        self.offer_weight = offer_weight
        self.fitted = fitted

    def params(self) -> dict[str, object]:
        """Record all fitted parameters for reproduction."""
        return {
            "strength": self.strength,
            "bid_scale": self.bid_scale,
            "sale_pressure": self.sale_pressure,
            "offer_weight": self.offer_weight,
            "fitted": self.fitted,
        }

    async def reset(self, context: GameContext) -> None:
        """Forget all actions from prior deals."""
        await super().reset(context)
        self._signals = np.zeros((len(self._seat), 4, len(_HANDS)))

    async def observe(self, event: PublicEvent) -> None:
        """Score the active trader's hand immediately before the transfer."""
        if isinstance(event, (QuotePosted, Trade)):
            if isinstance(event, Trade):
                actor, side = event.aggressor, event.aggressor_side
            else:
                actor, side = event.actor, event.side
            if actor in self._seat:
                seat = self._seat[actor]
                i = event.suit.order
                j = COUNTERPART[event.suit].order
                own = _HANDS[:, i] + self._delta[i, seat]
                other = _HANDS[:, j] + self._delta[j, seat]
                if self.fitted:
                    # Indices match the training order: bid, offer, buy, sell.
                    kind = 2 * int(isinstance(event, Trade)) + int(side is Side.ASK)
                    band = int(event.price >= 8)
                    score = _LOG_RATIOS[kind, band, own.clip(0, 6), other.clip(0, 6)]
                elif side is Side.BID:
                    score = 0.53 * (other - 2.5) - 0.50 * (own - 3) ** 2
                else:
                    score = 0.42 * (2.5 - other) - 0.6 * np.maximum(0, 2 - abs(own - 3))
                self._signals[seat, i] = np.clip(score, -2.0, 1.5)
                self._prices = None
        await super().observe(event)

    def _constrained_prices(self, observation: Observation) -> SolverPrices:
        """Integrate the exact transfer payoff over the reweighted hands."""
        legal = (_HANDS[None, :, :] >= self._floor.T[:, None, :]).all(axis=2)
        weights = legal * _WAYS * np.exp(self.strength * self._signals.sum(axis=1))
        p = np.zeros(4)
        buy, sell = np.zeros((4, 4)), np.zeros((4, 4))
        layouts = _layouts(self.context.initial_hand)
        for deck, (a, b, c) in zip(ALL_DECK_CONFIGURATIONS, layouts, strict=True):
            mass = weights[0, a] * weights[1, b] * weights[2, c]
            if not mass.any():
                continue
            i = deck.goal_suit.order
            p[i] += mass.sum()
            size = deck.goal_size
            bids, asks = _payoff_table(
                size,
                observation.hand[deck.goal_suit],
                observation.rules.majority_bonus(size),
                observation.seat,
                observation.rules.card_payout,
                majority_weight=1.0,
            )
            # Aggregate identical current inventories before pricing. Remove
            # impossible histories before indexing signed ownership changes.
            valid = mass > 0
            x = _HANDS[a[valid], i] + self._delta[i, 0]
            y = _HANDS[b[valid], i] + self._delta[i, 1]
            counts = np.bincount(x * (size + 1) + y, weights=mass[valid], minlength=(size + 1) ** 2)
            buy[i] += counts @ bids.reshape(-1, 4)
            sell[i] += counts @ asks.reshape(-1, 4)
        total = p.sum()
        if not total:
            raise ValueError("No compatible deal after public ownership evidence")
        belief = BeliefState.from_mapping({s: float(p[s.order] / total) for s in Suit})
        return SolverPrices(belief, buy / total, sell / total)
