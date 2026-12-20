"""Inventory-constrained inference and counterparty-specific execution for Figgie.

For a four-seat table we count deals consistent with our cards and every public
proof of ownership. An ask proves the seller currently has at least one card.
Combining that observation with signed transfers gives a lower bound on the
seller's *initial* inventory. Raising a bound restricts the posterior once,
regardless of how often a card circulates. This is an exact conditional deal
distribution given these inequalities. It does not model the likelihood that a
strategic opponent chose a particular action.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import comb, isfinite
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from figgiebench.agents.base import BaseAgent, Decision
from figgiebench.agents.registry import register_agent
from figgiebench.engine.actions import Action, Bid, Buy, NoOp, Offer, Sell, Side
from figgiebench.engine.cards import ALL_DECK_CONFIGURATIONS, Suit, SuitCounts
from figgiebench.engine.config import GameContext
from figgiebench.engine.events import PublicEvent, QuotePosted, Trade
from figgiebench.engine.state import Observation
from figgiebench.inference.belief import BeliefState
from figgiebench.inference.posterior import deck_likelihood_weights, posterior_from_hand
from figgiebench.inference.valuation import ReferenceValuation

type Floors = tuple[int, ...]
type SuitProblem = tuple[int, Floors]
type FloatArray = NDArray[np.float64]
type IntArray = NDArray[np.int64]

# Polynomial coefficient (a,b) counts ways to deal a cards to opponent 0,
# b to opponent 1, and the remainder to opponent 2. Packing into integer limbs
# lets Python multiply polynomials exactly. Every coefficient is <= 3**30.
_STRIDE = 31
_BYTES = 8
_ALL = 3  # Column for an unidentified counterparty beside the three named seats.


@lru_cache(maxsize=1024)
def _allocations(problem: SuitProblem) -> tuple[IntArray, FloatArray, int]:
    remaining, floors = problem
    holdings = []
    ways = []
    packed = 0
    for a in range(floors[0], min(10, remaining) + 1):
        for b in range(floors[1], min(10, remaining - a) + 1):
            c = remaining - a - b
            if floors[2] <= c <= 10:
                weight = comb(remaining, a) * comb(remaining - a, b)
                packed |= weight << ((_STRIDE * a + b) * _BYTES * 8)
                holdings.append((a, b, c))
                ways.append(weight)
    return np.array(holdings, dtype=np.int64).reshape(-1, 3), np.array(ways, dtype=float), packed


@lru_cache(maxsize=1024)
def _complement(problems: tuple[SuitProblem, ...]) -> NDArray[np.uint64]:
    polynomial = 1
    for problem in problems:
        polynomial *= _allocations(problem)[2]
    # Only coefficients through (10,10) can complete a legal first and second hand.
    length = 10 * _STRIDE + 11
    mask = (1 << (length * _BYTES * 8)) - 1
    return np.frombuffer((polynomial & mask).to_bytes(length * _BYTES, "little"), dtype="<u8")


@dataclass(frozen=True)
class _Worlds:
    suit: Suit
    goal_size: int
    holdings: IntArray
    mass: FloatArray


@lru_cache(maxsize=384)
def _worlds(hand: SuitCounts, floors: tuple[Floors, ...]) -> tuple[_Worlds, ...]:
    """Marginalise all three non-goal suits while enforcing every initial hand size."""
    probabilities: dict[tuple[Suit, int], FloatArray] = {}
    for deck, prior in zip(ALL_DECK_CONFIGURATIONS, deck_likelihood_weights(hand), strict=True):
        if not prior:
            continue
        goal = deck.goal_suit
        problems = [(deck.counts[s] - hand[s], floors[s.order]) for s in Suit]
        holdings, ways, _ = _allocations(problems[goal.order])
        complement = _complement(
            tuple(sorted(p for i, p in enumerate(problems) if i != goal.order))
        )
        indices = (10 - holdings[:, 0]) * _STRIDE + 10 - holdings[:, 1]
        mass = ways * complement[indices] * prior
        key = goal, deck.goal_size
        if key in probabilities:
            probabilities[key] += mass
        else:
            probabilities[key] = mass

    total = sum(float(mass.sum()) for mass in probabilities.values())
    if not total:
        raise ValueError("Public inventory evidence excludes every four-seat Figgie deal")
    return tuple(
        _Worlds(s, size, _allocations((size - hand[s], floors[s.order]))[0], mass / total)
        for (s, size), mass in probabilities.items()
        if mass.any()
    )


@lru_cache(maxsize=256)
def _holding_tails(hand: SuitCounts, floors: tuple[Floors, ...]) -> FloatArray:
    """P(initial holding >= count | goal, observed floors) for every rival and suit."""
    histogram = np.zeros((4, 4, 3, 12))
    for deck, prior in zip(ALL_DECK_CONFIGURATIONS, deck_likelihood_weights(hand), strict=True):
        if not prior:
            continue
        problems = [(deck.counts[s] - hand[s], floors[s.order]) for s in Suit]
        for i, problem in enumerate(problems):
            holdings, ways, _ = _allocations(problem)
            other = _complement(tuple(sorted(problems[:i] + problems[i + 1 :])))
            counts = ways * other[(10 - holdings[:, 0]) * _STRIDE + 10 - holdings[:, 1]] * prior
            for seat in range(3):
                histogram[deck.goal_suit.order, i, seat] += np.bincount(
                    holdings[:, seat], weights=counts, minlength=12
                )
    tails = histogram[..., ::-1].cumsum(axis=-1)[..., ::-1]
    return np.divide(tails, tails[..., :1], out=np.zeros_like(tails), where=tails[..., :1] > 0)


def _bonus(own: int, opponents: IntArray, pot: int, seat: int) -> IntArray:
    """Use the settlement engine's exact seat-order remainder on ties."""
    tied = opponents == own
    n = 1 + tied.sum(axis=1)
    base = pot // n + (tied[:, :seat].sum(axis=1) < pot % n)
    return np.where(opponents.max(axis=1) <= own, base, 0)


def _marginals(
    own: int, others: IntArray, bonus: int, seat: int, payout: int, *, majority_weight: float
) -> tuple[FloatArray, FloatArray]:
    current = _bonus(own, others, bonus, seat)
    buys = np.zeros((len(others), 4))
    sells = np.zeros_like(buys)
    for other in range(3):
        transfer = np.zeros(3, dtype=np.int64)
        transfer[other] = 1
        change = _bonus(own + 1, others - transfer, bonus, seat) - current
        buys[:, other] = np.where(others[:, other] > 0, payout + majority_weight * change, 0)
        if own:
            change = current - _bonus(own - 1, others + transfer, bonus, seat)
            sells[:, other] = payout + majority_weight * change
    # Before a counterparty is known, average over opponents able to deliver.
    buys[:, _ALL] = buys[:, :3].sum(axis=1) / np.maximum((others > 0).sum(axis=1), 1)
    sells[:, _ALL] = sells[:, :3].mean(axis=1)
    return buys, sells


@lru_cache(maxsize=512)
def _payoff_table(
    size: int, own: int, bonus: int, seat: int, payout: int, *, majority_weight: float
) -> tuple[FloatArray, FloatArray]:
    """Build once for each inventory, then gather per-world transfer values by index."""
    remaining = size - own
    holdings = np.array(
        [(a, b, remaining - a - b) for a in range(remaining + 1) for b in range(remaining - a + 1)],
        dtype=np.int64,
    )
    buy, sell = _marginals(own, holdings, bonus, seat, payout, majority_weight=majority_weight)
    buy_table = np.zeros((size + 1, size + 1, 4))
    sell_table = np.zeros_like(buy_table)
    indices = holdings[:, 0], holdings[:, 1]
    buy_table[indices], sell_table[indices] = buy, sell
    return buy_table, sell_table


@dataclass(frozen=True)
class SolverPrices:
    """Belief and marginal values by suit and opponent, with the generic price in column 3."""

    belief: BeliefState
    buy: FloatArray
    sell: FloatArray


@register_agent("inventory_solver")
class InventorySolver(BaseAgent):
    """Trade the largest estimated surplus across the entire book.

    Four-seat games use exact constrained deals and distinguish buying from a
    leader from buying from a trailing seat. Other table sizes and the
    inventory_evidence=False ablation use the dealt-hand posterior and the
    benchmark's exchangeable current-opponent valuation. market_weight tilts
    goal probabilities toward high prices in third-party trades. quote_weight
    sets the opportunity cost of taking a quote relative to resting in the book.
    """

    kind: ClassVar[str] = "inventory_solver"

    def __init__(
        self,
        agent_id: str,
        *,
        inventory_evidence: bool = True,
        majority_weight: float = 1.0,
        quote_weight: float = 1.0,
        market_weight: float = 0.0,
    ) -> None:
        super().__init__(agent_id)
        if not all(isfinite(x) and x >= 0 for x in (majority_weight, quote_weight, market_weight)):
            raise ValueError("Solver weights must be finite and non-negative")
        self.inventory_evidence = inventory_evidence
        self.majority_weight = majority_weight
        self.quote_weight = quote_weight
        self.market_weight = market_weight
        self._prices: SolverPrices | None = None
        self._last_belief: BeliefState | None = None

    def params(self) -> dict[str, object]:
        """Record all policy switches in the manifest."""
        return {
            "inventory_evidence": self.inventory_evidence,
            "majority_weight": self.majority_weight,
            "quote_weight": self.quote_weight,
            "market_weight": self.market_weight,
        }

    async def reset(self, context: GameContext) -> None:
        """Clear all information from the previous deal."""
        await super().reset(context)
        self._seat = {p: i for i, p in enumerate(context.opponents)}
        self._delta = np.zeros((4, len(self._seat)), dtype=np.int64)
        self._floor = self._delta.copy()
        self._tape = np.full(4, 5.0)
        self._prices = None
        self._last_belief = posterior_from_hand(context.initial_hand).goal_probabilities()

    def _seller_evidence(self, actor: str, suit: Suit) -> None:
        if actor in self._seat:
            i = suit.order, self._seat[actor]
            bound = 1 - self._delta[i]
            if bound > self._floor[i]:
                self._floor[i] = bound
                self._prices = None

    async def observe(self, event: PublicEvent) -> None:
        """Update signed transfers, evidenced holdings and third-party price history."""
        if isinstance(event, QuotePosted) and event.side is Side.ASK:
            self._seller_evidence(event.actor, event.suit)
        if isinstance(event, Trade):
            self._seller_evidence(event.seller, event.suit)
            suit = event.suit.order
            if event.buyer in self._seat:
                self._delta[suit, self._seat[event.buyer]] += 1
            if event.seller in self._seat:
                self._delta[suit, self._seat[event.seller]] -= 1
            if self.agent_id not in (event.buyer, event.seller):
                self._tape[suit] = 0.65 * self._tape[suit] + 0.35 * min(25, event.price)
            self._prices = None

    async def belief(self) -> BeliefState | None:
        """Most recent decision's belief, or the dealt-hand prior at reset."""
        return self._last_belief

    def _exchangeable_prices(self, observation: Observation) -> SolverPrices:
        prior = posterior_from_hand(self.context.initial_hand)
        values = ReferenceValuation().evaluate(
            prior,
            observation.hand,
            rules=observation.rules,
            opponent_hand_sizes=tuple(observation.card_counts[p] for p in observation.opponents),
        )
        buy, sell = np.zeros((4, 4)), np.zeros((4, 4))
        for suit, value in values.items():
            terminal = value.ev_terminal_card
            buy[suit.order] = terminal + self.majority_weight * (value.ev_buy - terminal)
            sell[suit.order] = terminal + self.majority_weight * (value.ev_sell - terminal)
        return SolverPrices(prior.goal_probabilities(), buy, sell)

    def _constrained_prices(self, observation: Observation) -> SolverPrices:
        floors = tuple(tuple(map(int, row)) for row in self._floor)
        buy, sell = np.zeros((4, 4)), np.zeros((4, 4))
        p = np.zeros(4)
        for world in _worlds(self.context.initial_hand, floors):
            i = world.suit.order
            p[i] += world.mass.sum()
            buys, sells = _payoff_table(
                world.goal_size,
                observation.hand[world.suit],
                observation.rules.majority_bonus(world.goal_size),
                observation.seat,
                observation.rules.card_payout,
                majority_weight=self.majority_weight,
            )
            offsets = self._delta[i]
            indices = world.holdings[:, 0] + offsets[0], world.holdings[:, 1] + offsets[1]
            buy[i] += world.mass @ buys[indices]
            sell[i] += world.mass @ sells[indices]
        belief = BeliefState.from_mapping({s: float(min(1, p[s.order])) for s in Suit})
        return SolverPrices(belief, buy, sell)

    def prices(self, observation: Observation) -> SolverPrices:
        """Evaluate an observation after consuming its preceding public events."""
        if self._prices is None:
            if self.inventory_evidence and len(self._seat) == 3:
                values = self._constrained_prices(observation)
            else:
                values = self._exchangeable_prices(observation)
            if self.market_weight:
                # Center the log weights before exponentiation to avoid overflow.
                log_tape = np.log(self._tape)
                supported = values.belief.as_array() > 0
                factor = np.zeros(4)
                factor[supported] = np.exp(
                    self.market_weight * (log_tape[supported] - log_tape[supported].max())
                )
                factor /= values.belief.as_array() @ factor
                belief = BeliefState.from_mapping(
                    {s: min(1.0, values.belief[s] * factor[s.order]) for s in Suit}
                )
                values = SolverPrices(
                    belief, values.buy * factor[:, None], values.sell * factor[:, None]
                )
            self._prices = values
            self._last_belief = values.belief
        return self._prices

    def _quotes(
        self, observation: Observation, suit: Suit, buy: float, sell: float
    ) -> list[tuple[float, Action]]:
        view = observation.quote_view(suit)
        ceiling = observation.rules.max_quote_price
        anchor = self._tape[suit.order]
        # Price candidates span passive bargains and quotes near the trading range.
        # The fill proxy discounts quotes far from recent third-party executions.
        candidates: list[tuple[float, Action]] = []
        if view.bid_owner != self.agent_id:
            low = (view.bid or 0) + 1
            high = min(ceiling, observation.cash, (view.ask or ceiling + 1) - 1)
            for target in (low, round(anchor * 0.6), round(anchor), round(anchor + 2)):
                price = max(low, min(high, target))
                if price <= high and price < buy:
                    fill = min(1.0, (price / anchor) ** 1.5)
                    candidates.append(
                        (0.35 * self.quote_weight * fill * (buy - price), Bid(suit, price))
                    )
        if observation.hand[suit] and view.ask_owner != self.agent_id:
            low = (view.bid or 0) + 1
            high = min(ceiling, (view.ask or ceiling + 1) - 1)
            for target in (round(anchor), round(anchor + 2), round(1.8 * anchor), round(sell + 3)):
                price = max(low, min(high, target))
                if price <= high and price > sell:
                    fill = min(1.0, (anchor / price) ** 2)
                    candidates.append(
                        (0.35 * self.quote_weight * fill * (price - sell), Offer(suit, price))
                    )
        return candidates

    async def act(self, observation: Observation) -> Decision:
        """Select a legal take or resting quote across all suits."""
        values = self.prices(observation)
        candidates: list[tuple[float, Action]] = [(0.0, NoOp())]
        for suit in Suit:
            i = suit.order
            view = observation.quote_view(suit)
            if (
                view.ask is not None
                and view.ask_owner in self._seat
                and view.ask <= observation.cash
            ):
                col = self._seat[view.ask_owner] if len(self._seat) == 3 else _ALL
                candidates.append((values.buy[i, col] - view.ask, Buy(suit)))
            if view.bid is not None and view.bid_owner in self._seat and observation.hand[suit]:
                col = self._seat[view.bid_owner] if len(self._seat) == 3 else _ALL
                candidates.append((view.bid - values.sell[i, col], Sell(suit)))
            if self.quote_weight:
                candidates.extend(
                    self._quotes(observation, suit, values.buy[i, _ALL], values.sell[i, _ALL])
                )
        return Decision(
            action=max(candidates, key=lambda candidate: candidate[0])[1], belief=values.belief
        )
