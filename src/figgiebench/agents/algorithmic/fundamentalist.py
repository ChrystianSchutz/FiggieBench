"""Bayesian fundamentalist: the baseline the benchmark is measured against.

The agent maintains an exact posterior over the twelve deck configurations, updates it
from its own hand and from cards revealed by order flow, and converts that posterior
into separate buy and sell values that account for the nonlinear majority bonus.

It is the reference point for the benchmark's central claim. "A frontier model made
money in Figgie" is uninteresting; "a frontier model beat an explicit Bayesian agent
that prices the majority option correctly" is not. If the LLM harness cannot clear
this bar, that is the result.

Two valuation models are selectable. ``reference`` computes the majority bonus exactly
under the exchangeable opponent model and has no free parameters. ``paper`` reproduces
the geometric heuristic of DiSilvio et al. (2021) so the published prior-art comparison
is against their agent rather than a stronger reimagining of it.
"""

from __future__ import annotations

from typing import ClassVar, Literal

from figgiebench.agents.algorithmic.ev_trader import ExpectedValues, ExpectedValueTrader
from figgiebench.agents.base import Decision
from figgiebench.agents.registry import register_agent
from figgiebench.engine.actions import Action, Cancel, Side
from figgiebench.engine.cards import Suit
from figgiebench.engine.config import GameContext
from figgiebench.engine.events import PublicEvent, Trade
from figgiebench.engine.state import Observation
from figgiebench.inference.belief import BeliefState, DeckPosterior
from figgiebench.inference.posterior import CardCounter
from figgiebench.inference.valuation import (
    PaperValuation,
    ReferenceValuation,
    ValuationModel,
    Valuations,
)

__all__ = ["FundamentalistAgent"]

ValuationChoice = Literal["reference", "paper"]


@register_agent("fundamentalist")
class FundamentalistAgent(ExpectedValueTrader):
    """Posterior-driven trader with asymmetric buy and sell values.

    Attributes:
        valuation: Which valuation model to use.
        paper_ratio: Growth factor for the ``paper`` valuation.
        suit_choice: ``uniform`` reproduces the paper's random asset selection;
            ``best_edge`` acts in the suit where its values differ most from the
            market, which trades more decisively at the cost of comparability.
        cancel_stale_quotes: Withdraw the agent's own quotes once they disagree with
            its current values, reproducing the lazy deletion of the paper's
            Algorithm 4.
    """

    kind: ClassVar[str] = "fundamentalist"

    def __init__(
        self,
        agent_id: str,
        *,
        valuation: ValuationChoice = "reference",
        paper_ratio: float = 2.0,
        suit_choice: Literal["uniform", "best_edge"] = "uniform",
        cancel_stale_quotes: bool = True,
        aggression: float = 1.0,
    ) -> None:
        super().__init__(agent_id, aggression=aggression)
        if valuation not in ("reference", "paper"):
            msg = f"unknown valuation {valuation!r}"
            raise ValueError(msg)
        self.valuation = valuation
        self.paper_ratio = paper_ratio
        self.suit_choice = suit_choice
        self.cancel_stale_quotes = cancel_stale_quotes
        self._model: ValuationModel = (
            PaperValuation(ratio=paper_ratio) if valuation == "paper" else ReferenceValuation()
        )
        self._counter: CardCounter | None = None
        self._posterior: DeckPosterior = DeckPosterior.uniform()
        self._posterior_version = 0
        self._dirty = True
        self._cached: Valuations | None = None
        self._cache_key: tuple[object, ...] | None = None

    async def reset(self, context: GameContext) -> None:
        """Seed the card counter with the dealt hand."""
        await super().reset(context)
        self._counter = CardCounter.create(
            context.player_id, context.player_ids, context.initial_hand
        )
        self._posterior = self._counter.posterior()
        self._posterior_version += 1
        self._dirty = False
        self._cached = None
        self._cache_key = None

    async def observe(self, event: PublicEvent) -> None:
        """Count cards revealed by prints."""
        if isinstance(event, Trade) and self._counter is not None:
            self._counter.record_trade(event.buyer, event.seller, event.suit)
            self._dirty = True

    @property
    def posterior(self) -> DeckPosterior:
        """Current posterior over deck configurations."""
        if self._dirty and self._counter is not None:
            self._posterior = self._counter.posterior()
            self._posterior_version += 1
            self._dirty = False
        return self._posterior

    async def belief(self) -> BeliefState | None:
        """Goal-suit distribution implied by the posterior."""
        return self.posterior.goal_probabilities()

    def current_belief(self) -> BeliefState | None:
        """Belief attached to each decision, for the calibration metrics."""
        return self.posterior.goal_probabilities()

    def valuations(self, observation: Observation) -> Valuations:
        """Per-suit buy and sell values at the current inventory."""
        opponent_sizes = tuple(
            count
            for player_id, count in observation.card_counts.items()
            if player_id != observation.player_id
        )
        posterior = self.posterior
        key = (self._posterior_version, observation.hand.as_tuple(), opponent_sizes)
        if self._cached is None or self._cache_key != key:
            self._cached = self._model.evaluate(
                posterior,
                observation.hand,
                rules=observation.rules,
                opponent_hand_sizes=opponent_sizes,
            )
            self._cache_key = key
        return self._cached

    def expected_values(self, observation: Observation, suit: Suit) -> ExpectedValues:
        """Buy and sell values for one suit."""
        valuation = self.valuations(observation)[suit]
        return ExpectedValues(buy=valuation.ev_buy, sell=valuation.ev_sell)

    def choose_suit(self, observation: Observation) -> Suit:
        """Select the suit to act in, per :attr:`suit_choice`."""
        if self.suit_choice == "uniform":
            return super().choose_suit(observation)
        valuations = self.valuations(observation)
        return max(Suit, key=lambda suit: (valuations[suit].ev_buy, -suit.order))

    async def act(self, observation: Observation) -> Decision:
        """Withdraw stale quotes first, then trade on expected value."""
        stale = self._stale_quote(observation) if self.cancel_stale_quotes else None
        if stale is not None:
            return Decision(action=stale, belief=self.current_belief())
        decision = await super().act(observation)
        valuations = self.valuations(observation)
        return Decision(
            action=decision.action,
            belief=decision.belief,
            metadata={"valuations": valuations.as_dict()},
        )

    def _stale_quote(self, observation: Observation) -> Action | None:
        """Find a live quote that the agent's own values no longer support."""
        valuations = self.valuations(observation)
        for suit_name, sides in observation.own_quotes.items():
            suit = Suit(suit_name)
            valuation = valuations[suit]
            bid = sides.get(Side.BID.value)
            if bid is not None and bid > valuation.ev_buy:
                return Cancel(suit=suit, side=Side.BID)
            ask = sides.get(Side.ASK.value)
            if ask is not None and ask < valuation.ev_sell:
                return Cancel(suit=suit, side=Side.ASK)
        return None

    def params(self) -> dict[str, object]:
        """Configuration recorded in the run manifest."""
        return {
            "valuation": self.valuation,
            "paper_ratio": self.paper_ratio,
            "suit_choice": self.suit_choice,
            "cancel_stale_quotes": self.cancel_stale_quotes,
            "aggression": self.aggression,
        }
