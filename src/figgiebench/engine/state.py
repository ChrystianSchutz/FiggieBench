"""Game state, the private/public information boundary, and action execution.

Two record types matter here:

``GameState``
    The full, privileged state: deck composition, every hand, every account. It is
    never handed to an agent.

``Observation``
    The strictly public projection for one seat. Everything an agent can legally know
    is reachable from this object and nothing else. ``tests/unit/test_leakage.py``
    asserts that no privileged field can be reached from an observation.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final

from figgiebench.engine.actions import (
    Action,
    ActionKind,
    Bid,
    Buy,
    Cancel,
    NoOp,
    Offer,
    RejectionReason,
    Sell,
    Side,
    describe_action,
)
from figgiebench.engine.cards import (
    CARD_PAYOUT,
    DeckConfiguration,
    Suit,
    SuitCounts,
)
from figgiebench.engine.events import (
    ActionRejected,
    PublicEvent,
    QuoteCancelled,
    QuotePosted,
    QuotesCleared,
    Trade,
)
from figgiebench.engine.market import Market, Quote, SuitQuoteView

__all__ = [
    "OBSERVATION_SCHEMA_VERSION",
    "ExecutionOutcome",
    "GameRules",
    "GameState",
    "Observation",
    "PlayerStats",
]

type PlayerId = str

OBSERVATION_SCHEMA_VERSION: Final = "1.0"
"""Bump whenever the fields visible to an agent change (see docs/reproducibility.md)."""


@dataclass(frozen=True, slots=True)
class GameRules:
    """Economic and microstructure parameters of a round.

    Defaults reproduce official four-player Figgie. Non-default values put a run into
    a *structural variant* track and must not be mixed onto the canonical leaderboard.
    """

    num_players: int = 4
    starting_cash: int = 350
    ante: int = 50
    hand_size: int = 10
    card_payout: int = CARD_PAYOUT
    duration_ms: int = 240_000
    max_quote_price: int = 1_000
    allow_crossing_quotes: bool = True
    require_quote_improvement: bool = True

    def __post_init__(self) -> None:
        """Validate internal consistency of the rule set."""
        if self.num_players < 2:
            msg = "at least two players are required"
            raise ValueError(msg)
        if self.num_players * self.hand_size != 40:
            msg = (
                f"{self.num_players} players x {self.hand_size} cards must deal the "
                f"full 40-card deck"
            )
            raise ValueError(msg)
        if self.ante <= 0 or self.starting_cash < self.ante:
            msg = "ante must be positive and payable from starting cash"
            raise ValueError(msg)

    @property
    def pot(self) -> int:
        """Total chips anted into the pot."""
        return self.ante * self.num_players

    def majority_bonus(self, goal_size: int) -> int:
        """Pot remaining for the majority holder(s) after per-card payouts."""
        return self.pot - self.card_payout * goal_size


@dataclass(frozen=True, slots=True)
class ExecutionOutcome:
    """Result of submitting one action to the engine.

    Attributes:
        accepted: Whether the action changed market state (a ``NoOp`` is accepted).
        requested_action: Exactly what the agent asked for.
        normalized_action: What the engine executed. A crossing quote is normalised to
            the aggressive trade it produced; otherwise this equals the request.
        rejection: Machine-readable reason when ``accepted`` is ``False``.
        detail: Human-readable explanation, stored in the decision log.
        events: Events generated, in emission order.
        trade: The print, when the action crossed.
    """

    accepted: bool
    requested_action: Action
    normalized_action: Action
    rejection: RejectionReason | None = None
    detail: str = ""
    events: tuple[PublicEvent, ...] = ()
    trade: Trade | None = None


@dataclass(slots=True)
class PlayerStats:
    """Per-player execution and behaviour counters used by the evaluation layer."""

    cash_spent: int = 0
    cash_received: int = 0
    cards_bought: SuitCounts = field(default_factory=SuitCounts)
    cards_sold: SuitCounts = field(default_factory=SuitCounts)
    quotes_posted: int = 0
    quotes_cancelled: int = 0
    trades_as_aggressor: int = 0
    trades_as_passive: int = 0
    actions_requested: Counter[str] = field(default_factory=Counter)
    rejections: Counter[str] = field(default_factory=Counter)

    @property
    def actions_total(self) -> int:
        """Number of actions submitted to the engine."""
        return sum(self.actions_requested.values())

    @property
    def rejections_total(self) -> int:
        """Number of rejected actions."""
        return sum(self.rejections.values())

    @property
    def illegal_action_rate(self) -> float:
        """Share of submitted actions the engine refused."""
        total = self.actions_total
        return self.rejections_total / total if total else 0.0

    def as_dict(self) -> dict[str, object]:
        """JSON-friendly rendering for the decision/game logs."""
        return {
            "cash_spent": self.cash_spent,
            "cash_received": self.cash_received,
            "cards_bought": self.cards_bought.as_dict(),
            "cards_sold": self.cards_sold.as_dict(),
            "quotes_posted": self.quotes_posted,
            "quotes_cancelled": self.quotes_cancelled,
            "trades_as_aggressor": self.trades_as_aggressor,
            "trades_as_passive": self.trades_as_passive,
            "actions_requested": dict(self.actions_requested),
            "rejections": dict(self.rejections),
            "illegal_action_rate": self.illegal_action_rate,
        }


@dataclass(frozen=True, slots=True)
class Observation:
    """Everything one seat may legally see at one decision point.

    Contains no opponent inventory, no deck composition and no goal suit. Fields are
    plain values so the object can be hashed for prompt-cache keys.

    ``card_counts`` holds how many cards each seat is holding. That is public
    information -- every seat starts with ten and every trade prints -- but deriving it
    requires perfect recall of the tape, so the engine supplies it directly rather than
    rewarding agents for bookkeeping. Suit composition of other hands stays hidden.
    """

    schema_version: str
    game_id: str
    player_id: PlayerId
    seat: int
    player_ids: tuple[PlayerId, ...]
    hand: SuitCounts
    cash: int
    card_counts: Mapping[PlayerId, int]
    market: tuple[SuitQuoteView, ...]
    own_quotes: Mapping[str, Mapping[str, int]]
    recent_events: tuple[PublicEvent, ...]
    sim_time_ms: int
    duration_ms: int
    decision_index: int
    decisions_remaining: int | None
    rules: GameRules
    last_rejection: ActionRejected | None = None

    @property
    def time_remaining_ms(self) -> int:
        """Simulated milliseconds left in the round (never negative)."""
        return max(0, self.duration_ms - self.sim_time_ms)

    @property
    def elapsed_fraction(self) -> float:
        """Fraction of the round already played, in ``[0, 1]``."""
        if self.duration_ms <= 0:
            return 1.0
        return min(1.0, self.sim_time_ms / self.duration_ms)

    def quote_view(self, suit: Suit) -> SuitQuoteView:
        """Market view for one suit."""
        return self.market[suit.order]

    @property
    def opponents(self) -> tuple[PlayerId, ...]:
        """The other seats, in table order."""
        return tuple(p for p in self.player_ids if p != self.player_id)


@dataclass(slots=True)
class GameState:
    """Privileged state for one round. Never expose this to an agent."""

    game_id: str
    rules: GameRules
    deck: DeckConfiguration
    player_ids: tuple[PlayerId, ...]
    hands: dict[PlayerId, SuitCounts]
    cash: dict[PlayerId, int]
    initial_hands: dict[PlayerId, SuitCounts]
    market: Market = field(default_factory=Market)
    events: list[PublicEvent] = field(default_factory=list)
    stats: dict[PlayerId, PlayerStats] = field(default_factory=dict)
    sim_time_ms: int = 0
    event_index: int = 0
    decision_index: int = 0
    last_rejection: dict[PlayerId, ActionRejected] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Initialise per-player counters for any seat that lacks them."""
        for player_id in self.player_ids:
            self.stats.setdefault(player_id, PlayerStats())

    # ------------------------------------------------------------------ views

    def seat_of(self, player_id: PlayerId) -> int:
        """Zero-based seat index of ``player_id``."""
        return self.player_ids.index(player_id)

    def public_events(self) -> list[PublicEvent]:
        """The event log with private events removed."""
        return [e for e in self.events if not isinstance(e, ActionRejected)]

    def observe(
        self,
        player_id: PlayerId,
        *,
        sim_time_ms: int | None = None,
        recent_events_window: int = 20,
        decisions_remaining: int | None = None,
    ) -> Observation:
        """Project the state down to what ``player_id`` may see."""
        now = self.sim_time_ms if sim_time_ms is None else sim_time_ms
        visible = [
            event
            for event in self.events
            if not isinstance(event, ActionRejected) or event.actor == player_id
        ]
        return Observation(
            schema_version=OBSERVATION_SCHEMA_VERSION,
            game_id=self.game_id,
            player_id=player_id,
            seat=self.seat_of(player_id),
            player_ids=self.player_ids,
            hand=self.hands[player_id],
            cash=self.cash[player_id],
            card_counts={pid: self.hands[pid].total for pid in self.player_ids},
            market=self.market.snapshot(),
            own_quotes=self.market.live_quotes(player_id),
            recent_events=tuple(visible[-recent_events_window:]),
            sim_time_ms=now,
            duration_ms=self.rules.duration_ms,
            decision_index=self.decision_index,
            decisions_remaining=decisions_remaining,
            rules=self.rules,
            last_rejection=self.last_rejection.get(player_id),
        )

    # ------------------------------------------------------------- execution

    def apply_action(
        self,
        actor: PlayerId,
        action: Action,
        *,
        sim_time_ms: int,
    ) -> ExecutionOutcome:
        """Validate and execute one action.

        The engine never repairs an illegal request into a legal one: a rejected
        action leaves the market untouched and produces an :class:`ActionRejected`
        event that only ``actor`` can see.
        """
        self.sim_time_ms = max(self.sim_time_ms, sim_time_ms)
        self.stats[actor].actions_requested[action.kind.value] += 1
        match action:
            case Bid():
                return self._apply_bid(actor, action)
            case Offer():
                return self._apply_offer(actor, action)
            case Buy():
                return self._apply_buy(actor, action)
            case Sell():
                return self._apply_sell(actor, action)
            case Cancel():
                return self._apply_cancel(actor, action)
            case NoOp():
                return ExecutionOutcome(True, action, action)

    # --------------------------------------------------------------- helpers

    def _next_index(self) -> int:
        index = self.event_index
        self.event_index += 1
        return index

    def _emit(self, event: PublicEvent) -> PublicEvent:
        self.events.append(event)
        return event

    def _reject(
        self,
        actor: PlayerId,
        action: Action,
        reason: RejectionReason,
        detail: str,
    ) -> ExecutionOutcome:
        event = ActionRejected(
            event_index=self._next_index(),
            sim_time_ms=self.sim_time_ms,
            actor=actor,
            reason=reason,
            detail=detail,
        )
        self._emit(event)
        self.last_rejection[actor] = event
        self.stats[actor].rejections[reason.value] += 1
        return ExecutionOutcome(
            accepted=False,
            requested_action=action,
            normalized_action=NoOp(),
            rejection=reason,
            detail=detail,
            events=(event,),
        )

    def _price_guard(self, actor: PlayerId, action: Bid | Offer) -> ExecutionOutcome | None:
        if action.price <= 0:
            return self._reject(
                actor, action, RejectionReason.NON_POSITIVE_PRICE, f"price={action.price}"
            )
        if action.price > self.rules.max_quote_price:
            return self._reject(
                actor,
                action,
                RejectionReason.PRICE_ABOVE_MAX,
                f"price={action.price} exceeds max_quote_price={self.rules.max_quote_price}",
            )
        return None

    def _post_quote(
        self, actor: PlayerId, suit: Suit, side: Side, price: int, action: Action
    ) -> ExecutionOutcome:
        quote = Quote(
            owner=actor,
            price=price,
            sim_time_ms=self.sim_time_ms,
            event_index=self.event_index,
        )
        self.market.book(suit).set_quote(side, quote)
        event = QuotePosted(
            event_index=self._next_index(),
            sim_time_ms=self.sim_time_ms,
            actor=actor,
            suit=suit,
            side=side,
            price=price,
        )
        self._emit(event)
        self.stats[actor].quotes_posted += 1
        return ExecutionOutcome(True, action, action, events=(event,))

    def _execute_trade(
        self,
        *,
        suit: Suit,
        price: int,
        buyer: PlayerId,
        seller: PlayerId,
        aggressor: PlayerId,
        aggressor_side: Side,
        requested: Action,
        normalized: Action,
    ) -> ExecutionOutcome:
        """Settle a print, then void every quote as official Figgie requires."""
        self.cash[buyer] -= price
        self.cash[seller] += price
        self.hands[buyer] = self.hands[buyer].with_delta(suit, 1)
        self.hands[seller] = self.hands[seller].with_delta(suit, -1)

        buyer_stats, seller_stats = self.stats[buyer], self.stats[seller]
        buyer_stats.cash_spent += price
        buyer_stats.cards_bought = buyer_stats.cards_bought.with_delta(suit, 1)
        seller_stats.cash_received += price
        seller_stats.cards_sold = seller_stats.cards_sold.with_delta(suit, 1)
        for player_id in (buyer, seller):
            if player_id == aggressor:
                self.stats[player_id].trades_as_aggressor += 1
            else:
                self.stats[player_id].trades_as_passive += 1

        trade = Trade(
            event_index=self._next_index(),
            sim_time_ms=self.sim_time_ms,
            suit=suit,
            price=price,
            buyer=buyer,
            seller=seller,
            aggressor=aggressor,
            aggressor_side=aggressor_side,
        )
        self._emit(trade)
        self.market.record_trade(suit, price)

        self.market.clear_all_quotes()
        cleared = QuotesCleared(
            event_index=self._next_index(),
            sim_time_ms=self.sim_time_ms,
            reason="trade",
        )
        self._emit(cleared)
        return ExecutionOutcome(
            accepted=True,
            requested_action=requested,
            normalized_action=normalized,
            events=(trade, cleared),
            trade=trade,
        )

    # ----------------------------------------------------------- action kinds

    def _apply_bid(self, actor: PlayerId, action: Bid) -> ExecutionOutcome:
        guard = self._price_guard(actor, action)
        if guard is not None:
            return guard
        if action.price > self.cash[actor]:
            return self._reject(
                actor,
                action,
                RejectionReason.PRICE_ABOVE_CASH,
                f"price={action.price} exceeds cash={self.cash[actor]}",
            )

        ask = self.market.best_ask(action.suit)
        if ask is not None and action.price >= ask.price:
            if ask.owner == actor:
                return self._reject(
                    actor,
                    action,
                    RejectionReason.SELF_TRADE,
                    f"bid {action.price} would lift own offer at {ask.price}",
                )
            if not self.rules.allow_crossing_quotes:
                return self._reject(
                    actor,
                    action,
                    RejectionReason.NOT_AN_IMPROVEMENT,
                    f"bid {action.price} crosses the offer at {ask.price}",
                )
            if self.hands[ask.owner][action.suit] < 1:
                return self._reject(
                    actor,
                    action,
                    RejectionReason.NO_INVENTORY,
                    f"resting offer owner {ask.owner} no longer holds {action.suit.value}",
                )
            return self._execute_trade(
                suit=action.suit,
                price=ask.price,
                buyer=actor,
                seller=ask.owner,
                aggressor=actor,
                aggressor_side=Side.BID,
                requested=action,
                normalized=Buy(action.suit),
            )

        bid = self.market.best_bid(action.suit)
        if self.rules.require_quote_improvement and bid is not None and action.price <= bid.price:
            return self._reject(
                actor,
                action,
                RejectionReason.NOT_AN_IMPROVEMENT,
                f"bid {action.price} does not improve the live bid of {bid.price}",
            )
        return self._post_quote(actor, action.suit, Side.BID, action.price, action)

    def _apply_offer(self, actor: PlayerId, action: Offer) -> ExecutionOutcome:
        guard = self._price_guard(actor, action)
        if guard is not None:
            return guard
        if self.hands[actor][action.suit] < 1:
            return self._reject(
                actor,
                action,
                RejectionReason.NO_INVENTORY,
                f"holds no {action.suit.value}",
            )

        bid = self.market.best_bid(action.suit)
        if bid is not None and action.price <= bid.price:
            if bid.owner == actor:
                return self._reject(
                    actor,
                    action,
                    RejectionReason.SELF_TRADE,
                    f"offer {action.price} would hit own bid at {bid.price}",
                )
            if not self.rules.allow_crossing_quotes:
                return self._reject(
                    actor,
                    action,
                    RejectionReason.NOT_AN_IMPROVEMENT,
                    f"offer {action.price} crosses the bid at {bid.price}",
                )
            if self.cash[bid.owner] < bid.price:
                return self._reject(
                    actor,
                    action,
                    RejectionReason.INSUFFICIENT_CASH,
                    f"resting bidder {bid.owner} cannot pay {bid.price}",
                )
            return self._execute_trade(
                suit=action.suit,
                price=bid.price,
                buyer=bid.owner,
                seller=actor,
                aggressor=actor,
                aggressor_side=Side.ASK,
                requested=action,
                normalized=Sell(action.suit),
            )

        ask = self.market.best_ask(action.suit)
        if self.rules.require_quote_improvement and ask is not None and action.price >= ask.price:
            return self._reject(
                actor,
                action,
                RejectionReason.NOT_AN_IMPROVEMENT,
                f"offer {action.price} does not improve the live offer of {ask.price}",
            )
        return self._post_quote(actor, action.suit, Side.ASK, action.price, action)

    def _apply_buy(self, actor: PlayerId, action: Buy) -> ExecutionOutcome:
        ask = self.market.best_ask(action.suit)
        if ask is None:
            return self._reject(
                actor, action, RejectionReason.NO_RESTING_OFFER, f"no offer in {action.suit.value}"
            )
        if ask.owner == actor:
            return self._reject(actor, action, RejectionReason.SELF_TRADE, "cannot lift own offer")
        if self.cash[actor] < ask.price:
            return self._reject(
                actor,
                action,
                RejectionReason.INSUFFICIENT_CASH,
                f"offer={ask.price} exceeds cash={self.cash[actor]}",
            )
        if self.hands[ask.owner][action.suit] < 1:
            return self._reject(
                actor,
                action,
                RejectionReason.NO_INVENTORY,
                f"offer owner {ask.owner} no longer holds {action.suit.value}",
            )
        return self._execute_trade(
            suit=action.suit,
            price=ask.price,
            buyer=actor,
            seller=ask.owner,
            aggressor=actor,
            aggressor_side=Side.BID,
            requested=action,
            normalized=action,
        )

    def _apply_sell(self, actor: PlayerId, action: Sell) -> ExecutionOutcome:
        bid = self.market.best_bid(action.suit)
        if bid is None:
            return self._reject(
                actor, action, RejectionReason.NO_RESTING_BID, f"no bid in {action.suit.value}"
            )
        if bid.owner == actor:
            return self._reject(actor, action, RejectionReason.SELF_TRADE, "cannot hit own bid")
        if self.hands[actor][action.suit] < 1:
            return self._reject(
                actor, action, RejectionReason.NO_INVENTORY, f"holds no {action.suit.value}"
            )
        if self.cash[bid.owner] < bid.price:
            return self._reject(
                actor,
                action,
                RejectionReason.INSUFFICIENT_CASH,
                f"resting bidder {bid.owner} cannot pay {bid.price}",
            )
        return self._execute_trade(
            suit=action.suit,
            price=bid.price,
            buyer=bid.owner,
            seller=actor,
            aggressor=actor,
            aggressor_side=Side.ASK,
            requested=action,
            normalized=action,
        )

    def _apply_cancel(self, actor: PlayerId, action: Cancel) -> ExecutionOutcome:
        removed = self.market.cancel_owned(actor, suit=action.suit, side=action.side)
        if not removed:
            return self._reject(
                actor,
                action,
                RejectionReason.NOTHING_TO_CANCEL,
                describe_action(action),
            )
        events: list[PublicEvent] = []
        for suit, side, price in removed:
            event = QuoteCancelled(
                event_index=self._next_index(),
                sim_time_ms=self.sim_time_ms,
                actor=actor,
                suit=suit,
                side=side,
                price=price,
            )
            self._emit(event)
            events.append(event)
        self.stats[actor].quotes_cancelled += len(removed)
        return ExecutionOutcome(True, action, action, events=tuple(events))

    # ------------------------------------------------------------ invariants

    def total_cards(self) -> int:
        """Cards held across all seats; must always equal 40."""
        return sum(hand.total for hand in self.hands.values())

    def total_cash(self) -> int:
        """Chips held across all seats; changes only through the ante and settlement."""
        return sum(self.cash.values())

    def suit_totals(self) -> SuitCounts:
        """Cards per suit across all seats; must always equal the deck composition."""
        total = SuitCounts()
        for hand in self.hands.values():
            total = total + hand
        return total


def action_kind_names() -> Sequence[str]:
    """All action kind names, for stable log columns."""
    return [kind.value for kind in ActionKind]
