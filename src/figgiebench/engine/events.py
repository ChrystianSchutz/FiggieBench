"""Append-only public event types emitted by the market.

Everything an agent is allowed to learn from the market arrives as a
:data:`PublicEvent`. Events are flat, immutable and serialise to a fixed record
schema so that ``events.parquet`` has a stable column set across benchmark runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, ClassVar, Literal, Protocol

from figgiebench.engine.actions import RejectionReason, Side
from figgiebench.engine.cards import Suit

__all__ = [
    "EVENT_RECORD_FIELDS",
    "ActionRejected",
    "EventType",
    "GameEnded",
    "GameStarted",
    "PublicEvent",
    "QuoteCancelled",
    "QuotePosted",
    "QuotesCleared",
    "Trade",
    "event_record",
]

type PlayerId = str


class EventType(StrEnum):
    """Discriminator for the :data:`PublicEvent` union."""

    GAME_STARTED = "game_started"
    QUOTE_POSTED = "quote_posted"
    QUOTE_CANCELLED = "quote_cancelled"
    QUOTES_CLEARED = "quotes_cleared"
    TRADE = "trade"
    ACTION_REJECTED = "action_rejected"
    GAME_ENDED = "game_ended"


class _EventBase(Protocol):
    """Structural contract shared by every event."""

    event_index: int
    sim_time_ms: int


@dataclass(frozen=True, slots=True)
class GameStarted:
    """The round opened. Carries no private information about the deck."""

    event_index: int
    sim_time_ms: int
    player_ids: tuple[PlayerId, ...]
    duration_ms: int
    type: ClassVar[Literal[EventType.GAME_STARTED]] = EventType.GAME_STARTED


@dataclass(frozen=True, slots=True)
class QuotePosted:
    """A new best bid or offer became live in one suit."""

    event_index: int
    sim_time_ms: int
    actor: PlayerId
    suit: Suit
    side: Side
    price: int
    type: ClassVar[Literal[EventType.QUOTE_POSTED]] = EventType.QUOTE_POSTED


@dataclass(frozen=True, slots=True)
class QuoteCancelled:
    """A live quote was withdrawn by its owner."""

    event_index: int
    sim_time_ms: int
    actor: PlayerId
    suit: Suit
    side: Side
    price: int
    type: ClassVar[Literal[EventType.QUOTE_CANCELLED]] = EventType.QUOTE_CANCELLED


@dataclass(frozen=True, slots=True)
class QuotesCleared:
    """Every quote in every suit was voided.

    Official Figgie clears the whole market after each trade; this event makes that
    rule observable to agents rather than implicit.
    """

    event_index: int
    sim_time_ms: int
    reason: Literal["trade"]
    type: ClassVar[Literal[EventType.QUOTES_CLEARED]] = EventType.QUOTES_CLEARED


@dataclass(frozen=True, slots=True)
class Trade:
    """One card changed hands.

    Attributes:
        aggressor: The player whose action caused the match.
        aggressor_side: ``BID`` if the aggressor bought, ``ASK`` if it sold.
    """

    event_index: int
    sim_time_ms: int
    suit: Suit
    price: int
    buyer: PlayerId
    seller: PlayerId
    aggressor: PlayerId
    aggressor_side: Side
    type: ClassVar[Literal[EventType.TRADE]] = EventType.TRADE


@dataclass(frozen=True, slots=True)
class ActionRejected:
    """An action failed validation.

    This event is *private*: it is delivered only to the actor, so that an agent can
    learn from its own mistakes without leaking behaviour to opponents.
    """

    event_index: int
    sim_time_ms: int
    actor: PlayerId
    reason: RejectionReason
    detail: str
    type: ClassVar[Literal[EventType.ACTION_REJECTED]] = EventType.ACTION_REJECTED


@dataclass(frozen=True, slots=True)
class GameEnded:
    """The round closed; settlement follows."""

    event_index: int
    sim_time_ms: int
    reason: Literal["time_expired", "decision_budget", "no_activity", "aborted"]
    type: ClassVar[Literal[EventType.GAME_ENDED]] = EventType.GAME_ENDED


type PublicEvent = (
    GameStarted | QuotePosted | QuoteCancelled | QuotesCleared | Trade | ActionRejected | GameEnded
)

EVENT_RECORD_FIELDS: tuple[str, ...] = (
    "event_index",
    "sim_time_ms",
    "event_type",
    "actor",
    "suit",
    "side",
    "price",
    "buyer",
    "seller",
    "aggressor",
    "reason",
    "detail",
)
"""Column order for the flat event record used in ``events.parquet``."""


def event_record(event: PublicEvent) -> dict[str, Any]:
    """Flatten an event into the stable record schema.

    Missing fields are ``None`` so that every event type produces the same columns.
    """
    record: dict[str, Any] = dict.fromkeys(EVENT_RECORD_FIELDS)
    record["event_index"] = event.event_index
    record["sim_time_ms"] = event.sim_time_ms
    record["event_type"] = event.type.value
    match event:
        case GameStarted():
            record["detail"] = ",".join(event.player_ids)
        case QuotePosted() | QuoteCancelled():
            record["actor"] = event.actor
            record["suit"] = event.suit.value
            record["side"] = event.side.value
            record["price"] = event.price
        case QuotesCleared():
            record["reason"] = event.reason
        case Trade():
            record["suit"] = event.suit.value
            record["price"] = event.price
            record["buyer"] = event.buyer
            record["seller"] = event.seller
            record["aggressor"] = event.aggressor
            record["side"] = event.aggressor_side.value
        case ActionRejected():
            record["actor"] = event.actor
            record["reason"] = event.reason.value
            record["detail"] = event.detail
        case GameEnded():
            record["reason"] = event.reason
    return record


def is_private(event: PublicEvent) -> bool:
    """Return ``True`` for events that must only be shown to their actor."""
    return isinstance(event, ActionRejected)
