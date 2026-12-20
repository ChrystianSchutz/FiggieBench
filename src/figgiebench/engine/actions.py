"""The action vocabulary agents use to interact with the Figgie market.

Actions are *requests*. The engine validates every request against cash, inventory
and quote-improvement rules, and records the request, the outcome, and (when it
fails) a machine-readable rejection reason. Illegal requests are never silently
rewritten into legal ones -- see :mod:`figgiebench.engine.state`.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import ClassVar, Literal

from figgiebench.engine.cards import Suit

__all__ = [
    "Action",
    "ActionKind",
    "Bid",
    "Buy",
    "Cancel",
    "NoOp",
    "Offer",
    "RejectionReason",
    "Sell",
    "Side",
    "describe_action",
]


class Side(StrEnum):
    """Which side of a suit's market a quote sits on."""

    BID = "bid"
    ASK = "ask"


class ActionKind(StrEnum):
    """Discriminator for the :data:`Action` union."""

    BID = "bid"
    OFFER = "offer"
    BUY = "buy"
    SELL = "sell"
    CANCEL = "cancel"
    NOOP = "noop"


class RejectionReason(StrEnum):
    """Why the engine refused to execute a requested action.

    These values are part of the public benchmark schema: the illegal-action rate on
    the leaderboard is computed by grouping decisions on this field.
    """

    NON_POSITIVE_PRICE = "non_positive_price"
    """Quoted price was zero or negative."""

    PRICE_ABOVE_CASH = "price_above_cash"
    """The bidder could not pay the price it quoted."""

    NO_INVENTORY = "no_inventory"
    """The seller held no card of the quoted suit."""

    NOT_AN_IMPROVEMENT = "not_an_improvement"
    """A resting quote on the same side was already at least as good."""

    NO_RESTING_OFFER = "no_resting_offer"
    """``Buy`` was requested but no offer was resting in that suit."""

    NO_RESTING_BID = "no_resting_bid"
    """``Sell`` was requested but no bid was resting in that suit."""

    SELF_TRADE = "self_trade"
    """The actor tried to trade against its own resting quote."""

    INSUFFICIENT_CASH = "insufficient_cash"
    """The taker could not pay the resting offer."""

    NOTHING_TO_CANCEL = "nothing_to_cancel"
    """``Cancel`` was requested but the actor had no live quotes."""

    MALFORMED_ACTION = "malformed_action"
    """The agent produced something that could not be parsed into an action."""

    AGENT_ERROR = "agent_error"
    """The agent raised, timed out, or otherwise failed to produce a decision."""

    PRICE_ABOVE_MAX = "price_above_max"
    """Price exceeded the configured sanity ceiling (feedback-loop guard)."""


@dataclass(frozen=True, slots=True)
class Bid:
    """Post a one-card buy quote in ``suit`` at ``price``.

    Must strictly improve any resting bid. If it crosses the resting offer the trade
    executes immediately at the resting offer's price.
    """

    suit: Suit
    price: int
    kind: ClassVar[Literal[ActionKind.BID]] = ActionKind.BID


@dataclass(frozen=True, slots=True)
class Offer:
    """Post a one-card sell quote in ``suit`` at ``price``.

    Must strictly improve (undercut) any resting offer. If it crosses the resting bid
    the trade executes immediately at the resting bid's price.
    """

    suit: Suit
    price: int
    kind: ClassVar[Literal[ActionKind.OFFER]] = ActionKind.OFFER


@dataclass(frozen=True, slots=True)
class Buy:
    """Lift the resting offer in ``suit`` at its quoted price."""

    suit: Suit
    kind: ClassVar[Literal[ActionKind.BUY]] = ActionKind.BUY


@dataclass(frozen=True, slots=True)
class Sell:
    """Hit the resting bid in ``suit`` at its quoted price."""

    suit: Suit
    kind: ClassVar[Literal[ActionKind.SELL]] = ActionKind.SELL


@dataclass(frozen=True, slots=True)
class Cancel:
    """Withdraw the actor's own live quotes.

    Attributes:
        suit: Restrict the cancellation to one suit; ``None`` cancels every suit.
        side: Restrict the cancellation to one side; ``None`` cancels both.
    """

    suit: Suit | None = None
    side: Side | None = None
    kind: ClassVar[Literal[ActionKind.CANCEL]] = ActionKind.CANCEL


@dataclass(frozen=True, slots=True)
class NoOp:
    """Do nothing this turn. Always legal."""

    kind: ClassVar[Literal[ActionKind.NOOP]] = ActionKind.NOOP


type Action = Bid | Offer | Buy | Sell | Cancel | NoOp
"""Every request an agent may submit to the engine."""


def describe_action(action: Action) -> str:
    """Render an action as a short, stable string for logs and prompts."""
    match action:
        case Bid(suit=suit, price=price):
            return f"bid {price} for {suit.value}"
        case Offer(suit=suit, price=price):
            return f"offer {suit.value} at {price}"
        case Buy(suit=suit):
            return f"buy {suit.value}"
        case Sell(suit=suit):
            return f"sell {suit.value}"
        case Cancel(suit=suit, side=side):
            scope = "all suits" if suit is None else suit.value
            sides = "both sides" if side is None else side.value
            return f"cancel {sides} in {scope}"
        case NoOp():
            return "pass"
