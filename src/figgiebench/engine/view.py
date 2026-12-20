"""Compact, model-facing renderings of an observation.

Sending the raw event history to a model on every decision is expensive and, worse,
makes token usage depend on how busy the market happened to be -- so two models would
receive different effective context lengths for reasons unrelated to their skill. The
benchmark therefore serialises a bounded, structured summary, defined once here and
shared by the LLM harness and the observation digest.
"""

from __future__ import annotations

from typing import Any, Final

from figgiebench.engine.cards import Suit
from figgiebench.engine.events import (
    ActionRejected,
    GameEnded,
    GameStarted,
    PublicEvent,
    QuoteCancelled,
    QuotePosted,
    QuotesCleared,
    Trade,
)
from figgiebench.engine.state import Observation
from figgiebench.telemetry.hashing import sha256_of

__all__ = ["PHASES", "observation_digest", "observation_payload", "phase_of", "render_event"]

PHASES: Final = ("opening", "early", "middle", "late", "closing")
"""Coarse round phases, cut at 10%/35%/65%/90% of elapsed time."""

_PHASE_CUTS: Final = (0.10, 0.35, 0.65, 0.90)


def phase_of(elapsed_fraction: float) -> str:
    """Bucket elapsed time into a coarse phase label."""
    for label, cut in zip(PHASES, _PHASE_CUTS, strict=False):
        if elapsed_fraction < cut:
            return label
    return PHASES[-1]


def render_event(event: PublicEvent, viewer: str | None = None) -> str:
    """Render one event as a short line, with the viewer's own id shown as ``you``."""

    def name(player: str) -> str:
        return "you" if player == viewer else player

    stamp = f"t={event.sim_time_ms / 1000:.1f}s"
    match event:
        case GameStarted():
            return f"{stamp} round started"
        case QuotePosted():
            verb = "bids" if event.side.value == "bid" else "offers"
            return f"{stamp} {name(event.actor)} {verb} {event.price} {event.suit.value}"
        case QuoteCancelled():
            return f"{stamp} {name(event.actor)} cancels {event.side.value} {event.suit.value}"
        case QuotesCleared():
            return f"{stamp} all quotes cleared"
        case Trade():
            return (
                f"{stamp} TRADE {event.suit.value} at {event.price}: "
                f"{name(event.buyer)} bought from {name(event.seller)}"
            )
        case ActionRejected():
            return f"{stamp} your action was rejected ({event.reason.value}: {event.detail})"
        case GameEnded():
            return f"{stamp} round ended ({event.reason})"


def observation_payload(
    observation: Observation, *, event_limit: int | None = None
) -> dict[str, Any]:
    """Structured, bounded summary of what one seat can see.

    The output is deliberately small and of near-constant size: four market rows, the
    agent's own hand and cash, public card counts, and a capped event tail.
    """
    events = observation.recent_events
    if event_limit is not None:
        events = events[-event_limit:]

    market: dict[str, dict[str, Any]] = {}
    for suit in Suit:
        view = observation.quote_view(suit)
        market[suit.value] = {
            "bid": view.bid,
            "bid_by": _viewer_name(view.bid_owner, observation.player_id),
            "ask": view.ask,
            "ask_by": _viewer_name(view.ask_owner, observation.player_id),
            "last_trade": view.last_trade_price,
            "trades": view.trade_count,
        }

    payload: dict[str, Any] = {
        "schema": observation.schema_version,
        "you": observation.player_id,
        "seat": observation.seat,
        "players": list(observation.player_ids),
        "phase": phase_of(observation.elapsed_fraction),
        "elapsed_pct": round(100 * observation.elapsed_fraction),
        "time_remaining_s": round(observation.time_remaining_ms / 1000, 1),
        "decisions_remaining": observation.decisions_remaining,
        "cash": observation.cash,
        "hand": observation.hand.as_dict(),
        "hand_size": observation.hand.total,
        "cards_held_by_player": dict(observation.card_counts),
        "market": market,
        "your_live_quotes": {suit: dict(sides) for suit, sides in observation.own_quotes.items()},
        "recent_events": [render_event(event, observation.player_id) for event in events],
    }
    if observation.last_rejection is not None:
        payload["last_rejected_action"] = {
            "reason": observation.last_rejection.reason.value,
            "detail": observation.last_rejection.detail,
        }
    return payload


def observation_digest(observation: Observation) -> str:
    """Stable hash of an observation, recorded with every decision.

    Used to prove that a replay fed the agent the same information, and as the cache
    key for deterministic-replay model calls.
    """
    return sha256_of(observation_payload(observation))


def _viewer_name(player: str | None, viewer: str) -> str | None:
    """Replace the viewer's own id with ``you``."""
    if player is None:
        return None
    return "you" if player == viewer else player
