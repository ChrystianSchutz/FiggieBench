"""Stable serialisation of engine values.

Replay is a hard requirement of the benchmark: a stored game log must reproduce final
balances exactly without calling a model again. That only works if actions round-trip
losslessly, so encoding lives here rather than being improvised at each call site.
"""

from __future__ import annotations

from typing import Any

from figgiebench.engine.actions import (
    Action,
    ActionKind,
    Bid,
    Buy,
    Cancel,
    NoOp,
    Offer,
    Sell,
    Side,
)
from figgiebench.engine.cards import Suit

__all__ = ["action_from_dict", "action_to_dict"]


def action_to_dict(action: Action) -> dict[str, Any]:
    """Encode an action as a JSON-safe mapping."""
    payload: dict[str, Any] = {"type": action.kind.value}
    match action:
        case Bid(suit=suit, price=price) | Offer(suit=suit, price=price):
            payload["suit"] = suit.value
            payload["price"] = price
        case Buy(suit=suit) | Sell(suit=suit):
            payload["suit"] = suit.value
        case Cancel(suit=suit, side=side):
            payload["suit"] = suit.value if suit is not None else None
            payload["side"] = side.value if side is not None else None
        case NoOp():
            pass
    return payload


def action_from_dict(payload: dict[str, Any]) -> Action:
    """Decode an action produced by :func:`action_to_dict`.

    Raises:
        ValueError: If the payload names an unknown action, suit or side, or omits a
            field the action requires.
    """
    try:
        kind = ActionKind(payload["type"])
    except (KeyError, ValueError) as exc:
        msg = f"cannot decode action {payload!r}"
        raise ValueError(msg) from exc

    match kind:
        case ActionKind.NOOP:
            return NoOp()
        case ActionKind.CANCEL:
            raw_suit = payload.get("suit")
            raw_side = payload.get("side")
            return Cancel(
                suit=Suit(raw_suit) if raw_suit else None,
                side=Side(raw_side) if raw_side else None,
            )
        case ActionKind.BUY:
            return Buy(suit=Suit(_require(payload, "suit")))
        case ActionKind.SELL:
            return Sell(suit=Suit(_require(payload, "suit")))
        case ActionKind.BID:
            return Bid(suit=Suit(_require(payload, "suit")), price=int(_require(payload, "price")))
        case ActionKind.OFFER:
            return Offer(
                suit=Suit(_require(payload, "suit")), price=int(_require(payload, "price"))
            )


def _require(payload: dict[str, Any], key: str) -> Any:  # noqa: ANN401
    """Fetch a required field.

    Raises:
        ValueError: If the field is absent or null.
    """
    value = payload.get(key)
    if value is None:
        msg = f"action payload {payload!r} is missing required field {key!r}"
        raise ValueError(msg)
    return value
