"""The structured response contract, and a deterministic parser for it.

Models do not emit market commands as prose here: they fill in a JSON schema. But
schema enforcement is uneven across providers and absent on most local servers, so real
responses still arrive wrapped in code fences, with ``"$14"`` where an integer belongs,
or with probabilities summing to 1.01.

Every repair applied here is:

*deterministic* -- the same text always yields the same decision;
*uniform* -- the same rules run for every model, with no per-model special cases;
*recorded* -- each repair is appended to ``coercions`` and stored with the decision, so
the leaderboard can show which models needed the harness to tidy up after them.

Anything that cannot be repaired under those rules becomes a pass with a recorded
malformed-action failure. The engine never sees a guessed action.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import orjson

from figgiebench.agents.llm.lexicon import Lexicon
from figgiebench.engine.actions import (
    Action,
    Bid,
    Buy,
    Cancel,
    NoOp,
    Offer,
    Sell,
)
from figgiebench.inference.belief import BeliefState

__all__ = [
    "ACTION_ALIASES",
    "ParsedDecision",
    "decision_schema",
    "extract_json_object",
    "parse_decision",
]

ACTION_ALIASES: dict[str, str] = {
    "bid": "bid",
    "post_bid": "bid",
    "place_bid": "bid",
    "offer": "offer",
    "ask": "offer",
    "post_offer": "offer",
    "sell_offer": "offer",
    "buy": "buy",
    "lift": "buy",
    "take": "buy",
    "hit_offer": "buy",
    "sell": "sell",
    "hit": "sell",
    "hit_bid": "sell",
    "cancel": "cancel",
    "pull": "cancel",
    "withdraw": "cancel",
    "pass": "pass",
    "noop": "pass",
    "no_op": "pass",
    "none": "pass",
    "wait": "pass",
    "hold": "pass",
    "do_nothing": "pass",
}
"""Synonyms accepted for the action type, applied identically to every model."""

_PRICE_PATTERN = re.compile(r"-?\d+(?:\.\d+)?")
_FENCE_PATTERN = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


@dataclass(frozen=True, slots=True)
class ParsedDecision:
    """The result of parsing one model response.

    Attributes:
        action: What the engine will be asked to do. ``NoOp`` when parsing failed.
        belief: Reported goal-suit distribution, if the response carried one.
        notes: The agent's private memo, under the self-managed memory track.
        coercions: Repairs applied, in order. Empty for a clean response.
        error: Why parsing failed, or ``None``.
    """

    action: Action = field(default_factory=NoOp)
    belief: BeliefState | None = None
    notes: str | None = None
    coercions: tuple[str, ...] = ()
    error: str | None = None

    @property
    def ok(self) -> bool:
        """Whether a usable action was recovered."""
        return self.error is None


def decision_schema(
    lexicon: Lexicon,
    *,
    include_belief: bool = True,
    include_notes: bool = False,
) -> dict[str, Any]:
    """JSON schema for a decision, in the vocabulary of ``lexicon``.

    Written in the strict style providers require for schema enforcement: every
    property listed in ``required``, and ``additionalProperties`` disabled throughout.
    """
    labels = list(lexicon.all_labels)
    schema: dict[str, Any] = {
        "type": "object",
        "additionalProperties": False,
        "required": ["action"],
        "properties": {
            "action": {
                "type": "object",
                "additionalProperties": False,
                "required": ["type", lexicon.asset_word, "price"],
                "properties": {
                    "type": {
                        "type": "string",
                        "enum": ["bid", "offer", "buy", "sell", "cancel", "pass"],
                        "description": (
                            "bid/offer post a one-card quote; buy/sell take the live "
                            "quote; cancel withdraws your own quotes; pass does nothing"
                        ),
                    },
                    lexicon.asset_word: {
                        "type": ["string", "null"],
                        "enum": [*labels, None],
                    },
                    "price": {
                        "type": ["integer", "null"],
                        "description": "whole chips; required for bid and offer only",
                    },
                },
            }
        },
    }
    if include_belief:
        schema["required"].append("belief")
        schema["properties"]["belief"] = {
            "type": "object",
            "additionalProperties": False,
            "required": labels,
            "description": "probability each asset is the paying one; must sum to 1",
            "properties": {
                label: {"type": "number", "minimum": 0, "maximum": 1} for label in labels
            },
        }
    if include_notes:
        schema["required"].append("notes")
        schema["properties"]["notes"] = {
            "type": ["string", "null"],
            "description": "private memo carried to your next decision",
        }
    return schema


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Recover the first JSON object from a model response.

    Handles the three things that actually happen: a clean object, an object inside a
    fenced code block, and an object with prose either side of it.
    """
    candidates: list[str] = []
    stripped = text.strip()
    if stripped:
        candidates.append(stripped)
    fenced = _FENCE_PATTERN.search(text)
    if fenced:
        candidates.append(fenced.group(1).strip())
    braced = _first_balanced_object(text)
    if braced:
        candidates.append(braced)

    for candidate in candidates:
        try:
            decoded = orjson.loads(candidate)
        except orjson.JSONDecodeError:
            continue
        if isinstance(decoded, dict):
            return decoded
    return None


def _first_balanced_object(text: str) -> str | None:
    """Return the first brace-balanced ``{...}`` span that starts outside a string.

    Scanning starts at the beginning rather than at the first ``{``: a model that
    writes ``he said "use { carefully" then {...}`` has its first brace inside a
    quoted string, and jumping straight to it would misread the rest of the response.
    """
    depth = 0
    start = -1
    in_string = False
    escaped = False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}" and depth > 0:
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


def parse_decision(
    *,
    lexicon: Lexicon,
    text: str = "",
    payload: dict[str, Any] | None = None,
) -> ParsedDecision:
    """Parse a model response into an engine action.

    Args:
        lexicon: Naming scheme the model was addressed in.
        text: Raw response text.
        payload: Pre-decoded JSON, when the provider returned it directly.
    """
    coercions: list[str] = []
    body = payload
    if body is None:
        body = extract_json_object(text)
        if body is not None and text.strip() and not text.strip().startswith("{"):
            coercions.append("extracted_json_from_prose")
    if body is None:
        return ParsedDecision(error="no JSON object in response")

    raw_action = body.get("action")
    if not isinstance(raw_action, dict):
        # Some models flatten the action to the top level; accept that shape.
        if "type" in body:
            raw_action = body
            coercions.append("flattened_action")
        else:
            return ParsedDecision(error="response has no action object")

    action, action_error = _parse_action(raw_action, lexicon, coercions)
    belief = _parse_belief(body.get("belief"), lexicon, coercions)
    notes = body.get("notes") if isinstance(body.get("notes"), str) else None

    if action_error is not None:
        return ParsedDecision(
            belief=belief, notes=notes, coercions=tuple(coercions), error=action_error
        )
    return ParsedDecision(action=action, belief=belief, notes=notes, coercions=tuple(coercions))


def _parse_action(
    raw: dict[str, Any], lexicon: Lexicon, coercions: list[str]
) -> tuple[Action, str | None]:
    """Turn the ``action`` object into a typed action."""
    raw_type = raw.get("type") or raw.get("action")
    if not isinstance(raw_type, str):
        return NoOp(), f"action type must be a string, got {raw_type!r}"
    normalised = ACTION_ALIASES.get(raw_type.strip().lower().replace(" ", "_"))
    if normalised is None:
        return NoOp(), f"unknown action type {raw_type!r}"
    if normalised != raw_type.strip().lower():
        coercions.append(f"action_alias:{raw_type.strip().lower()}->{normalised}")

    if normalised == "pass":
        return NoOp(), None

    suit_token = raw.get(lexicon.asset_word, raw.get("suit", raw.get("asset")))
    suit = lexicon.to_suit(suit_token)
    if suit is not None and isinstance(suit_token, str):
        expected = lexicon.label(suit)
        if suit_token.strip() != expected:
            coercions.append(f"suit_alias:{suit_token.strip()}->{expected}")

    if normalised == "cancel":
        return Cancel(suit=suit), None
    if suit is None:
        return NoOp(), f"action {normalised!r} needs an asset, got {suit_token!r}"
    if normalised == "buy":
        return Buy(suit), None
    if normalised == "sell":
        return Sell(suit), None

    price, price_error = _parse_price(raw.get("price"), coercions)
    if price_error is not None:
        return NoOp(), price_error
    return (Bid(suit, price) if normalised == "bid" else Offer(suit, price)), None


def _parse_price(raw: Any, coercions: list[str]) -> tuple[int, str | None]:  # noqa: ANN401
    """Coerce a price to a whole number of chips."""
    if isinstance(raw, bool):
        return 0, f"price must be a number, got {raw!r}"
    if isinstance(raw, int):
        return raw, None
    if isinstance(raw, float):
        if raw != int(raw):
            coercions.append(f"price_rounded:{raw}->{round(raw)}")
        return round(raw), None
    if isinstance(raw, str):
        match = _PRICE_PATTERN.search(raw)
        if match is None:
            return 0, f"could not read a price from {raw!r}"
        value = float(match.group())
        coercions.append(f"price_from_string:{raw.strip()}->{round(value)}")
        return round(value), None
    return 0, f"price must be a number, got {raw!r}"


def _parse_belief(
    raw: Any,  # noqa: ANN401
    lexicon: Lexicon,
    coercions: list[str],
) -> BeliefState | None:
    """Coerce a reported distribution, renormalising if needed."""
    if not isinstance(raw, dict):
        return None
    values: dict[str, float] = {}
    for key, value in raw.items():
        suit = lexicon.to_suit(key)
        if suit is None or not isinstance(value, (int, float)) or isinstance(value, bool):
            continue
        values[suit.value] = float(value)
    if len(values) != 4:
        coercions.append("belief_incomplete")
        return None
    try:
        belief, renormalised = BeliefState.coerce(values)
    except ValueError:
        coercions.append("belief_invalid")
        return None
    if renormalised:
        coercions.append("belief_renormalised")
    return belief
