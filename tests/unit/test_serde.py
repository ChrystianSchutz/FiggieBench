"""Action encoding must round-trip, because replay depends on it."""

from __future__ import annotations

import pytest

from figgiebench.engine.actions import (
    Action,
    Bid,
    Buy,
    Cancel,
    NoOp,
    Offer,
    Sell,
    Side,
    describe_action,
)
from figgiebench.engine.cards import Suit
from figgiebench.engine.serde import action_from_dict, action_to_dict

ACTIONS: list[Action] = [
    Bid(Suit.SPADES, 7),
    Offer(Suit.HEARTS, 3),
    Buy(Suit.CLUBS),
    Sell(Suit.DIAMONDS),
    Cancel(),
    Cancel(suit=Suit.SPADES),
    Cancel(suit=Suit.CLUBS, side=Side.ASK),
    NoOp(),
]


@pytest.mark.parametrize("action", ACTIONS)
def test_round_trip(action: Action):
    assert action_from_dict(action_to_dict(action)) == action


@pytest.mark.parametrize("action", ACTIONS)
def test_encoding_is_json_safe(action: Action):
    payload = action_to_dict(action)
    assert all(isinstance(key, str) for key in payload)
    assert all(value is None or isinstance(value, (str, int)) for value in payload.values())


@pytest.mark.parametrize("action", ACTIONS)
def test_every_action_has_a_description(action: Action):
    assert describe_action(action)


def test_unknown_type_is_rejected():
    with pytest.raises(ValueError, match="cannot decode"):
        action_from_dict({"type": "teleport"})
    with pytest.raises(ValueError, match="cannot decode"):
        action_from_dict({})


def test_missing_required_field_is_rejected():
    with pytest.raises(ValueError, match="missing required field 'price'"):
        action_from_dict({"type": "bid", "suit": "spades"})
    with pytest.raises(ValueError, match="missing required field 'suit'"):
        action_from_dict({"type": "buy"})


def test_bad_suit_is_rejected():
    with pytest.raises(ValueError, match="is not a valid Suit"):
        action_from_dict({"type": "buy", "suit": "swords"})
