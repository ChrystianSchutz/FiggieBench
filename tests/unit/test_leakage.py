"""The private-information boundary.

The benchmark's claim to measure inference collapses if an agent can read the deck or
an opponent's hand. These tests treat that as a structural property rather than a
convention: they walk everything reachable from an :class:`Observation` and fail if
anything privileged is in there.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

from figgiebench.engine.actions import Bid, Buy, Offer
from figgiebench.engine.cards import DeckConfiguration, Suit, SuitCounts
from figgiebench.engine.state import GameState, Observation
from figgiebench.engine.view import observation_payload

ALLOWED_OBSERVATION_FIELDS = {
    "schema_version",
    "game_id",
    "player_id",
    "seat",
    "player_ids",
    "hand",
    "cash",
    "card_counts",
    "market",
    "own_quotes",
    "recent_events",
    "sim_time_ms",
    "duration_ms",
    "decision_index",
    "decisions_remaining",
    "rules",
    "last_rejection",
}


def reachable(root: Any, *, limit: int = 20_000) -> list[Any]:
    """Every object reachable from ``root`` through dataclasses, mappings and sequences."""
    seen: list[Any] = []
    stack = [root]
    visited: set[int] = set()
    while stack and len(seen) < limit:
        item = stack.pop()
        if id(item) in visited:
            continue
        visited.add(id(item))
        seen.append(item)
        if dataclasses.is_dataclass(item) and not isinstance(item, type):
            stack.extend(getattr(item, f.name) for f in dataclasses.fields(item))
        elif isinstance(item, Mapping):
            stack.extend(item.keys())
            stack.extend(item.values())
        elif isinstance(item, (list, tuple, set, frozenset)) or (
            isinstance(item, Sequence) and not isinstance(item, (str, bytes))
        ):
            stack.extend(item)
    return seen


def test_observation_exposes_only_the_approved_fields():
    assert {f.name for f in dataclasses.fields(Observation)} == ALLOWED_OBSERVATION_FIELDS


def test_no_deck_configuration_is_reachable_from_an_observation(state: GameState):
    observation = state.observe("alice")
    assert not any(isinstance(item, DeckConfiguration) for item in reachable(observation))


def test_the_only_hand_reachable_is_the_observers_own(state: GameState):
    state.hands["bob"] = SuitCounts(spades=7, clubs=1, hearts=1, diamonds=1)
    observation = state.observe("alice")
    hands = [item for item in reachable(observation) if isinstance(item, SuitCounts)]
    assert hands == [state.hands["alice"]]


def test_goal_suit_is_not_derivable_from_the_payload(state: GameState):
    payload = observation_payload(state.observe("alice"))
    assert "goal" not in str(payload).lower()
    assert "deck" not in str(payload).lower()


def test_opponent_card_totals_are_public_but_compositions_are_not(state: GameState):
    state.apply_action("bob", Offer(Suit.SPADES, 4), sim_time_ms=0)
    state.apply_action("alice", Buy(Suit.SPADES), sim_time_ms=1)

    observation = state.observe("alice")
    assert observation.card_counts["bob"] == 9
    assert observation.card_counts["alice"] == 11
    payload = observation_payload(observation)
    assert payload["cards_held_by_player"]["bob"] == 9
    # bob's suit breakdown must not appear anywhere
    assert "clubs" not in str(payload["cards_held_by_player"])


def test_two_seats_see_different_hands_but_the_same_market(state: GameState):
    state.apply_action("carol", Bid(Suit.HEARTS, 5), sim_time_ms=0)
    alice = state.observe("alice")
    bob = state.observe("bob")
    assert alice.hand != bob.hand
    assert alice.market == bob.market


def test_private_rejections_are_not_visible_to_others(state: GameState):
    state.apply_action("alice", Buy(Suit.SPADES), sim_time_ms=0)  # no resting offer
    assert state.observe("bob").last_rejection is None
    assert state.observe("alice").last_rejection is not None
    assert all(event.type != "action_rejected" for event in state.public_events())


def test_observation_payload_is_bounded_by_the_event_window(state: GameState):
    for index in range(30):
        state.apply_action("alice", Bid(Suit.SPADES, index + 1), sim_time_ms=index)
    payload = observation_payload(state.observe("alice", recent_events_window=5))
    assert len(payload["recent_events"]) == 5
