"""Deck structure and the goal-suit rule."""

from __future__ import annotations

import pytest

from figgiebench.engine.cards import (
    ALL_DECK_CONFIGURATIONS,
    DECK_SIZE,
    SUIT_SIZES,
    Color,
    DeckConfiguration,
    Suit,
    SuitCounts,
    deck_configuration_index,
)


def test_there_are_exactly_twelve_legal_decks():
    assert len(ALL_DECK_CONFIGURATIONS) == 12
    assert len({c.counts.as_tuple() for c in ALL_DECK_CONFIGURATIONS}) == 12


@pytest.mark.parametrize("configuration", ALL_DECK_CONFIGURATIONS)
def test_every_deck_holds_forty_cards(configuration: DeckConfiguration):
    assert configuration.counts.total == DECK_SIZE
    assert sorted(configuration.counts.as_tuple(), reverse=True) == sorted(SUIT_SIZES, reverse=True)


@pytest.mark.parametrize("configuration", ALL_DECK_CONFIGURATIONS)
def test_goal_suit_is_the_common_suits_colour_partner(configuration: DeckConfiguration):
    assert configuration.counts[configuration.common_suit] == 12
    assert configuration.goal_suit is not configuration.common_suit
    assert configuration.goal_suit.color is configuration.common_suit.color
    assert configuration.goal_size in (8, 10)


@pytest.mark.parametrize(
    ("common", "expected_goal"),
    [
        (Suit.SPADES, Suit.CLUBS),
        (Suit.CLUBS, Suit.SPADES),
        (Suit.HEARTS, Suit.DIAMONDS),
        (Suit.DIAMONDS, Suit.HEARTS),
    ],
)
def test_goal_mapping_matches_official_rules(common: Suit, expected_goal: Suit):
    configuration = next(c for c in ALL_DECK_CONFIGURATIONS if c.common_suit is common)
    assert configuration.goal_suit is expected_goal


@pytest.mark.parametrize("configuration", ALL_DECK_CONFIGURATIONS)
def test_majority_threshold_and_bonus(configuration: DeckConfiguration):
    if configuration.goal_size == 8:
        assert configuration.majority_threshold == 5
        assert configuration.majority_bonus == 120
    else:
        assert configuration.majority_threshold == 6
        assert configuration.majority_bonus == 100


def test_threshold_actually_guarantees_a_strict_majority():
    for configuration in ALL_DECK_CONFIGURATIONS:
        threshold = configuration.majority_threshold
        remaining = configuration.goal_size - threshold
        assert remaining < threshold


def test_colours():
    assert Suit.SPADES.color is Color.BLACK
    assert Suit.CLUBS.color is Color.BLACK
    assert Suit.HEARTS.color is Color.RED
    assert Suit.DIAMONDS.color is Color.RED


def test_counterparts_are_involutive():
    for suit in Suit:
        assert suit.counterpart.counterpart is suit
        assert suit.counterpart is not suit


def test_configuration_index_round_trips():
    for index, configuration in enumerate(ALL_DECK_CONFIGURATIONS):
        assert deck_configuration_index(configuration) == index


def test_illegal_composition_is_rejected():
    with pytest.raises(ValueError, match="illegal deck composition"):
        DeckConfiguration.from_counts(spades=11, clubs=11, hearts=10, diamonds=8)


def test_suit_counts_reject_negatives():
    with pytest.raises(ValueError, match="negative card count"):
        SuitCounts(spades=-1)
    with pytest.raises(ValueError, match="negative card count"):
        SuitCounts(spades=1).with_delta(Suit.CLUBS, -1)


def test_suit_counts_arithmetic():
    a = SuitCounts(spades=1, clubs=2)
    b = SuitCounts(hearts=3)
    assert (a + b).as_tuple() == (1, 2, 3, 0)
    assert a.with_delta(Suit.SPADES, 4)[Suit.SPADES] == 5
    assert SuitCounts(spades=3, clubs=3, hearts=1).largest_suits() == (Suit.SPADES, Suit.CLUBS)
