from dataclasses import replace
from math import factorial, prod

import numpy as np
import pytest

from figgiebench.agents.algorithmic.contest import ContestTrader
from figgiebench.agents.algorithmic.flow_contest import _HANDS, _WAYS, FlowContest, _layouts
from figgiebench.engine.actions import Side
from figgiebench.engine.cards import ALL_DECK_CONFIGURATIONS, Suit, SuitCounts
from figgiebench.engine.events import QuotePosted, Trade
from tests.unit.test_hybrid import context


def test_all_opening_hands_conserve_the_mass_of_thirty_unknown_cards():
    # The same cards can be counted as one ordered pack or three ordered hands.
    # Enumerate independently of the packed indexing used by the policy.
    assert len({tuple(row) for row in _HANDS}) == 286
    for row in _HANDS:
        hand = SuitCounts(*row.tolist())
        for deck, (a, b, c) in zip(ALL_DECK_CONFIGURATIONS, _layouts(hand), strict=True):
            rest = [deck.counts[s] - hand[s] for s in Suit]
            if min(rest) < 0:
                assert len(a) == len(b) == len(c) == 0
                continue
            expected = factorial(30) // prod(factorial(n) for n in rest)
            actual = (_WAYS[a] * _WAYS[b] * _WAYS[c]).sum()
            assert actual == pytest.approx(expected, rel=1e-14)


@pytest.mark.parametrize(
    "hand", [SuitCounts(4, 2, 2, 2), SuitCounts(10, 0, 0, 0), SuitCounts(0, 0, 0, 10)]
)
async def test_exact_prior_matches_polynomial_solver(state, hand):
    for deck, (a, b, c) in zip(ALL_DECK_CONFIGURATIONS, _layouts(hand), strict=True):
        counts = np.array([deck.counts[s] - hand[s] for s in Suit])
        assert bool(len(a)) == bool(np.all(counts >= 0))
        assert np.all(_HANDS[a] + _HANDS[b] + _HANDS[c] == counts)
    bot, solver = FlowContest("alice"), ContestTrader("alice")
    for player in (bot, solver):
        await player.reset(replace(context(state), initial_hand=hand))
    obs = replace(state.observe("alice"), hand=hand)
    actual, expected = bot.prices(obs), solver.prices(obs)
    np.testing.assert_allclose(actual.belief.as_array(), expected.belief.as_array())
    np.testing.assert_allclose(actual.buy, expected.buy)
    np.testing.assert_allclose(actual.sell, expected.sell)


async def test_repeated_bid_counts_once_and_new_deal_resets_evidence(state):
    bot = FlowContest("alice")
    await bot.reset(context(state))
    obs = state.observe("alice")
    prior = bot.prices(obs)
    event = QuotePosted(1, 1, "bob", Suit.CLUBS, Side.BID, 7)
    await bot.observe(event)
    updated = bot.prices(obs)
    assert updated.belief != prior.belief
    await bot.observe(replace(event, price=8))
    assert bot.prices(obs).belief == updated.belief
    await bot.reset(context(state))
    assert bot.prices(obs).belief == prior.belief


async def test_self_trades_update_inventory_without_double_counting_own_intent(state):
    bot = FlowContest("alice")
    await bot.reset(context(state))
    await bot.observe(Trade(1, 1, Suit.SPADES, 8, "alice", "bob", "alice", Side.BID))
    obs = replace(state.observe("alice"), hand=SuitCounts(5, 2, 2, 2))
    assert not bot._signals.any()
    assert bot._floor[0, bot._seat["bob"]] == 1
    assert bot._delta[0, bot._seat["bob"]] == -1
    assert np.isfinite(bot.prices(obs).buy).all()


def test_params_round_trip_and_reject_invalid_weights():
    params = {"strength": 1.6, "offer_weight": 1.1, "sale_pressure": 0.6, "bid_scale": 0.9}
    bot = FlowContest("alice", strength=1.6, offer_weight=1.1, sale_pressure=0.6, bid_scale=0.9)
    assert bot.params() == {**params, "fitted": False}
    for bad in (-1, float("nan"), float("inf"), 5):
        with pytest.raises(ValueError, match="weights"):
            FlowContest("alice", strength=bad)


async def test_zero_signal_recovers_inventory_solver_after_public_trade(state):
    bot, solver = FlowContest("alice", strength=0), ContestTrader("alice")
    for player in (bot, solver):
        await player.reset(context(state))
        await player.observe(Trade(1, 1, Suit.HEARTS, 7, "bob", "carol", "carol", Side.ASK))
    obs = state.observe("alice")
    a, b = bot.prices(obs), solver.prices(obs)
    np.testing.assert_allclose(a.belief.as_array(), b.belief.as_array())
    np.testing.assert_allclose(a.buy, b.buy)
    np.testing.assert_allclose(a.sell, b.sell)


async def test_fitted_likelihood_distinguishes_quote_prices_and_execution(state):
    bot = FlowContest("alice", fitted=True)
    await bot.reset(context(state))
    bid = QuotePosted(1, 1, "bob", Suit.CLUBS, Side.BID, 7)
    await bot.observe(bid)
    low = bot._signals.copy()
    await bot.observe(replace(bid, price=8))
    high = bot._signals.copy()
    assert not np.array_equal(low, high)
    await bot.observe(Trade(2, 2, Suit.CLUBS, 8, "bob", "carol", "bob", Side.BID))
    assert not np.array_equal(high, bot._signals)
    assert not bot._signals[bot._seat["carol"]].any()
