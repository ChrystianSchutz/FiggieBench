from dataclasses import replace

import numpy as np
import pytest

from figgiebench.agents.algorithmic.planner import InventoryPlanner, _bonus_curve, _future_options
from figgiebench.agents.algorithmic.solver import InventorySolver
from figgiebench.engine.actions import Side
from figgiebench.engine.cards import Suit
from figgiebench.engine.config import GameContext, MarketConfig
from figgiebench.engine.events import QuotePosted
from figgiebench.engine.state import GameState
from figgiebench.inference.valuation import majority_outcome


def context(state: GameState) -> GameContext:
    return GameContext(
        game_id="fixture",
        player_id="alice",
        seat=0,
        player_ids=state.player_ids,
        rules=state.rules,
        market=MarketConfig(),
        initial_hand=state.hands["alice"],
        initial_cash=state.cash["alice"],
        rng_seed=171,
    )


@pytest.mark.parametrize("size", [8, 10])
def test_unanchored_bonus_curve_agrees_with_reference(size):
    curve = _bonus_curve(size, 4, 200 - 10 * size)
    for held in range(size + 1):
        slots, extra = divmod(40 - held, 3)
        capacities = tuple(slots + (i < extra) for i in range(3))
        reference = majority_outcome(size, 200 - 10 * size, held, capacities)
        assert curve[held] == pytest.approx(reference.expected_share)


@pytest.mark.parametrize(("depth", "expected"), [(0, 0), (1, 6), (2, 9), (4, 11.25)])
def test_sale_option_when_holding_no_inventory(depth, expected):
    # One extra card can be sold at 12 at the first arriving bid, with
    # probability 1 - (1/2)^depth. The same card cannot be resold twice.
    assert _future_options(
        (0.0, 0.0, 0.0),
        0,
        100,
        buy_cost=0,
        sell_proceeds=0,
        asks=(),
        bids=((12, 1),),
        denominator=2,
        depth=depth,
    ) == (expected, 0.0)


@pytest.mark.parametrize(("proceeds", "expected"), [(1, 0.0), (5, -5.0)])
def test_replacement_uses_cash_and_inventory_bound(proceeds, expected):
    terminal = (0.0, 10.0, 20.0)
    assert _future_options(
        terminal,
        2,
        0,
        buy_cost=0,
        sell_proceeds=proceeds,
        asks=((5, 1),),
        bids=(),
        denominator=1,
        depth=1,
    ) == (0.0, expected)


async def test_zero_depth_and_terminal_decision_reproduce_base_prices_and_actions(state):
    base, zero, planner = (
        InventorySolver("alice"),
        InventoryPlanner("alice", depth=0),
        InventoryPlanner("alice"),
    )
    for bot in [base, zero, planner]:
        await bot.reset(context(state))
        await bot.observe(QuotePosted(1, 2, "bob", Suit.CLUBS, Side.BID, 35))
    obs = state.observe("alice")
    reference = base.prices(obs)
    for bot, observation in [(zero, obs), (planner, replace(obs, decisions_remaining=1))]:
        prices = bot.prices(observation)
        assert prices.belief == reference.belief
        assert np.array_equal(prices.buy, reference.buy)
        assert np.array_equal(prices.sell, reference.sell)
        assert (await bot.act(observation)).action == (await base.act(observation)).action


async def test_planning_preserves_posterior_and_uses_only_external_quotes(state):
    base, planner = InventorySolver("alice"), InventoryPlanner("alice", depth=4)
    obs = state.observe("alice")
    for bot in (base, planner):
        await bot.reset(context(state))
        await bot.observe(QuotePosted(1, 2, "alice", Suit.CLUBS, Side.BID, 35))
    reference = base.prices(obs)
    assert np.array_equal(planner.prices(obs).buy, reference.buy)
    for bot in (base, planner):
        await bot.observe(QuotePosted(2, 3, "bob", Suit.CLUBS, Side.BID, 35))
    prices = planner.prices(obs)
    assert prices.belief == reference.belief
    assert not np.array_equal(prices.sell[Suit.CLUBS.order], reference.sell[Suit.CLUBS.order])
    assert np.array_equal(prices.sell[Suit.HEARTS.order], reference.sell[Suit.HEARTS.order])
