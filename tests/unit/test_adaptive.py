from dataclasses import replace

import pytest

from figgiebench.agents.algorithmic.adaptive import AdaptiveMarketMaker, _passive_orders
from figgiebench.engine.actions import Bid, Buy, NoOp, Offer, Sell, Side
from figgiebench.engine.cards import Suit
from figgiebench.engine.config import GameContext, MarketConfig
from figgiebench.engine.events import QuotePosted, Trade
from figgiebench.engine.state import GameState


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


@pytest.mark.parametrize("side", [Side.BID, Side.ASK])
def test_step_search_matches_exhaustive_integer_ticks(side):
    distribution = {1: 0.05, 4: 0.2, 9: 0.5, 25: 0.25}
    low, high = 3, 17
    fair = 11
    candidates = list(_passive_orders(Suit.HEARTS, side, fair, distribution, low=low, high=high))
    scored = []
    for price in range(low, high + 1):
        if side is Side.BID:
            probability = sum(
                mass for willingness, mass in distribution.items() if willingness <= price
            )
            edge = fair - price
        else:
            probability = sum(
                mass for willingness, mass in distribution.items() if willingness >= price
            )
            edge = price - fair
        scored.append((edge - (0.5 + 0.12 * abs(fair))) * probability)
    assert max(scored) == pytest.approx(max(score for score, _ in candidates))


async def test_taker_never_posts_and_requires_executable_quote(state):
    taker = AdaptiveMarketMaker("alice", maker_weight=0)
    await taker.reset(context(state))
    assert isinstance((await taker.act(state.observe("alice"))).action, NoOp)
    state.apply_action("bob", Bid(Suit.SPADES, 99), sim_time_ms=1)
    assert (await taker.act(state.observe("alice"))).action == Sell(Suit.SPADES)
    state.apply_action("alice", Sell(Suit.SPADES), sim_time_ms=2)
    state.apply_action("bob", Offer(Suit.CLUBS, 1), sim_time_ms=3)
    assert (await taker.act(state.observe("alice"))).action == Buy(Suit.CLUBS)
    assert isinstance((await taker.act(replace(state.observe("alice"), cash=0))).action, NoOp)


async def test_public_demand_changes_maker_quotes_and_resets(state):
    bot = AdaptiveMarketMaker("alice")
    observer = state.observe("alice")
    await bot.reset(context(state))
    opening = (await bot.act(observer)).action
    for index in range(12):
        await bot.observe(QuotePosted(index, index, "bob", Suit.HEARTS, Side.BID, 70))
    assert (await bot.act(observer)).action == Offer(Suit.HEARTS, 70)
    await bot.reset(context(state))
    assert (await bot.act(observer)).action == opening
    for index in range(12):
        await bot.observe(QuotePosted(index, index, "alice", Suit.HEARTS, Side.BID, 70))
    assert (await bot.act(observer)).action == opening


async def test_execution_is_stronger_evidence_than_quote_and_never_counts_self(state):
    bot = AdaptiveMarketMaker("alice")
    await bot.reset(context(state))
    await bot.observe(QuotePosted(1, 1, "bob", Suit.HEARTS, Side.BID, 30))
    await bot.observe(Trade(2, 2, Suit.HEARTS, 35, "bob", "alice", "bob", Side.BID))
    demand = bot._demand[Suit.HEARTS].distribution(bot.flow_weight)
    assert demand[35] > demand[30]
    assert 35 not in bot._supply[Suit.HEARTS].distribution(bot.flow_weight)
    assert 35 not in bot._demand[Suit.HEARTS].distribution(0.0)


async def test_last_decision_discounts_future_trades(state):
    bot = AdaptiveMarketMaker("alice")
    await bot.reset(context(state))
    assert bot._continuation(state.observe("alice", decisions_remaining=1)) == 0
    assert bot._continuation(state.observe("alice", decisions_remaining=8)) > 0


@pytest.mark.parametrize("params", [{"maker_weight": 1.1}, {"flow_weight": float("nan")}])
def test_invalid_strategy_settings(params):
    with pytest.raises(ValueError, match="weight"):
        AdaptiveMarketMaker("alice", **params)
