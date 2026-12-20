import pytest

from figgiebench.agents.algorithmic.hybrid import HybridTrader
from figgiebench.agents.algorithmic.solver import InventorySolver
from figgiebench.engine.actions import Bid, Sell, Side
from figgiebench.engine.cards import Suit
from figgiebench.engine.config import GameContext, MarketConfig
from figgiebench.engine.events import QuotePosted, QuotesCleared, Trade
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


async def test_zero_maker_weight_reproduces_named_counterparty_taker(state):
    hybrid = HybridTrader("alice", maker_weight=0)
    taker = InventorySolver("alice", quote_weight=0)
    await hybrid.reset(context(state))
    await taker.reset(context(state))
    outcome = state.apply_action("carol", Bid(Suit.HEARTS, 85), sim_time_ms=1)
    for event in outcome.events:
        await hybrid.observe(event)
        await taker.observe(event)
    observation = state.observe("alice")
    expected = await taker.act(observation)
    assert expected.action == Sell(Suit.HEARTS)
    assert await hybrid.act(observation) == expected


async def test_gate_credits_actual_passive_fill_once_and_expires_other_side(state):
    bot = HybridTrader("alice")
    await bot.reset(context(state))
    await bot.act(state.observe("alice"))
    for args in [(Suit.HEARTS, Side.ASK, 80), (Suit.SPADES, Side.BID, 1)]:
        await bot.observe(QuotePosted(1, 1, "alice", *args))
    await bot.observe(Trade(2, 2, Suit.HEARTS, 80, "bob", "alice", "bob", Side.BID))
    await bot.observe(QuotesCleared(3, 2, "trade"))
    assert list(bot._fills[Side.ASK]) == [1.0]
    assert list(bot._fills[Side.BID]) == [0.0]
    assert not bot._live
    assert bot._weight(Side.ASK) > bot._weight(Side.BID)
    await bot.reset(context(state))
    assert bot._weight(Side.ASK) == bot._weight(Side.BID) == bot.maker_weight


async def test_displacement_is_a_miss_and_self_takes_are_not_maker_fills(state):
    bot = HybridTrader("alice")
    await bot.reset(context(state))
    await bot.act(state.observe("alice"))
    await bot.observe(QuotePosted(1, 1, "alice", Suit.CLUBS, Side.BID, 4))
    await bot.observe(QuotePosted(2, 2, "carol", Suit.CLUBS, Side.BID, 6))
    await bot.observe(Trade(3, 3, Suit.CLUBS, 6, "carol", "alice", "alice", Side.ASK))
    await bot.observe(QuotesCleared(4, 3, "trade"))
    assert list(bot._fills[Side.BID]) == [0.0]
    assert not bot._fills[Side.ASK]


@pytest.mark.parametrize(("gate", "falls"), [("online", True), ("fixed", False)])
async def test_opportunity_rate_adjusts_hurdle_only_in_online_treatment(state, gate, falls):
    bot = HybridTrader("alice", gate=gate)
    await bot.reset(context(state))
    initial = bot._weight(Side.ASK)
    events = state.apply_action("dave", Bid(Suit.CLUBS, 90), sim_time_ms=1).events
    for event in events:
        await bot.observe(event)
    assert (await bot.act(state.observe("alice"))).action == Sell(Suit.CLUBS)
    assert (bot._weight(Side.ASK) < initial) == falls


def test_invalid_treatment():
    with pytest.raises(ValueError):
        HybridTrader("alice", maker_weight=1.01)
