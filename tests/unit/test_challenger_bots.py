import numpy as np
import pytest

from figgiebench.agents.algorithmic.consensus import ConsensusTrader
from figgiebench.agents.algorithmic.counterparty import CounterpartyMaker
from figgiebench.agents.algorithmic.solver import SolverPrices
from figgiebench.engine.actions import Bid, Offer, Side
from figgiebench.engine.cards import Suit
from figgiebench.engine.events import QuotePosted, Trade
from figgiebench.solver import create_solver
from tests.unit.test_hybrid import context


async def test_consensus_requires_distinct_rivals_and_resets(state):
    bot = ConsensusTrader("alice")
    await bot.reset(context(state))
    obs = state.observe("alice")
    prior = bot.prices(obs).belief
    suit = Suit.HEARTS
    bid = QuotePosted(1, 1, "bob", suit, Side.BID, 20)
    await bot.observe(bid)
    one = bot.prices(obs)
    assert one.belief[suit] > prior[suit]
    assert bot.prices(obs) is one
    await bot.observe(bid)
    assert bot.prices(obs).belief == one.belief
    await bot.observe(QuotePosted(2, 2, "carol", suit, Side.BID, 20))
    two = bot.prices(obs)
    assert two.belief[suit] > one.belief[suit]
    await bot.observe(QuotePosted(3, 3, "alice", suit, Side.ASK, 1))
    assert bot.prices(obs) is two
    await bot.reset(context(state))
    assert bot.prices(obs).belief == prior


async def test_quote_scores_depend_on_which_buyer_crossed(state):
    bot = CounterpartyMaker("alice")
    suit = Suit.HEARTS
    obs = state.observe("alice")

    async def score_for(buyer: str) -> float:
        await bot.reset(context(state))
        # Same price and side. Selling to Bob costs the seller a larger expected bonus.
        await bot.observe(Trade(1, 1, suit, 28, buyer, "dave", buyer, Side.BID))
        marks = np.zeros((4, 4))
        marks[suit.order, 0] = 40
        bot._prices = SolverPrices(bot.prices(obs).belief, np.zeros_like(marks), marks)
        quotes = bot._quotes(obs, suit, 0.0, 0.0)
        return next(score for score, action in quotes if action == Offer(suit, 28))

    assert await score_for("carol") > await score_for("bob")
    await bot.reset(context(state))
    assert not bot._fills[suit, Side.ASK]


async def test_a_confirmed_passive_bid_updates_one_buyer_signal(state):
    bot = ConsensusTrader("alice")
    await bot.reset(context(state))
    suit = Suit.SPADES
    await bot.observe(QuotePosted(1, 1, "bob", suit, Side.BID, 7))
    posted = bot._signals[0, suit.order]
    trade = Trade(2, 2, suit, 7, "bob", "carol", "carol", Side.ASK)
    await bot.observe(trade)
    assert bot._signals[0, suit.order] == pytest.approx(1.5 * posted)
    await bot.observe(trade)
    assert bot._signals[0, suit.order] == pytest.approx(1.5 * posted)


async def test_bid_charges_cash_only_when_a_seller_can_deliver(state):
    bot = CounterpartyMaker("alice")
    await bot.reset(context(state))
    obs = state.observe("alice")
    suit = Suit.HEARTS
    delivery = bot._delivery(obs)
    assert np.all((delivery >= 0) & (delivery <= 1.0000000001))
    assert np.allclose(delivery[:, 0], delivery[:, 1])
    await bot.observe(QuotePosted(1, 1, "bob", suit, Side.ASK, 9))
    assert bot._delivery(obs)[suit.order, 0] == pytest.approx(1)
    # One named rival can deliver with probability 1/2. Conditional mark is 6.
    marks = np.zeros((4, 4))
    marks[suit.order, 0] = 3
    bot._prices = SolverPrices(bot.prices(obs).belief, marks, np.zeros_like(marks))
    bot._deliveries = np.zeros((4, 3))
    bot._deliveries[suit.order, 0] = 0.5
    quotes = {action: score for score, action in bot._quotes(obs, suit, 0, 0)}
    # Three thresholds (1, 2, 4) clear at 4. Expected surplus per sample is 3 - 4/2.
    assert quotes[Bid(suit, 4)] == pytest.approx(0.55 * 3 / 15)


@pytest.mark.parametrize("preset", ["consensus_trader", "counterparty_maker"])
async def test_challenger_presets_construct_and_produce_legal_actions(preset, state):
    bot = create_solver("alice", preset)
    await bot.reset(context(state))
    decision = await bot.act(state.observe("alice"))
    assert state.apply_action("alice", decision.action, sim_time_ms=1).accepted
