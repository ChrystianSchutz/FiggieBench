from figgiebench.agents.algorithmic.contest import ContestTrader
from figgiebench.agents.registry import build_agent
from figgiebench.engine.actions import Bid, Buy, NoOp, Offer, Sell, Side
from figgiebench.engine.cards import DeckConfiguration, Suit, SuitCounts
from figgiebench.engine.config import GameConfig, MarketConfig, Scheduler
from figgiebench.engine.events import Trade
from figgiebench.engine.game import run_game
from tests.conftest import make_state
from tests.unit.test_hybrid import context


async def test_last_turn_only_executes_existing_orders(state):
    agent = ContestTrader("alice")
    await agent.reset(context(state))
    empty = state.observe("alice", decisions_remaining=1)
    assert isinstance((await agent.act(empty)).action, NoOp)
    for event in state.apply_action("bob", Bid(Suit.CLUBS, 95), sim_time_ms=1).events:
        await agent.observe(event)
    live = state.observe("alice", decisions_remaining=1)
    assert (await agent.act(live)).action == Sell(Suit.CLUBS)


async def test_new_hand_discards_rival_purchases(state):
    agent = ContestTrader("alice")
    await agent.reset(context(state))
    before = await agent.act(state.observe("alice"))
    await agent.observe(Trade(1, 1, Suit.CLUBS, 9, "bob", "carol", "carol", Side.ASK))
    assert agent._delta[Suit.CLUBS.order, agent._seat["bob"]] == 1
    await agent.reset(context(state))
    assert not agent._delta.any()
    assert await agent.act(state.observe("alice")) == before


async def test_same_visible_hand_and_quotes_give_identical_decisions(state):
    alternative = make_state(
        deck=DeckConfiguration.from_counts(spades=10, clubs=10, hearts=12, diamonds=8),
        hands={
            "alice": state.hands["alice"],
            "bob": SuitCounts(spades=1, clubs=4, hearts=4, diamonds=1),
            "carol": SuitCounts(spades=3, clubs=2, hearts=3, diamonds=2),
            "dave": SuitCounts(spades=2, clubs=2, hearts=3, diamonds=3),
        },
    )
    decisions = []
    for table in (state, alternative):
        bot = ContestTrader("alice")
        await bot.reset(context(table))
        for event in table.apply_action("bob", Offer(Suit.CLUBS, 1), sim_time_ms=1).events:
            await bot.observe(event)
        decisions.append(await bot.act(table.observe("alice", decisions_remaining=1)))
    assert decisions[0] == decisions[1]
    assert decisions[0].action == Buy(Suit.CLUBS)


async def test_never_trades_against_own_bid(state):
    bot = ContestTrader("alice")
    await bot.reset(context(state))
    for event in state.apply_action("alice", Bid(Suit.CLUBS, 95), sim_time_ms=1).events:
        await bot.observe(event)
    decision = await bot.act(state.observe("alice", decisions_remaining=1))
    assert isinstance(decision.action, NoOp)


async def test_local_policy_plays_legal_rounds_without_model_calls():
    kinds = ("contest", "consensus_trader", "inventory_solver", "hybrid")
    config = GameConfig(market=MarketConfig(scheduler=Scheduler.ROUND_ROBIN, max_decisions=32))
    for seed in range(10):
        agents = [build_agent(k, k) for k in kinds]
        result = await run_game(game_id="fixture", seed=seed, agents=agents, config=config)
        actions = [d for d in result.decisions if d.player_id == "contest"]
        assert len(actions) == 8
        assert all(d.accepted and not d.failure for d in actions)
        assert result.outcome_for("contest").usage.calls == 0
