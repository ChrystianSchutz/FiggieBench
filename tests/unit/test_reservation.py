from figgiebench.agents.algorithmic.hybrid import HybridTrader
from figgiebench.agents.algorithmic.reservation import ReservationMaker
from figgiebench.agents.registry import build_agent
from figgiebench.engine.actions import Bid, Offer, Side
from figgiebench.engine.cards import DeckConfiguration, Suit, SuitCounts
from figgiebench.engine.config import GameConfig, MarketConfig, Scheduler
from figgiebench.engine.events import PublicEvent, QuotePosted, QuotesCleared, Trade
from figgiebench.engine.game import run_game
from tests.conftest import make_state
from tests.unit.test_hybrid import context

LIQUIDATION: list[PublicEvent] = [
    Trade(1, 1, Suit.DIAMONDS, 1, "carol", "bob", "bob", Side.ASK),
    QuotesCleared(2, 1, "trade"),
    QuotePosted(3, 2, "dave", Suit.HEARTS, Side.ASK, 2),
    QuotePosted(4, 3, "carol", Suit.SPADES, Side.BID, 14),
]


async def test_reveals_reservations_and_reset_forgets_them(state):
    bot = ReservationMaker("alice")
    await bot.reset(context(state))
    for event in LIQUIDATION:
        await bot.observe(event)
    assert bot._hit_floor == {"bob": 1}
    assert bot._sell_floor == {("bob", Suit.DIAMONDS): 1, ("dave", Suit.HEARTS): 2}
    assert bot._standing_bid("carol", Suit.SPADES) == 14
    await bot.reset(context(state))
    assert not bot._hit_floor
    assert not bot._sell_floor
    assert bot._standing_bid("carol", Suit.SPADES) is None


async def test_bid_never_exceeds_hybrid_and_falls_to_revealed_floor(state):
    hybrid = HybridTrader("alice", flow_weight=0.0)
    bot = ReservationMaker("alice")
    for agent in (hybrid, bot):
        await agent.reset(context(state))
        for event in LIQUIDATION[:2]:
            await agent.observe(event)
    obs = state.observe("alice")
    old, new = (await hybrid.act(obs)).action, (await bot.act(obs)).action
    assert type(old) is type(new)
    if isinstance(old, Bid):
        assert isinstance(new, Bid)
        assert old.suit == new.suit and new.price <= old.price
    # With every rival revealed as a seller at one chip, a bid drops to one chip.
    for rival in bot._seat:
        bot._hit_floor[rival] = 1
    assert bot._bid_price(obs, Suit.CLUBS, 7) == 1
    # A rival bidding for the suit is excluded; the rest still accept at one.
    await bot.observe(QuotePosted(9, 9, "carol", Suit.CLUBS, Side.BID, 3))
    assert bot._bid_price(obs, Suit.CLUBS, 7) == 1


async def test_offer_rises_to_a_standing_bid_but_never_falls(state):
    bot = ReservationMaker("alice")
    await bot.reset(context(state))
    obs = state.observe("alice")
    await bot.act(obs)
    assert bot._offer_price(obs, Suit.HEARTS, 12) == 12
    await bot.observe(QuotePosted(1, 1, "bob", Suit.HEARTS, Side.BID, 14))
    # Bob alone would also pay 12, where the two unknown rivals are likelier to buy.
    assert bot._offer_price(obs, Suit.HEARTS, 12) == 12
    for i, rival in enumerate(("carol", "dave"), start=2):
        await bot.observe(QuotePosted(i, i, rival, Suit.HEARTS, Side.BID, 14))
    assert bot._offer_price(obs, Suit.HEARTS, 12) == 14
    assert bot._offer_price(obs, Suit.HEARTS, 15) == 15
    for i in range(4, 20):  # The standing bid expires after enough public events.
        await bot.observe(QuotesCleared(i, i, "trade"))
    assert bot._offer_price(obs, Suit.HEARTS, 12) == 12


async def test_decisions_ignore_rival_hands_and_deck(state, deck):
    other_deck = DeckConfiguration.from_counts(spades=10, clubs=10, hearts=12, diamonds=8)
    swapped = make_state(
        deck=other_deck,
        hands={
            "alice": state.hands["alice"],
            "bob": SuitCounts(spades=1, clubs=4, hearts=4, diamonds=1),
            "carol": SuitCounts(spades=3, clubs=2, hearts=3, diamonds=2),
            "dave": SuitCounts(spades=2, clubs=2, hearts=3, diamonds=3),
        },
    )
    actions = []
    for table in (state, swapped):
        bot = ReservationMaker("alice")
        await bot.reset(context(table))
        trail = []
        for actor, action in (("bob", Offer(Suit.HEARTS, 3)), ("carol", Bid(Suit.SPADES, 2))):
            for event in table.apply_action(actor, action, sim_time_ms=1).events:
                await bot.observe(event)
            trail.append((await bot.act(table.observe("alice"))).action)
        actions.append(trail)
    assert actions[0] == actions[1]


async def test_full_games_are_legal_and_deterministic():
    async def play(seed: int):
        agents = [
            build_agent("alice", "reservation_maker"),
            build_agent("bob", "seller"),
            build_agent("carol", "tilt"),
            build_agent("dave", "hoarder"),
        ]
        config = GameConfig(market=MarketConfig(scheduler=Scheduler.ROUND_ROBIN, max_decisions=96))
        return await run_game(game_id="fixture", seed=seed, agents=agents, config=config)

    first, again = await play(71119901), await play(71119901)
    mine = [d for d in first.decisions if d.player_id == "alice"]
    assert mine and all(d.accepted for d in mine)
    assert [d.normalized_action for d in first.decisions] == [
        d.normalized_action for d in again.decisions
    ]
    assert first.outcome_for("alice").net_profit == again.outcome_for("alice").net_profit
