from __future__ import annotations

from unittest.mock import patch

import pytest

from figgiebench.agents.algorithmic.external_shark import (
    BLOBS,
    SOURCE_DIR,
    ExternalShark,
    load_upstream,
    verify_blob,
)
from figgiebench.engine.actions import Action, Bid, Buy, Cancel, NoOp, Offer, Sell, Side
from figgiebench.engine.cards import Suit
from figgiebench.engine.config import GameContext, MarketConfig


def test_checks_sources_and_limits_presets():
    with pytest.raises(ValueError, match="Source hash"):
        verify_blob("figgie/shark.py", b"unverified")
    with pytest.raises(ValueError, match="preset"):
        ExternalShark("test", preset="oshark")


def _action(fn: str, suit: Suit, arg: int) -> Action:
    match fn:
        case "_bid":
            return Bid(suit, arg)
        case "_offer":
            return Offer(suit, arg)
        case "_buy":
            return Buy(suit)
        case "_sell":
            return Sell(suit)
        case "_cancel":
            return Cancel(suit, Side.BID if arg else Side.ASK)
        case _:
            raise ValueError(fn)


@pytest.mark.skipif(
    not all((SOURCE_DIR / path).is_file() for path in BLOBS),
    reason="Run python -m scripts.fetch_external_shark to enable the pinned upstream fixture",
)
@pytest.mark.parametrize("preset", ["shark", "sharklive"])
@pytest.mark.parametrize("seat", [0, 2])
async def test_actions_match_native_one_order_simulator(state, seat, preset):
    """Two separate engines and bots see equivalent books, then submit their first order."""
    engine, shark = load_upstream()
    names = state.player_ids
    adapter = ExternalShark(names[seat], preset=preset)
    native = shark.SharkBot(**(shark.SHARK_LIVE if preset == "sharklive" else {}))
    bots = [engine.Bot() for _ in names]
    bots[seat] = native
    for name, bot in zip(names, bots, strict=True):
        bot.name = name
    game = engine.Game(
        bots,
        rules=engine.Rules(max_ops_per_turn=1),
        seed=43,
        config=next(c for c in engine.CONFIGS if c.counts == state.deck.counts.as_tuple()),
        hands=[state.hands[p].as_tuple() for p in names],
    )
    game.begin()
    await adapter.reset(
        GameContext(
            state.game_id,
            names[seat],
            seat,
            names,
            state.rules,
            MarketConfig(),
            state.hands[names[seat]],
            state.cash[names[seat]],
            43,
        )
    )
    scripted = [
        None,
        ("bid", 2, 28),
        ("offer", 1, 1),
        ("offer", 2, 4),
        ("bid", 3, 17),
        None,
        ("offer", 0, 1),
        None,
    ]
    suits = tuple(Suit)
    native_send = engine.Market._send
    for index, order in enumerate(scripted):
        game.tick = index * 31
        now = 1000 * game.tick
        if order:
            side, suit_idx, price = order
            other = (seat + 1 + index % 3) % 4
            game.order(other, side, suit_idx, price)
            request = (Bid if side == "bid" else Offer)(suits[suit_idx], price)
            outcome = state.apply_action(names[other], request, sim_time_ms=now)
            for event in outcome.events:
                await adapter.observe(event)
        seen: list[Action] = []

        def record(market, fn, suit_idx, *arguments, moves=seen):
            if market.ops_left:
                moves.append(_action(fn.__name__, suits[suit_idx], arguments[0]))
            return native_send(market, fn, suit_idx, *arguments)

        observation = state.observe(names[seat], sim_time_ms=now)
        actual = await adapter.act(observation)
        with patch.object(engine.Market, "_send", record):
            native.act(engine.Market(game, seat))
        assert actual.action == (seen[0] if seen else NoOp())
        outcome = state.apply_action(names[seat], actual.action, sim_time_ms=now)
        assert outcome.accepted
        for event in outcome.events:
            await adapter.observe(event)
        assert game.hands[seat] == list(state.hands[names[seat]].as_tuple())
        assert game.cash[seat] == state.cash[names[seat]]
