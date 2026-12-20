from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from scripts.solver_native_challenge import ALIASES, LINEUP, LocalSeat, native_game

from figgiebench.agents.algorithmic.external_shark import BLOBS, SOURCE_DIR
from figgiebench.agents.base import BaseAgent
from figgiebench.engine.actions import Bid, NoOp
from figgiebench.engine.agent import Decision
from figgiebench.engine.cards import Suit
from figgiebench.engine.state import Observation


class Probe(BaseAgent):
    def __init__(self) -> None:
        super().__init__(ALIASES[0])
        self.seen: list[Observation] = []

    async def act(self, obs: Observation) -> Decision:
        self.seen.append(obs)
        return Decision(Bid(Suit.CLUBS, 5) if len(self.seen) == 1 else NoOp())


class PublicMarket:
    tick = 13
    hand = (3, 2, 3, 2)
    cash = 300
    me = 0

    def __init__(self) -> None:
        self.ops_left = 20
        self.club_bid: SimpleNamespace | None = None

    def best_bid(self, suit: int) -> SimpleNamespace | None:
        return self.club_bid if suit == 1 else None

    def best_offer(self, suit: int) -> None:
        return None

    def card_counts(self) -> tuple[int, ...]:
        return (10, 10, 10, 10)

    def bid(self, suit: int, price: int) -> bool:
        assert suit == 1 and price == 5
        self.ops_left -= 1
        self.club_bid = SimpleNamespace(price=price, player=0)
        return True


def test_local_seat_reobserves_only_public_market_then_passes():
    probe, market = Probe(), PublicMarket()
    with asyncio.Runner() as runner:
        bridge = LocalSeat(probe, runner)
        rules = SimpleNamespace(ticks=240, starting_cash=350, ante=50)
        bridge.on_start(
            SimpleNamespace(player=0, names=ALIASES, seed=1, rules=rules, hand=market.hand)
        )
        bridge.act(market)
    assert len(probe.seen) == 2
    assert market.ops_left == 19
    assert probe.seen[0].quote_view(Suit.CLUBS).bid is None
    assert probe.seen[1].own_quotes == {"clubs": {"bid": 5}}
    assert probe.seen[1].sim_time_ms == 13000
    assert probe.seen[1].card_counts == dict.fromkeys(ALIASES, 10)
    assert probe.context.player_ids == ALIASES


@pytest.mark.skipif(
    not all((SOURCE_DIR / p).is_file() for p in BLOBS), reason="Optional Shark fixture"
)
def test_native_fixtures_rotate_hands_queue_and_conserve_chips():
    # Six native ticks suffice to exercise live quotes and transfers from both engines.
    rows = [native_game((43, r), ticks=6) for r in range(4)]
    assert len({row["deal_hash"] for row in rows}) == 1
    assert len({row["schedule_hash"] for row in rows}) == 1
    assert sum(row["trades"] for row in rows) > 0
    for role in LINEUP:
        assert {row["outcomes"][role]["seat"] for row in rows} == set(range(4))
    for row in rows:
        outcomes = list(row["outcomes"].values())
        assert sum(p["profit"] for p in outcomes) == pytest.approx(0)
        assert sum(p["maker_fills"] for p in outcomes) == row["trades"]
        assert sum(p["taker_fills"] for p in outcomes) == row["trades"]
        assert all(p["turns"] == 6 and p["operations"] <= 120 for p in outcomes)
        assert all(
            p["profit"]
            == pytest.approx(p["cash_flow"] + p["card_payout"] + p["majority_share"] - 50)
            for p in outcomes
        )
    assert native_game((43, 0), ticks=6) == rows[0]
