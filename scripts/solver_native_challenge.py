"""Evaluate two frozen FiggieBench finalists in the upstream Shark simulator."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import subprocess
from collections import Counter, deque
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import ModuleType
from typing import Any, TypedDict

import numpy as np
import yaml
from numpy.typing import NDArray
from scripts.solver_study import write_json
from scripts.write_run_note import write_note

from figgiebench.agents.algorithmic.external_shark import BLOBS, COMMIT, load_upstream
from figgiebench.agents.registry import build_agent
from figgiebench.engine.actions import Bid, Buy, Cancel, NoOp, Offer, Sell, Side
from figgiebench.engine.agent import Agent
from figgiebench.engine.cards import Suit, SuitCounts
from figgiebench.engine.config import GameContext, MarketConfig, Scheduler
from figgiebench.engine.events import GameStarted, PublicEvent, QuotePosted, QuotesCleared, Trade
from figgiebench.engine.market import SuitQuoteView
from figgiebench.engine.state import OBSERVATION_SCHEMA_VERSION, GameRules, Observation
from figgiebench.runner.provenance import implementation_provenance

LINEUP = ("taker", "no_flow", "shark", "sharklive")
FINALISTS = {
    "taker": ("inventory_solver", {"quote_weight": 0.0}),
    "no_flow": ("adaptive", {"flow_weight": 0.0}),
}
FIRST_SEED, N_SEEDS, TICKS, OPS = 1191000, 32, 240, 20
SUITS = tuple(Suit)
ALIASES = tuple(f"seat-{i}" for i in range(4))
ORDERS = ("bid", "offer", "buy", "sell", "cancel_bid", "cancel_offer")

# Upstream exposes runtime-loaded Python classes without typing information.
type Upstream = Any
type NativeFactory = Callable[[str, ModuleType, ModuleType], Upstream]
type JsonRecord = dict[str, Any]  # Variable-schema manifests and serialized game journals.


class Estimate(TypedDict):
    mean: float
    low: float
    high: float


def encoded(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def digest(value: object) -> str:
    return hashlib.sha256(encoded(value)).hexdigest()


class LocalSeat:
    """Only a native GameInfo, quote/trade callbacks and public Market queries cross the bridge."""

    def __init__(self, policy: Agent, runner: asyncio.Runner) -> None:
        self.policy = policy
        self.runner = runner
        self.history: deque[PublicEvent] = deque(maxlen=20)
        self.event_index = 0
        self.decisions = 0
        self.last_trade: dict[Suit, int | None] = dict.fromkeys(SUITS)
        self.trade_count: Counter[Suit] = Counter()

    def on_start(self, info: Upstream) -> None:
        self.rules = GameRules(duration_ms=info.rules.ticks * 1000)
        # Exactly one new turn per seat per second, in shuffled seat order.
        market = MarketConfig(
            scheduler=Scheduler.ROUND_ROBIN, max_decisions=None, round_robin_interval_ms=250
        )
        self.runner.run(
            self.policy.reset(
                GameContext(
                    "native-challenge",
                    self.policy.agent_id,
                    info.player,
                    info.names,
                    self.rules,
                    market,
                    SuitCounts.from_tuple(info.hand),
                    info.rules.starting_cash - info.rules.ante,
                    info.seed,
                )
            )
        )
        self.deliver(GameStarted(self.event_index, 0, info.names, self.rules.duration_ms))

    def deliver(self, event: PublicEvent) -> None:
        self.history.append(event)
        self.event_index += 1
        self.runner.run(self.policy.observe(event))

    def on_quote(self, ev: Upstream) -> None:
        self.deliver(
            QuotePosted(
                self.event_index,
                1000 * ev.tick,
                ALIASES[ev.player],
                SUITS[ev.suit],
                Side.BID if ev.is_bid else Side.ASK,
                ev.price,
            )
        )

    def on_trade(self, t: Upstream) -> None:
        suit = SUITS[t.suit]
        self.last_trade[suit] = t.price
        self.trade_count[suit] += 1
        self.deliver(
            Trade(
                self.event_index,
                t.tick * 1000,
                suit,
                t.price,
                ALIASES[t.buyer],
                ALIASES[t.seller],
                ALIASES[t.aggressor],
                Side.BID if t.aggressor == t.buyer else Side.ASK,
            )
        )
        self.deliver(QuotesCleared(self.event_index, t.tick * 1000, "trade"))

    def observation(self, m: Upstream) -> Observation:
        book = []
        owned = {}
        for i, suit in enumerate(SUITS):
            bid, ask = m.best_bid(i), m.best_offer(i)
            book.append(
                SuitQuoteView(
                    suit,
                    bid.price if bid else None,
                    ALIASES[bid.player] if bid else None,
                    ask.price if ask else None,
                    ALIASES[ask.player] if ask else None,
                    self.last_trade[suit],
                    self.trade_count[suit],
                )
            )
            quotes = {
                side: q.price for side, q in (("bid", bid), ("ask", ask)) if q and q.player == m.me
            }
            if quotes:
                owned[suit.value] = quotes
        return Observation(
            schema_version=OBSERVATION_SCHEMA_VERSION,
            game_id="native-challenge",
            player_id=self.policy.agent_id,
            seat=m.me,
            player_ids=ALIASES,
            hand=SuitCounts.from_tuple(m.hand),
            cash=m.cash,
            card_counts=dict(zip(ALIASES, m.card_counts(), strict=True)),
            market=tuple(book),
            own_quotes=owned,
            recent_events=tuple(self.history),
            sim_time_ms=m.tick * 1000,
            duration_ms=self.rules.duration_ms,
            decision_index=self.decisions,
            decisions_remaining=None,
            rules=self.rules,
        )

    def act(self, market: Upstream) -> None:
        while market.ops_left:
            decision = self.runner.run(self.policy.act(self.observation(market)))
            self.decisions += 1
            if decision.failure:
                raise RuntimeError(f"Policy failure: {decision.failure}")
            match decision.action:
                case NoOp():
                    return
                case Bid(suit, price):
                    ok = market.bid(suit.order, price)
                case Offer(suit, price):
                    ok = market.offer(suit.order, price)
                case Buy(suit):
                    ok = market.buy(suit.order)
                case Sell(suit):
                    ok = market.sell(suit.order)
                case Cancel(suit, side) if suit is not None and side is not None:
                    ok = (market.cancel_bid if side is Side.BID else market.cancel_offer)(
                        suit.order
                    )
                case _:
                    raise ValueError(f"Unsupported finalist action {decision.action}")
            if not ok:  # A rejected order consumes a native operation. Avoid futile retries.
                return

    def on_end(self, result: Upstream) -> None:
        pass


class OrderMeter:
    """Forward every native operation, preserving return values and the upstream cap."""

    def __init__(self, market: Upstream, counts: Counter[str], rejected: Counter[str]) -> None:
        self._market = market
        self._counts = counts
        self._rejected = rejected

    def __getattr__(self, name: str) -> Upstream:
        original = getattr(self._market, name)
        if name not in ORDERS:
            return original

        def record(*args: object, **kwargs: object) -> Upstream:
            before = self._market.ops_left
            result = original(*args, **kwargs)
            if self._market.ops_left < before:
                self._counts[name] += 1
                if not result:
                    self._rejected[name] += 1
            return result

        return record


class MeasuredSeat:
    def __init__(self, bot: Upstream, seat: int, schedule: list[int]) -> None:
        self.bot = bot
        self.name = ALIASES[seat]
        self.schedule = schedule
        self.operations: Counter[str] = Counter()
        self.rejected: Counter[str] = Counter()

    def on_start(self, info: Upstream) -> None:
        self.bot.on_start(info)

    def on_quote(self, quote: Upstream) -> None:
        self.bot.on_quote(quote)

    def on_trade(self, trade: Upstream) -> None:
        self.bot.on_trade(trade)

    def on_end(self, result: Upstream) -> None:
        # Only native Shark receives its ordinary post-settlement learning hook.
        if not isinstance(self.bot, LocalSeat):
            self.bot.on_end(result)

    def act(self, m: Upstream) -> None:
        self.schedule.append(m.me)
        self.bot.act(OrderMeter(m, self.operations, self.rejected))


def native_game(
    job: tuple[int, int],
    *,
    ticks: int = TICKS,
    max_ops_per_turn: int = OPS,
    roles: tuple[str, ...] = LINEUP,
    native_factory: NativeFactory | None = None,
) -> JsonRecord:
    seed, rotation = job
    engine, policy = load_upstream()
    if len(roles) != 4 or len(set(roles)) != 4:
        raise ValueError("Four unique role identifiers are required")
    lineup = roles[rotation:] + roles[:rotation]
    schedule: list[int] = []
    with asyncio.Runner() as runner:
        seats = []
        for i, role in enumerate(lineup):
            if native_factory is not None:
                bot = native_factory(role, engine, policy)
            elif role in FINALISTS:
                kind, params = FINALISTS[role]
                bot = LocalSeat(build_agent(ALIASES[i], kind, params), runner)
            else:
                bot = policy.SharkBot(**(policy.SHARK_LIVE if role == "sharklive" else {}))
            seats.append(MeasuredSeat(bot, i, schedule))
        rules = engine.Rules(ticks=ticks, max_ops_per_turn=max_ops_per_turn)
        game = engine.Game(seats, rules=rules, seed=seed)
        result = game.run()
    if len(schedule) != ticks * 4 or any(
        len(set(schedule[i : i + 4])) != 4 for i in range(0, len(schedule), 4)
    ):
        raise ValueError("Native scheduler did not allocate one turn per seat per tick")
    if abs(sum(result.pnl)) > 1e-8:
        raise ValueError("Native settlement does not conserve chips")
    outcomes = {}
    for i, role in enumerate(lineup):
        made = sum(1 for t in result.trades if i in (t.buyer, t.seller) and i != t.aggressor)
        taken = sum(1 for t in result.trades if t.aggressor == i)
        operations = sum(seats[i].operations.values())
        if operations > ticks * max_ops_per_turn:
            raise ValueError("Native order cap exceeded")
        outcomes[role] = {
            "seat": i,
            "profit": result.pnl[i],
            "cash_flow": game.cash[i] - 300,
            "card_payout": 10 * result.goal_counts[i],
            "maker_fills": made,
            "taker_fills": taken,
            "majority_share": result.pnl[i] + 350 - game.cash[i] - 10 * result.goal_counts[i],
            "turns": ticks,
            "operations": operations,
            "order_types": dict(seats[i].operations),
            "rejections": sum(seats[i].rejected.values()),
        }
    return {
        "seed": seed,
        "rotation": rotation,
        "goal": SUITS[result.config.goal].value,
        "deal_hash": digest([result.config.counts, result.initial_hands]),
        "schedule_hash": digest(schedule),
        "trades": len(result.trades),
        "trade_hash": digest(result.trades),
        "outcomes": outcomes,
    }


def summarize(rows: Sequence[JsonRecord]) -> JsonRecord:
    earnings = []
    for seed in range(FIRST_SEED, FIRST_SEED + N_SEEDS):
        group = sorted(
            (row for row in rows if row["seed"] == seed), key=lambda row: row["rotation"]
        )
        if (
            [row["rotation"] for row in group] != list(range(4))
            or any(len({row[key] for row in group}) != 1 for key in ("deal_hash", "schedule_hash"))
            or any(
                {row["outcomes"][role]["seat"] for row in group} != set(range(4)) for role in LINEUP
            )
        ):
            raise ValueError(f"Incomplete or mismatched rotations for native seed {seed}")
        earnings.append(
            [np.mean([row["outcomes"][role]["profit"] for row in group]) for role in LINEUP]
        )
    sample = np.array(earnings)
    boot = np.random.default_rng(101).integers(0, N_SEEDS, size=(10000, N_SEEDS))

    def estimate(data: NDArray[np.float64]) -> Estimate:
        low, high = np.percentile(data[boot].mean(axis=1), (2.5, 97.5))
        return {"mean": float(data.mean()), "low": float(low), "high": float(high)}

    return {
        "deals": N_SEEDS,
        "games": len(rows),
        "mean_profit": {role: estimate(sample[:, i]) for i, role in enumerate(LINEUP)},
        "paired_profit": {
            f"{LINEUP[i]}_minus_{LINEUP[j]}": estimate(sample[:, i] - sample[:, j])
            for i in range(2)
            for j in (2, 3)
        },
    }


def run(root: Path, workers: int) -> None:
    if workers <= 0:
        raise ValueError("Worker count must be positive")
    directory = root / "native"
    directory.mkdir(parents=True, exist_ok=False)
    config = {
        "engine": "RasmusCodes/figgie-bot",
        "upstream_commit": COMMIT,
        "upstream_blobs": BLOBS,
        "first_seed": FIRST_SEED,
        "deals": N_SEEDS,
        "rotations_per_deal": 4,
        "ticks": TICKS,
        "max_ops_per_turn": OPS,
        "lineup": LINEUP,
        "finalists": FINALISTS,
        "native_rules": {"n_players": 4, "starting_cash": 350, "clear_on_trade": True},
    }
    frozen = directory / "config.yaml"
    frozen.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    command = f'python -m scripts.solver_native_challenge --root "{root}" --workers {workers}'
    manifest: JsonRecord = {
        "config": config,
        "config_hash": digest(config),
        "provenance": implementation_provenance(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
        "rerun_command": command,
        "planned_games": N_SEEDS * 4,
        "completed_games": 0,
        "scorable_games": 0,
        "void_games": 0,
        "status": "running",
    }
    write_json(directory / "manifest.json", manifest)
    write_note(
        directory, frozen, "Native upstream simulator challenge; CPU only, zero provider calls."
    )
    rows = []
    try:
        load_upstream()
        jobs = [(s, r) for s in range(FIRST_SEED, FIRST_SEED + N_SEEDS) for r in range(4)]
        with ProcessPoolExecutor(workers) as pool, (directory / "tables.jsonl").open("xb") as out:
            for row in pool.map(native_game, jobs, chunksize=1):
                out.write(encoded(row))
                out.flush()
                rows.append(row)
                manifest["completed_games"] = len(rows)
                if len(rows) % 8 == 0:
                    write_json(directory / "manifest.json", manifest)
                    print(f"native: {len(rows)}/{len(jobs)}", flush=True)
        summary = summarize(rows)
        write_json(directory / "summary.json", summary)
        manifest.update(status="completed", scorable_games=len(rows))
    finally:
        if manifest["status"] == "running":
            manifest["status"] = "interrupted"
        journal = directory / "tables.jsonl"
        if journal.is_file():
            manifest["table_sha256"] = hashlib.sha256(journal.read_bytes()).hexdigest()
        write_json(directory / "manifest.json", manifest)
        write_note(directory, frozen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    opts = parser.parse_args()
    run(opts.root, opts.workers)
