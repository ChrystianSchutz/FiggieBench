"""Verify a Contest vs. Astra match without making any model calls."""

import argparse
import asyncio
import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
from scripts.challenger_report import matched_profits

from figgiebench.agents.base import Agent
from figgiebench.agents.registry import build_agent
from figgiebench.agents.replay import ReplayAgent
from figgiebench.engine.cards import Suit, SuitCounts
from figgiebench.engine.game import run_game
from figgiebench.engine.serde import action_from_dict
from figgiebench.engine.settlement import settle
from figgiebench.engine.state import GameRules
from figgiebench.runner.artifacts import load_call_records, load_game_records, read_deal
from figgiebench.runner.config import BenchmarkConfig, load_config
from figgiebench.runner.replay import replay_record
from figgiebench.runner.rotation import build_plan

type Row = dict[str, Any]

PLAYERS = ("contest", "consensus", "astra63", "hybrid")
MODEL = "gpt-6.3-astra"
LOCAL_TYPES = {
    "contest": {"contest", "flow_contest"},
    "consensus": {"consensus_trader"},
    "hybrid": {"hybrid"},
}


async def recompute_local(game: Row, config: BenchmarkConfig) -> None:
    """Rebuild the three CPU seats. Only Astra may consume a recorded action."""
    players: list[Agent] = []
    for row in sorted(game["outcomes"], key=lambda o: o["seat"]):
        player = row["player_id"]
        if player == "astra63":
            actions = [
                action_from_dict(d["requested_action"])
                for d in game["decisions"]
                if d["player_id"] == player
            ]
            players.append(ReplayAgent(player, actions))
        else:
            spec = config.agent_spec(player)
            if spec.type not in LOCAL_TYPES[player]:
                raise ValueError(f"Unexpected CPU policy for {player}")
            players.append(build_agent(player, spec.type, spec.params))
    result = await run_game(
        game_id=game["game_id"],
        seed=game["seed"],
        agents=players,
        config=config.to_game_config(),
        deal=read_deal(game),
    )
    fields = (
        "player_id",
        "observation_digest",
        "requested_action",
        "normalized_action",
        "accepted",
        "failure",
        "trade_price",
        "trade_suit",
    )
    for stored, actual in zip(game["decisions"], result.decisions, strict=True):
        computed = actual.as_dict()
        for field in fields:
            if stored[field] != computed[field]:
                raise ValueError(f"{game['game_id']} turn {actual.decision_index}: {field} differs")
        if actual.player_id != "astra63" and stored["belief"] != actual.belief:
            raise ValueError(
                f"{game['game_id']} turn {actual.decision_index}: local belief differs"
            )
    if result.as_dict()["events"] != game["events"]:
        raise ValueError(f"{game['game_id']}: recomputed event tape differs")


def _payouts(game: Row, hands: dict[str, SuitCounts], rules: GameRules) -> dict[str, int]:
    result = settle(
        goal_suit=Suit(game["goal_suit"]),
        goal_size=game["deal"]["goal_size"],
        hands=hands,
        player_ids=tuple(hands),
        rules=rules,
    )
    return {r.player_id: r.pot_total for r in result.per_player}


def attribution(games: Iterable[Row], rules: GameRules) -> dict[str, dict[str, float]]:
    """Value each fill at the actual goal suit, including changes to bystanders.

    This is an ex-post accounting identity. The policy never receives this data.
    """
    totals: dict[str, Counter[str]] = {}
    counts: Counter[str] = Counter()
    for game in games:
        rows = sorted(game["outcomes"], key=lambda o: o["seat"])
        players = tuple(o["player_id"] for o in rows)
        hands = {o["player_id"]: SuitCounts.from_mapping(o["initial_hand"]) for o in rows}

        last = _payouts(game, hands, rules)
        parts = {p: Counter({"opening": last[p] - rules.ante}) for p in players}
        for event in game["events"]:
            if event["event_type"] != "trade":
                continue
            buyer, seller, price = event["buyer"], event["seller"], event["price"]
            suit = Suit(event["suit"])
            hands[buyer] = hands[buyer].with_delta(suit, 1)
            hands[seller] = hands[seller].with_delta(suit, -1)
            current = _payouts(game, hands, rules)
            for p in players:
                delta = current[p] - last[p]
                if p == buyer:
                    parts[p]["buy" if p == event["aggressor"] else "bid"] += delta - price
                elif p == seller:
                    parts[p]["sell" if p == event["aggressor"] else "offer"] += delta + price
                else:
                    parts[p]["other_trades"] += delta
            last = current
        for row in rows:
            p = row["player_id"]
            if parts[p].total() != row["net_profit"] or hands[p].as_dict() != row["final_hand"]:
                raise ValueError("Fill attribution does not reconcile to final holdings and profit")
            totals.setdefault(p, Counter()).update(parts[p])
            counts[p] += 1
    fields = ("opening", "bid", "buy", "offer", "sell", "other_trades")
    return {p: {k: values[k] / counts[p] for k in fields} for p, values in totals.items()}


def _decision_calls(games: list[Row], turns: int) -> dict[str, str]:
    expected: dict[str, str] = {}
    for game in games:
        counts = Counter(d["player_id"] for d in game["decisions"])
        if counts != dict.fromkeys(PLAYERS, turns // 4):
            raise ValueError(f"Unbalanced decisions in {game['game_id']}")
        for decision in game["decisions"]:
            if decision["failure"] or not decision["accepted"]:
                raise ValueError(f"Failed or rejected decision in {game['game_id']}")
            if decision["player_id"] == "astra63":
                key = decision["metadata"]["call_id"]
                if not key or key in expected:
                    raise ValueError("Missing or repeated call ID")
                expected[key] = game["game_id"]
        for outcome in game["outcomes"]:
            calls = turns // 4 if outcome["player_id"] == "astra63" else 0
            if outcome["usage"]["calls"] != calls:
                raise ValueError("Unexpected call count for a seat")
    return expected


def _validate_calls(run: Path, games: list[Row], turns: int) -> None:
    expected = _decision_calls(games, turns)
    replies = {
        d["metadata"]["call_id"]: d["raw_response"]
        for game in games
        for d in game["decisions"]
        if d["player_id"] == "astra63"
    }
    started: dict[str, str] = {}
    attempts: dict[str, str] = {}
    with (run / "calls.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            key = row["call_id"]
            if row["event"] == "returned":
                if (
                    key not in attempts
                    or attempts.pop(key) != row["attempt_id"]
                    or not row["text"]
                    or row["text"] != replies.get(key)
                ):
                    raise ValueError("Unmatched attempt or altered recorded response")
                continue
            if row["event"] != "started":
                raise ValueError("Unexpected event in the Codex subscription journal")
            provider = row["provider"]
            if (
                provider["provider"] != "subscription:codex"
                or provider["model"] != MODEL
                or provider.get("resolved_model") not in (None, MODEL)
                or row["request"]["reasoning_effort"] != "medium"
                or row["player_id"] != "astra63"
                or row["call_id"] in started
            ):
                raise ValueError("Unexpected model, seat, settings or repeated admission")
            started[key] = row["game_id"]
            attempts[key] = row["attempt_id"]
    if attempts or started != expected:
        raise ValueError("Call journal does not match the recorded Astra decisions")
    remaining = expected
    for call in load_call_records(run):
        if call["call_outcome"] != "ok" or remaining.pop(call["call_id"], None) != call["game_id"]:
            raise ValueError("Unusable or unexpected response")
    if remaining:
        raise ValueError("Missing responses")


def summarize(games: list[Row], seeds: list[int]) -> Row:
    profits = matched_profits(games, seeds, {"duel": PLAYERS})
    scores = {p: [mean(profits["duel", s, r][p] for r in range(4)) for s in seeds] for p in PLAYERS}
    gaps = [a - b for a, b in zip(scores["contest"], scores["astra63"], strict=True)]
    draws = np.random.default_rng(20261212).choice(gaps, size=(50_000, len(seeds)))
    lo, hi = np.quantile(draws.mean(axis=1), [0.025, 0.975])
    return {
        "games": len(games),
        "deals": len(seeds),
        "means": {p: mean(values) for p, values in scores.items()},
        "contest_minus_astra": mean(gaps),
        "deal_differences": dict(zip(seeds, gaps, strict=True)),
        "deal_wins": sum(x > 0 for x in gaps),
        "deal_losses": sum(x < 0 for x in gaps),
        "ties": gaps.count(0),
        "exploratory_95pct": [float(lo), float(hi)],
    }


async def verify(run: Path, config_path: Path, *, recompute: bool = False) -> Row:
    config = load_config(config_path)
    m = json.loads((run / "manifest.json").read_bytes())
    turns = config.market.max_decisions
    if (
        not turns
        or turns % 4
        or not config.seat_rotation
        or config.total_games != config.deals * 4
        or config.agent_spec("contest").type not in ("contest", "flow_contest")
        or m["config_hash"] != config.config_hash()
        or m["status"] != "completed"
        or m["git_dirty"] is not False
        or not m["git_sha"]
        or m["void_games"]
        or m["failed_games"]
        or m["scorable_games"] != config.total_games
    ):
        raise ValueError("Expected the frozen, complete Contest match")
    games = list(load_game_records(run))
    _validate_calls(run, games, turns)
    seeds = list(range(config.seed_start, config.seed_start + config.deals))
    result = summarize(games, seeds)
    plan = build_plan(
        populations=[("duel", PLAYERS)],
        deals=config.deals,
        seed_start=config.seed_start,
        rules=config.to_game_config().rules,
    )
    expected = {(p.deal_seed, p.rotation): p for p in plan}
    for game in games:
        planned = expected[game["seed"], game["rotation"]]
        if planned.game_id != game["game_id"] or planned.deal.as_dict() != game["deal"]:
            raise ValueError("Game ID or deal differs from the frozen schedule")
        for outcome in game["outcomes"]:
            if config.agent_spec(outcome["player_id"]).type != outcome["agent_kind"]:
                raise ValueError("Unexpected player type")
        await replay_record(game)
        if recompute:
            await recompute_local(game, config)
    return {
        **result,
        "calls": len(games) * turns // 4,
        "commit": m["git_sha"],
        "recomputed_cpu_decisions": len(games) * turns * 3 // 4 if recompute else 0,
        "chips_per_game": attribution(games, config.to_game_config().rules),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument(
        "--recompute-local", action="store_true", help="Run the original CPU policies offline"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            asyncio.run(verify(args.run, args.config, recompute=args.recompute_local)), indent=2
        )
    )


if __name__ == "__main__":
    main()
