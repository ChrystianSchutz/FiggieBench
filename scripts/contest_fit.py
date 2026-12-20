"""Rank the Contest training grid or replay a paired CPU comparison."""

import argparse
import asyncio
import json
from collections.abc import Iterator
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
from scripts.challenger_report import matched_profits

from figgiebench.runner.artifacts import load_game_records
from figgiebench.runner.config import load_config
from figgiebench.runner.replay import replay_record
from figgiebench.runner.rotation import build_plan

GRID = Path(__file__).resolve().parents[1] / "configs" / "benchmark" / "contest-fit.yaml"
METRICS = ("Profit", "Brier", "Final Brier", "Cash flow", "Goal payout", "Majority")
type Scores = dict[tuple[str, int, int], list[float]]
type Summary = dict[str, list[float]]
FIELDS = ("retail", "informed", "makers")


def paired_summary(scores: Scores, seeds: list[int]) -> dict[str, list[float]]:
    """Average rotations first, then resample the same deals in both arms."""
    arms = [
        np.array([[scores[t, s, r] for r in range(4)] for s in seeds]).mean(axis=1)
        for t in ("baseline", "flow")
    ]
    delta = arms[1] - arms[0]
    draw = np.random.default_rng(20261212).integers(len(seeds), size=(10_000, len(seeds)))
    result = {}
    for i, label in enumerate(METRICS):
        changes = delta[:, i]
        lo, hi = np.quantile(changes[draw].mean(axis=1), [0.025, 0.975])
        result[label] = [float(a[:, i].mean()) for a in arms] + [
            float(changes.mean()),
            float(lo),
            float(hi),
        ]
    return result


def focal_scores(game: dict[str, Any], player: str, turns: int) -> list[float]:
    """Check all four seats and score only the designated focal player."""
    if any(row["usage"]["calls"] for row in game["outcomes"]):
        raise ValueError("Expected CPU opponents only")
    decisions = game["decisions"]
    if len(decisions) != turns or any(d["failure"] or not d["accepted"] for d in decisions):
        raise ValueError("Incomplete or rejected decisions")
    row = next(o for o in game["outcomes"] if o["player_id"] == player)
    losses = [
        sum((v - int(suit == game["goal_suit"])) ** 2 for suit, v in d["belief"].items())
        for d in decisions
        if d["player_id"] == player
    ]
    if len(losses) * 4 != turns:
        raise ValueError("Unbalanced focal decisions")
    return [
        row["net_profit"],
        mean(losses),
        losses[-1],
        row["trading_pnl"],
        row["card_payout"],
        row["majority_share"],
    ]


async def _verified_scores(
    run: Path, config_path: Path, pairs: list[tuple[str, str]]
) -> tuple[Scores, list[int]]:
    """Require the scheduled deals, common opponents and valid replays."""
    cfg = load_config(config_path)
    m = json.loads((run / "manifest.json").read_bytes())
    tables = {p.name: tuple(p.agents) for p in cfg.populations}
    turns = cfg.market.max_decisions
    if (
        not turns
        or not cfg.seat_rotation
        or cfg.total_games != cfg.deals * 8 * len(pairs)
        or set(tables) != {name for pair in pairs for name in pair}
        or any(tables[a][1:] != tables[b][1:] or tables[a][0] == tables[b][0] for a, b in pairs)
        or m["config_hash"] != cfg.config_hash()
        or m["status"] != "completed"
        or m["git_dirty"] is not False
        or not m["git_sha"]
        or m["void_games"]
        or m["failed_games"]
        or m["scorable_games"] != cfg.total_games
    ):
        raise ValueError("Expected a complete paired CPU experiment with common opponents")
    seeds = list(range(cfg.seed_start, cfg.seed_start + cfg.deals))
    plan = build_plan(
        populations=list(tables.items()),
        deals=cfg.deals,
        seed_start=cfg.seed_start,
        rules=cfg.to_game_config().rules,
    )
    expected = {(p.population, p.deal_seed, p.rotation): p for p in plan}
    scores: Scores = {}

    def checked(budget: int) -> Iterator[dict[str, Any]]:
        for game in load_game_records(run):
            key = game["population"], game["seed"], game["rotation"]
            p = expected.get(key)
            if p is None or game["game_id"] != p.game_id or game["deal"] != p.deal.as_dict():
                raise ValueError("Game or deal differs from the frozen schedule")
            scores[key] = focal_scores(game, tables[p.population][0], budget)
            yield game

    matched_profits(checked(turns), seeds, tables)
    for game in load_game_records(run):
        await replay_record(game)
    return scores, seeds


async def compare(run: Path, config_path: Path) -> Summary:
    """Summarize a paired CPU experiment against one group of opponents."""
    scores, seeds = await _verified_scores(run, config_path, [("baseline", "flow")])
    return paired_summary(scores, seeds)


def field_summary(by_turns: dict[int, Scores], seeds: list[int]) -> dict[str, Summary]:
    """Keep the same seed together across both horizons and every opponent mix."""
    if set(by_turns) != {32, 48}:
        raise ValueError("Both horizons are required")
    result = {}
    arms = {"baseline": "control", "flow": "treatment"}
    pooled: Scores = {}
    for turns, scores in by_turns.items():
        for field in FIELDS:
            pair = {
                (arm, seed, r): scores[f"{field}-{player}", seed, r]
                for arm, player in arms.items()
                for seed in seeds
                for r in range(4)
            }
            result[f"{field}-{turns}"] = paired_summary(pair, seeds)
            for key, values in pair.items():
                total = pooled.setdefault(key, [0.0] * len(METRICS))
                for i, value in enumerate(values):
                    total[i] += value
    result["overall"] = paired_summary(
        {key: [x / len(result) for x in values] for key, values in pooled.items()}, seeds
    )
    return result


async def compare_fields(short: Path, long: Path, *, ablation: bool = False) -> dict[str, Summary]:
    """Compare the two policies over both frozen schedules."""
    pairs = [(f"{f}-control", f"{f}-treatment") for f in FIELDS]
    study = "ablation" if ablation else "fields"
    configs = [GRID.with_name(f"contest-{study}-{t}.yaml") for t in (32, 48)]
    a, b = [load_config(path) for path in configs]
    if ablation:
        control = a.agent_spec("control").params
        treatment = a.agent_spec("treatment").params
        if control.get("fitted") is not False or control | {"fitted": True} != treatment:
            raise ValueError("Only fitted may differ in the ablation")
    if (
        (a.market.max_decisions, b.market.max_decisions) != (32, 48)
        or a.agents != b.agents
        or a.populations != b.populations
        or a.to_game_config().rules != b.to_game_config().rules
        or any(p.agents[0] != p.name.split("-")[-1] for p in a.populations)
    ):
        raise ValueError("Mismatched field protocols")
    first, seeds = await _verified_scores(short, configs[0], pairs)
    second, other = await _verified_scores(long, configs[1], pairs)
    if seeds != other:
        raise ValueError("Both horizons must use the same cards")
    return field_summary({32: first, 48: second}, seeds)


def rank_grid(run: Path, config_path: Path = GRID) -> list[dict[str, Any]]:
    config = load_config(config_path)
    manifest = json.loads((run / "manifest.json").read_bytes())
    if (
        manifest["status"] != "completed"
        or manifest["config_hash"] != config.config_hash()
        or manifest["scorable_games"] != config.total_games
        or manifest["void_games"]
        or manifest["failed_games"]
        or manifest["git_dirty"] is not False
        or not manifest["git_sha"]
    ):
        raise ValueError("Expected the complete, frozen Contest training grid")
    tables = {p.name: tuple(p.agents) for p in config.populations}
    if len({seats[1:] for seats in tables.values()}) != 1 or len(
        {seats[0] for seats in tables.values()}
    ) != len(tables):
        raise ValueError("Expected distinct candidates and common opponents")
    seeds = list(range(config.seed_start, config.seed_start + config.deals))
    profits = matched_profits(load_game_records(run), seeds, tables)
    results = []
    for pop, seats in tables.items():
        focal = seats[0]
        per_deal = [mean(profits[pop, s, r][focal] for r in range(4)) for s in seeds]
        results.append(
            {
                "id": focal,
                "params": config.agent_spec(focal).params,
                "profit": mean(per_deal),
                "per_deal": per_deal,
            }
        )
    return sorted(results, key=lambda row: (-row["profit"], row["id"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--paired", type=Path, metavar="CONFIG", help="Verify a two-arm CPU run")
    group.add_argument("--grid", type=Path, default=GRID, metavar="CONFIG")
    group.add_argument("--fields", type=Path, metavar="LONG_RUN", help="Pair 32- and 48-turn runs")
    group.add_argument("--ablation", type=Path, metavar="LONG_RUN", help="Isolate fitted signals")
    args = parser.parse_args()
    if args.fields or args.ablation:
        study = compare_fields(args.run, args.fields or args.ablation, ablation=bool(args.ablation))
        print(json.dumps(asyncio.run(study), indent=2))
        return
    if args.paired:
        print(json.dumps(asyncio.run(compare(args.run, args.paired)), indent=2))
        return
    ranked = rank_grid(args.run, args.grid)
    (args.run / "ranking.json").write_text(json.dumps(ranked, indent=2), encoding="utf-8")
    for row in ranked:
        print(f"{row['id']}  {row['profit']:+.3f}  {row['params']}")


if __name__ == "__main__":
    main()
