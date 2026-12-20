"""Generate and execute the paired Figgie solver study on the production game engine."""

import argparse
import asyncio
import hashlib
import json
import os
import subprocess
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from typing import Any, TypedDict

import yaml
from scripts.write_run_note import write_note

from figgiebench.agents.registry import build_agent
from figgiebench.engine.config import GameConfig
from figgiebench.engine.game import run_game
from figgiebench.runner.config import BenchmarkConfig
from figgiebench.runner.provenance import implementation_provenance
from figgiebench.runner.rotation import GamePlan, build_plan

type Policy = tuple[str, Mapping[str, object]]
type TableJob = tuple[GamePlan, Mapping[str, Policy], GameConfig]


class TableOutcome(TypedDict):
    seat: int
    profit: int
    cash_flow: int
    majority: int
    cards: int
    goal_cards: int
    maker_fills: int
    taker_fills: int
    rejections: int
    actions: int
    brier: float | None


class TableRow(TypedDict):
    game: str
    seed: int
    population: str
    rotation: int
    goal: str
    outcomes: dict[str, TableOutcome]


class _Population(TypedDict):
    name: str
    agents: list[str]


FIELDS = {
    "retail": ("noise", "seller", "tilt"),
    "liquidity": ("spread", "pickoff", "seller"),
    "informed": ("fundamentalist", "bottom_feeder", "hoarder"),
    "momentum": ("chartist", "spread", "fundamentalist"),
}
POLICIES: dict[str, Policy] = {
    "reference": ("fundamentalist", {}),
    "paper": ("fundamentalist", {"valuation": "paper"}),
    "spread_only": ("spread", {}),
    "pickoff_only": ("pickoff", {}),
    "inventory": ("inventory_solver", {}),
    "hand_only": ("inventory_solver", {"inventory_evidence": False}),
    "no_bonus": ("inventory_solver", {"majority_weight": 0.0}),
    "taker": ("inventory_solver", {"quote_weight": 0.0}),
    "half_bonus": ("inventory_solver", {"majority_weight": 0.5}),
    "price_tilt": ("inventory_solver", {"market_weight": 0.5}),
    "lookahead": ("planner", {"depth": 2}),
    "deep_lookahead": ("planner", {"depth": 4}),
    "adaptive_mm": ("adaptive", {}),
    "no_flow": ("adaptive", {"flow_weight": 0.0}),
    "flow_taker": ("adaptive", {"maker_weight": 0.0}),
}
PHASES = {
    "screen": (761000, 16, 96),
    "confirm": (871000, 64, 96),
    "stress": (981000, 32, 240),
    "mechanism": (1051000, 48, 96),
    "external": (1091000, 64, 96),
    "hybrid_screen": (1291000, 16, 96),
    "hybrid_confirm": (1391000, 48, 96),
}
HYBRIDS: dict[str, Policy] = {
    "online_maker": ("hybrid", {}),
    "fixed_maker": ("hybrid", {"gate": "fixed"}),
    "online_static_prices": ("hybrid", {"flow_weight": 0.0}),
}


def read_rows(directory: Path) -> list[dict[str, Any]]:
    """Read hash-verified JSON objects from either production or native table ledgers."""
    manifest = json.loads((directory / "manifest.json").read_bytes())
    data = (directory / "tables.jsonl").read_bytes()
    if (
        manifest["status"] != "completed"
        or hashlib.sha256(data).hexdigest() != manifest["table_sha256"]
    ):
        raise ValueError(f"Incomplete or modified results in {directory}")
    return [json.loads(line) for line in data.splitlines()]


def screening_scores(screen: Path) -> dict[str, float]:
    rows = read_rows(screen)
    return {
        name: mean(row["outcomes"][name]["profit"] for row in rows if name in row["outcomes"])
        for name in POLICIES
    }


def winners(screen: Path) -> list[str]:
    scores = screening_scores(screen)
    return [
        max((n for n in POLICIES if POLICIES[n][0] in family), key=lambda n: (scores[n], n))
        for family in (("inventory_solver", "planner"), ("adaptive",))
    ]


def study_config(phase: str, directory: Path) -> BenchmarkConfig:
    start, deals, decisions = (2301000, 64, 96) if phase == "composition" else PHASES[phase]
    fields = FIELDS
    candidates = list(POLICIES)
    specs: dict[str, Policy] = {
        **POLICIES,
        "adaptive_rival": ("adaptive", {}),
        "paper_rival": POLICIES["paper"],
    }
    direct = None
    if phase not in ("screen", "composition"):
        inventory, adaptive = winners(directory.parent / "screen")
        candidates = ["reference", inventory, adaptive]
        direct = [inventory, adaptive, "reference", "spread"]
    if phase == "mechanism":
        candidates = ["taker", "private_bonus", "public_card", "private_card"]
        for name, evidence, weight in [
            ("private_bonus", False, 1),
            ("public_card", True, 0),
            ("private_card", False, 0),
        ]:
            specs[name] = (
                "inventory_solver",
                {"quote_weight": 0.0, "inventory_evidence": evidence, "majority_weight": weight},
            )
        direct = None
    if phase == "external":
        scores = screening_scores(directory.parent / "screen")
        champion = max(candidates[1:], key=lambda n: (scores[n], n))
        for preset in ("shark", "sharklive"):
            specs[preset] = ("external_shark", {"preset": preset})
        fields = {
            "shark": ("shark", "fundamentalist", "spread"),
            "sharklive": ("sharklive", "pickoff", "seller"),
        }
        direct = [champion, "shark", "sharklive", "reference"]
    if phase.startswith("hybrid_") or phase == "composition":
        specs.update(HYBRIDS)
        specs.update(
            shark=("external_shark", {"preset": "shark"}),
            sharklive=("external_shark", {"preset": "sharklive"}),
        )
        fields = {
            "retail": FIELDS["retail"],
            "informed": FIELDS["informed"],
            "shark": ("shark", "fundamentalist", "spread"),
            "sharklive": ("sharklive", "pickoff", "seller"),
        }
        candidates = ["taker", "no_flow", *HYBRIDS]
        direct = None
        if phase == "composition":
            candidates = ["taker", "no_flow", "online_static_prices"]
        if phase == "hybrid_confirm":
            dev = read_rows(directory.parent / "hybrid_screen")
            best = max(
                HYBRIDS,
                key=lambda n: (
                    mean(row["outcomes"][n]["profit"] for row in dev if n in row["outcomes"]),
                    n,
                ),
            )
            candidates = ["taker", "no_flow", best]
            direct = [best, "taker", "no_flow", "sharklive"]
    if phase == "stress":
        fields = {
            "pressure": ("hoarder", "tilt", "fundamentalist"),
            "informed_mm": ("adaptive_rival", "paper_rival", "spread"),
        }
    populations: list[_Population] = [
        {"name": f"{field}__{name}", "agents": [name, *opponents]}
        for field, opponents in fields.items()
        for name in candidates
    ]
    if direct:
        populations.append({"name": "direct", "agents": direct})
    ids = sorted({agent for pop in populations for agent in pop["agents"]})
    return BenchmarkConfig.model_validate(
        {
            "name": f"solver-{phase}",
            "seed_start": start,
            "deals": deals,
            "seat_rotation": True,
            "market": {
                "scheduler": "poisson" if phase == "stress" else "round_robin",
                "max_decisions": decisions,
                "round_robin_interval_ms": 2500
                if phase in ("external", "hybrid_screen", "hybrid_confirm", "composition")
                else 500,
            },
            "agents": [
                {
                    "id": name,
                    "type": specs.get(name, (name, {}))[0],
                    "params": specs.get(name, (name, {}))[1],
                }
                for name in ids
            ],
            "populations": populations,
            "notes": "Paired study with runtime seat aliases. See docs/solver-study.md.",
        }
    )


def play(args: TableJob) -> TableRow:
    plan, specs, game_config = args
    agents = [build_agent(f"seat-{i}", *specs[name]) for i, name in enumerate(plan.seating)]
    result = asyncio.run(
        run_game(
            game_id="study-table",
            seed=plan.deal_seed,
            agents=agents,
            config=game_config,
            deal=plan.deal,
        )
    )
    failures = [d.failure for d in result.decisions if d.failure]
    if result.ended_reason == "aborted" or failures:
        raise RuntimeError(f"Invalid table {plan.game_id}: {result.ended_reason}, {failures[:1]}")
    if sum(player.net_profit for player in result.outcomes) != 0:
        raise RuntimeError(f"Settlement failed conservation in {plan.game_id}")
    goal = result.settlement.goal_suit.value
    outcomes: dict[str, TableOutcome] = {}
    for p in result.outcomes:
        decisions = [d for d in result.decisions if d.player_id == p.player_id]
        beliefs = [d.belief for d in decisions if d.belief]
        brier = sum((v - (s == goal)) ** 2 for s, v in beliefs[-1].items()) if beliefs else None
        outcomes[plan.seating[p.seat]] = {
            "seat": p.seat,
            "profit": p.net_profit,
            "cash_flow": p.trading_pnl,
            "majority": p.majority_share,
            "cards": p.card_payout,
            "goal_cards": p.goal_cards,
            "maker_fills": p.stats.trades_as_passive,
            "taker_fills": p.stats.trades_as_aggressor,
            "rejections": p.stats.rejections_total,
            "actions": len(decisions),
            "brier": brier,
        }
    return {
        "game": plan.game_id,
        "seed": plan.deal_seed,
        "population": plan.population,
        "rotation": plan.rotation,
        "goal": goal,
        "outcomes": outcomes,
    }


def write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def run(phase: str, root: Path, workers: int) -> None:
    directory = root / phase
    cfg = study_config(phase, directory)
    directory.mkdir(parents=True, exist_ok=False)
    frozen = directory / "config.yaml"
    frozen.write_text(
        yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
    )
    command = f'python -m scripts.solver_study {phase} --root "{root}" --workers {workers}'
    manifest: dict[str, object] = {
        "config": cfg.model_dump(mode="json"),
        "config_hash": cfg.config_hash(),
        "rerun_command": command,
        "provenance": implementation_provenance(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
        "planned_games": cfg.total_games,
        "completed_games": 0,
        "scorable_games": 0,
        "void_games": 0,
        "status": "running",
    }
    if phase not in ("screen", "composition"):
        manifest["selection_screen_sha256"] = json.loads(
            (root / "screen" / "manifest.json").read_bytes()
        )["table_sha256"]
    if phase == "hybrid_confirm":
        manifest["hybrid_screen_sha256"] = json.loads(
            (root / "hybrid_screen" / "manifest.json").read_bytes()
        )["table_sha256"]
    write_json(directory / "manifest.json", manifest)
    write_note(directory, frozen, f"{phase} phase. Local CPU only, zero provider calls.")
    plans = build_plan(
        populations=[(p.name, p.agents) for p in cfg.populations],
        deals=cfg.deals,
        seed_start=cfg.seed_start,
        rules=cfg.rules.to_engine(),
    )
    specs = {a.id: (a.type, a.params) for a in cfg.agents}
    game_config = cfg.to_game_config()
    digest = hashlib.sha256()
    try:
        with (
            (directory / "tables.jsonl").open("xb") as output,
            ProcessPoolExecutor(workers) as pool,
        ):
            rows = pool.map(play, ((p, specs, game_config) for p in plans), chunksize=8)
            for completed, row in enumerate(rows, start=1):
                data = (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
                output.write(data)
                digest.update(data)
                manifest["completed_games"] = completed
                if completed % 512 == 0:
                    output.flush()
                    print(f"{phase}: {manifest['completed_games']}/{len(plans)}", flush=True)
        if manifest["completed_games"] != cfg.total_games:
            raise RuntimeError("Incomplete study grid")
        manifest["status"] = "completed"
        manifest["scorable_games"] = cfg.total_games
        manifest["table_sha256"] = digest.hexdigest()
    finally:
        if manifest["status"] == "running":
            manifest["status"] = "interrupted"
        write_json(directory / "manifest.json", manifest)
        write_note(directory, frozen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=[*PHASES, "composition"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    run(args.phase, args.root, args.workers)
