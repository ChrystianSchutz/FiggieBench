"""Preregistered native-engine parameter search for RasmusCodes Shark v13.3."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from collections import defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from html import escape
from importlib import import_module
from itertools import product
from pathlib import Path
from types import ModuleType
from typing import TypedDict, cast

import numpy as np
import yaml
from numpy.typing import NDArray
from scripts.solver_native_challenge import (
    OPS,
    TICKS,
    Estimate,
    JsonRecord,
    Upstream,
    digest,
    encoded,
    native_game,
)
from scripts.solver_study import write_json
from scripts.write_run_note import write_note

from figgiebench.agents.algorithmic.external_shark import BLOBS, COMMIT, load_upstream
from figgiebench.agents.algorithmic.shark_presets import OVERRIDES, shark_parameters
from figgiebench.runner.provenance import implementation_provenance

SEEDS = {"dev": (1691000, 8), "holdout": (1791000, 32)}
STOCK = ("shark", "sharklive")
FIELDS = {
    "crowded": ("shark", "sharklive", "sharklive"),
    "counter": ("shark", "sharklive", "counter"),
}
DIRECT = ("sharklive", "hand", "noise")
ROLES = ("focal", "opponent_1", "opponent_2", "opponent_3")

type Lineup = tuple[str, ...]
type Job = tuple[int, int, str, str, Lineup]
type Means = dict[tuple[str, str], NDArray[np.float64]]


class Selection(TypedDict):
    winner: str
    scores: dict[str, float]


class Interval(Estimate):
    level: float


class SearchReport(TypedDict):
    winner: str
    deals: int
    games: int
    primary_contrasts: dict[str, Interval]
    beats_both_on_substitution: bool
    per_field_focal: dict[str, dict[str, Interval]]
    direct_gap_to_sharklive: Interval


def spec_grid(phase: str, winner: str | None) -> list[tuple[str, str, Lineup]]:
    candidates: tuple[str, ...]
    if phase == "dev":
        candidates = (*STOCK, *sorted(OVERRIDES))
    elif phase == "holdout" and winner is not None:
        candidates = (*STOCK, winner)
    else:
        raise ValueError("Expected dev or holdout with a selected winner")
    rows: list[tuple[str, str, Lineup]] = [
        (field, candidate, (candidate, *opponents))
        for field, opponents in FIELDS.items()
        for candidate in candidates
    ]
    if phase == "holdout" and winner is not None:
        rows.append(("direct", winner, (winner, *DIRECT)))
    return rows


def construct(
    specs: Mapping[str, str], role: str, engine: ModuleType, policy: ModuleType
) -> Upstream:
    spec = specs[role]
    if spec in ("counter", "hand", "noise"):
        baselines = import_module(f"{engine.__package__}.bots")
        cls = {
            "counter": baselines.CounterBot,
            "hand": baselines.HandBot,
            "noise": baselines.NoiseBot,
        }
        return cls[spec]()
    return policy.SharkBot(**shark_parameters(spec, policy.SHARK_LIVE))


def play(job: Job, *, ticks: int = TICKS) -> JsonRecord:
    seed, rotation, field, candidate, lineup = job
    row = native_game(
        (seed, rotation),
        ticks=ticks,
        roles=ROLES,
        native_factory=partial(construct, dict(zip(ROLES, lineup, strict=True))),
    )
    return {**row, "field": field, "candidate": candidate, "lineup": lineup}


def focal_seed_means(rows: Sequence[JsonRecord], phase: str, winner: str | None = None) -> Means:
    """Validate the complete paired grid before calculating any comparison."""
    first, count = SEEDS[phase]
    expected = {
        (s, r, field, candidate): lineup
        for s, r in product(range(first, first + count), range(4))
        for field, candidate, lineup in spec_grid(phase, winner)
    }
    pairs: defaultdict[tuple[str, str, int], list[float]] = defaultdict(list)
    paired_hashes: dict[int, tuple[str, str]] = {}
    if len(rows) != len(expected):
        raise ValueError("Incomplete native search grid")
    for row in rows:
        seed, rotation, field, candidate = (
            row[k] for k in ("seed", "rotation", "field", "candidate")
        )
        key = seed, rotation, field, candidate
        if tuple(row["lineup"]) != expected.pop(key, None):
            raise ValueError("Wrong lineup, seed, rotation or duplicate table")
        hashes = row["deal_hash"], row["schedule_hash"]
        if paired_hashes.setdefault(seed, hashes) != hashes:
            raise ValueError("Candidate substitutions must preserve deal and schedule")
        seats = ROLES[rotation:] + ROLES[:rotation]
        if any(row["outcomes"][role]["seat"] != i for i, role in enumerate(seats)):
            raise ValueError("Role did not occupy its assigned seat")
        pairs[field, candidate, seed].append(float(row["outcomes"]["focal"]["profit"]))
    return {
        (field, candidate): np.array(
            [np.mean(pairs[field, candidate, s]) for s in range(first, first + count)]
        )
        for field, candidate, _ in spec_grid(phase, winner)
    }


def average_fields(means: Means, candidate: str) -> NDArray[np.float64]:
    return cast(
        "NDArray[np.float64]", np.mean([means[field, candidate] for field in FIELDS], axis=0)
    )


def choose(means: Means) -> Selection:
    scores = {name: float(average_fields(means, name).mean()) for name in (*STOCK, *OVERRIDES)}
    winner = min(OVERRIDES, key=lambda name: (-scores[name], name))
    return {"winner": winner, "scores": scores}


def interval(data: NDArray[np.float64], samples: NDArray[np.int64], level: float) -> Interval:
    tail = 50 * (1 - level)
    lo, hi = np.percentile(data[samples].mean(axis=1), [tail, 100 - tail])
    return {"mean": float(data.mean()), "low": float(lo), "high": float(hi), "level": level}


def report(rows: Sequence[JsonRecord], winner: str | None) -> SearchReport:
    if winner is None:
        raise ValueError("Holdout requires a frozen winner")
    means = focal_seed_means(rows, "holdout", winner)
    first, n = SEEDS["holdout"]
    samples = np.random.default_rng(7253).integers(n, size=(10_000, n))
    focal = average_fields(means, winner)
    direct = [row for row in rows if row["field"] == "direct"]
    direct_gap = np.array(
        [
            np.mean(
                [
                    row["outcomes"]["focal"]["profit"] - row["outcomes"]["opponent_1"]["profit"]
                    for row in direct
                    if row["seed"] == seed
                ]
            )
            for seed in range(first, first + n)
        ]
    )
    contrasts = {
        rival: interval(focal - average_fields(means, rival), samples, 0.975) for rival in STOCK
    }
    return {
        "winner": winner,
        "deals": n,
        "games": len(rows),
        "primary_contrasts": contrasts,
        "beats_both_on_substitution": all(v["low"] > 0 for v in contrasts.values()),
        "per_field_focal": {
            field: {name: interval(means[field, name], samples, 0.95) for name in (*STOCK, winner)}
            for field in FIELDS
        },
        "direct_gap_to_sharklive": interval(direct_gap, samples, 0.95),
    }


def selected_dev(root: Path) -> tuple[str, JsonRecord]:
    dev = root / "shark-dev"
    manifest = json.loads((dev / "manifest.json").read_bytes())
    journal = (dev / "tables.jsonl").read_bytes()
    selection = json.loads((dev / "selection.json").read_bytes())
    if (
        manifest["status"] != "completed"
        or hashlib.sha256(journal).hexdigest() != manifest["table_sha256"]
        or digest(selection) != manifest["selection_sha256"]
        or digest(manifest["config"]) != manifest["config_hash"]
    ):
        raise ValueError("Dev tables or selection lack a completed matching manifest")
    rows = [json.loads(line) for line in journal.splitlines()]
    if choose(focal_seed_means(rows, "dev")) != selection:
        raise ValueError("Dev selection differs from preregistered rule")
    return selection["winner"], manifest


def render_search_section(root: Path) -> str:
    """Render the two completed stages after verifying their decisions and raw receipts."""
    winner, dev_manifest = selected_dev(root)
    directory = root / "shark-holdout"
    manifest = json.loads((directory / "manifest.json").read_bytes())
    journal = (directory / "tables.jsonl").read_bytes()
    if (
        manifest["status"] != "completed"
        or hashlib.sha256(journal).hexdigest() != manifest["table_sha256"]
        or digest(manifest["config"]) != manifest["config_hash"]
        or manifest["config"]["winner"] != winner
        or manifest["dev_selection_sha256"] != dev_manifest["selection_sha256"]
        or manifest["dev_tables_sha256"] != dev_manifest["table_sha256"]
    ):
        raise ValueError("Holdout lacks matching complete, frozen evidence")
    rows = [json.loads(line) for line in journal.splitlines()]
    result = report(rows, winner)
    if result != json.loads((directory / "summary.json").read_bytes()):
        raise ValueError("Holdout summary does not match table receipts")
    scores = json.loads((root / "shark-dev" / "selection.json").read_bytes())["scores"]
    ranking = sorted(scores, key=lambda name: (-scores[name], name))

    def cell(value: float) -> str:
        rgb = "30,150,116" if value >= 0 else "202,88,75"
        opacity = min(0.62, abs(value) / 55)
        return f'<td style="background:rgba({rgb},{opacity:.2f})">{value:+.2f}</td>'

    def row(label: str, estimate: Interval) -> str:
        return (
            f"<tr><th>{escape(label)}</th>{cell(estimate['mean'])}"
            f"<td>{estimate['low']:+.2f} to {estimate['high']:+.2f}</td></tr>"
        )

    parts = [
        "<h2>Final native parameter search</h2><p>All candidates use the pinned RasmusCodes "
        f"Shark policy. Eight development deals selected <strong>{escape(winner)}</strong>. "
        "The holdout used 32 fresh deals and four seat rotations.</p>",
        "<h3>Development ranking</h3><table><thead><tr><th>Rank</th><th>Preset</th>"
        "<th>Mean net chips</th></tr></thead><tbody>",
    ]
    for i, name in enumerate(ranking, 1):
        label = escape(name) + (" (stock control)" if name in STOCK else "")
        parts.append(f"<tr><td>{i}</td><th>{label}</th>{cell(scores[name])}</tr>")
    parts.append(
        "</tbody></table><h3>Held-out substitutions and direct play</h3><p>Field means "
        "and the direct gap use pointwise 95% intervals. The two pooled substitution gaps "
        "use 97.5% intervals each.</p><table><thead><tr><th>Field or paired contrast</th>"
        "<th>Mean net chips or difference</th><th>Seed-cluster interval</th></tr></thead><tbody>"
    )
    for field, policies in result["per_field_focal"].items():
        parts.extend(row(f"{field} / {name}", estimate) for name, estimate in policies.items())
    parts.extend(
        row(f"Pooled substitution / {winner} minus {name}", estimate)
        for name, estimate in result["primary_contrasts"].items()
    )
    parts.append(row(f"Direct table / {winner} minus SharkLive", result["direct_gap_to_sharklive"]))
    parts.append("</tbody></table>")
    return "".join(parts)


def config(phase: str, winner: str | None) -> JsonRecord:
    first, count = SEEDS[phase]
    return {
        "stage": phase,
        "seed_start": first,
        "deals": count,
        "rotations": 4,
        "upstream_commit": COMMIT,
        "upstream_blobs": BLOBS,
        "ticks": TICKS,
        "max_ops_per_turn": OPS,
        "params_base": "upstream SHARK_LIVE",
        "overrides": OVERRIDES,
        "winner": winner,
        "lineups": spec_grid(phase, winner),
        "stock_controls": STOCK,
        "selection": "Maximize equal-field focal mean across challengers. Break ties by name.",
    }


def run(phase: str, root: Path, workers: int) -> None:
    if workers < 1:
        raise ValueError("Expected at least one worker")
    directory = root / f"shark-{phase}"
    winner, previous = selected_dev(root) if phase == "holdout" else (None, None)
    frozen_config = config(phase, winner)
    first, count = SEEDS[phase]
    grid = spec_grid(phase, winner)
    jobs = [
        (s, r, field, candidate, lineup)
        for s in range(first, first + count)
        for field, candidate, lineup in grid
        for r in range(4)
    ]
    directory.mkdir(parents=True, exist_ok=False)
    frozen = directory / "config.yaml"
    frozen.write_text(yaml.safe_dump(frozen_config, sort_keys=False), encoding="utf-8")
    command = f'python -m scripts.shark_search {phase} --root "{root}" --workers {workers}'
    manifest: JsonRecord = {
        "config": frozen_config,
        "config_hash": digest(frozen_config),
        "provenance": implementation_provenance(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "native_runner_sha256": hashlib.sha256(
            Path(__file__).with_name("solver_native_challenge.py").read_bytes()
        ).hexdigest(),
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
        "rerun_command": command,
        "planned_games": len(jobs),
        "completed_games": 0,
        "scorable_games": 0,
        "void_games": 0,
        "status": "running",
    }
    write_json(directory / "manifest.json", manifest)
    write_note(
        directory, frozen, f"Native Shark parameter {phase}. All bots CPU-local, zero paid calls."
    )
    rows = []
    try:
        _, policy = load_upstream()
        manifest["resolved_params"] = {
            name: asdict(policy.SharkBot(**shark_parameters(name, policy.SHARK_LIVE)).params)
            for name in (*STOCK, *OVERRIDES)
        }
        if previous:
            if (
                manifest["resolved_params"] != previous["resolved_params"]
                or previous["config"]["upstream_blobs"] != BLOBS
                or any(
                    previous[k] != manifest[k] for k in ("native_runner_sha256", "runner_sha256")
                )
            ):
                raise ValueError("Source or effective treatments differ from frozen dev phase")
            manifest["dev_tables_sha256"] = previous["table_sha256"]
            manifest["dev_selection_sha256"] = previous["selection_sha256"]
        write_json(directory / "manifest.json", manifest)
        with ProcessPoolExecutor(workers) as pool, (directory / "tables.jsonl").open("xb") as out:
            for row in pool.map(play, jobs, chunksize=1):
                out.write(encoded(row))
                out.flush()
                rows.append(row)
                manifest["completed_games"] = len(rows)
                if len(rows) % 32 == 0:
                    write_json(directory / "manifest.json", manifest)
                    print(f"{phase}: {len(rows)}/{len(jobs)}", flush=True)
        if phase == "dev":
            result = choose(focal_seed_means(rows, phase))
            write_json(directory / "selection.json", result)
            manifest["selection_sha256"] = digest(result)
        else:
            write_json(directory / "summary.json", report(rows, winner))
        manifest.update(status="completed", scorable_games=len(rows))
    except BaseException as exc:
        manifest.update(status="interrupted", interruption=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        journal = directory / "tables.jsonl"
        if journal.is_file():
            manifest["table_sha256"] = hashlib.sha256(journal.read_bytes()).hexdigest()
        write_json(directory / "manifest.json", manifest)
        write_note(directory, frozen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=SEEDS)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    run(args.phase, args.root, args.workers)
