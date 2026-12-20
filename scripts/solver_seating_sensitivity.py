"""Complete three direct FiggieBench tables over every permutation of the four policies."""

import argparse
import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from html import escape
from itertools import combinations, permutations
from pathlib import Path
from typing import Any, TypedDict, cast

import numpy as np
from scripts.solver_study import TableJob, TableRow, play, read_rows, write_json
from scripts.write_run_note import write_note

from figgiebench.engine.config import Scheduler
from figgiebench.engine.rng import SeedStreams
from figgiebench.runner.config import BenchmarkConfig, load_config
from figgiebench.runner.provenance import implementation_provenance
from figgiebench.runner.rotation import build_plan, rotate

DESIGN = {
    "confirm": (871000, 64, ("taker", "no_flow", "reference", "spread")),
    "external": (1091000, 64, ("taker", "shark", "sharklive", "reference")),
    "hybrid_confirm": (1391000, 48, ("online_static_prices", "taker", "no_flow", "sharklive")),
}
BOOTSTRAP_SEED = 74531
BOOTSTRAP_DRAWS = 10_000

type Seating = tuple[str, ...]
type Grid = dict[tuple[int, Seating], TableRow]


@dataclass
class Field:
    name: str
    config: BenchmarkConfig
    lineup: Seating
    original: Grid
    source_digest: str

    @property
    def seeds(self) -> range:
        return range(self.config.seed_start, self.config.seed_start + self.config.deals)


def _seating(row: TableRow) -> Seating:
    seats = sorted((o["seat"], policy) for policy, o in row["outcomes"].items())
    if [s for s, _ in seats] != [0, 1, 2, 3]:
        raise ValueError(f"Invalid seat assignment in {row['game']}")
    return tuple(policy for _, policy in seats)


def load_field(root: Path, phase: str) -> Field:
    directory = root / phase
    manifest = json.loads((directory / "manifest.json").read_bytes())
    cfg = load_config(directory / "config.yaml")
    first, deals, lineup = DESIGN[phase]
    direct = next(p for p in cfg.populations if p.name == "direct")
    if (
        cfg.config_hash() != manifest["config_hash"]
        or (cfg.seed_start, cfg.deals, tuple(direct.agents)) != (first, deals, lineup)
        or cfg.to_game_config().market.scheduler is not Scheduler.ROUND_ROBIN
        or cfg.market.max_decisions != 96
    ):
        raise ValueError(f"Original config differs from registered design in {phase}")
    original: Grid = {}
    for raw in read_rows(directory):
        if raw["population"] != "direct":
            continue
        row = cast(TableRow, raw)
        key = row["seed"], _seating(row)
        if row["rotation"] not in range(4) or key[1] != rotate(lineup, row["rotation"]):
            raise ValueError(f"Invalid original rotation in {row['game']}")
        if key in original:
            raise ValueError(f"Duplicate original table in {phase}")
        original[key] = row
    field = Field(phase, cfg, lineup, original, manifest["table_sha256"])
    expected = {(s, rotate(lineup, r)) for s in field.seeds for r in range(4)}
    if original.keys() != expected:
        raise ValueError(f"Incomplete original rotations in {phase}")
    return field


def missing_jobs(field: Field) -> Iterator[TableJob]:
    cfg = field.config
    specs = {a.id: (a.type, a.params) for a in cfg.agents}
    game = cfg.to_game_config()
    plans = build_plan(
        populations=[(field.name, field.lineup)],
        deals=cfg.deals,
        seed_start=cfg.seed_start,
        rules=game.rules,
        seat_rotation=False,
    )
    for plan in plans:
        for permutation, seating in enumerate(permutations(field.lineup)):
            if (plan.deal_seed, seating) not in field.original:
                yield (
                    replace(
                        plan,
                        game_id=f"{field.name}-{plan.deal_seed}-p{permutation:02}",
                        rotation=permutation,
                        seating=seating,
                    ),
                    specs,
                    game,
                )


def _move_order(seed: int, seats: Seating) -> list[str]:
    order = list(seats)
    SeedStreams(seed).generator("schedule").shuffle(order)
    return order


def predecessor_counts(seed: int, seating: Seating, turns: int) -> Counter[tuple[str, str]]:
    order = _move_order(seed, seating)
    return Counter((order[(i - 1) % 4], order[i % 4]) for i in range(1, turns))


class Estimate(TypedDict):
    mean: float
    low: float
    high: float


class Contrast(TypedDict):
    first: str
    second: str
    cyclic: Estimate
    full: Estimate
    change: Estimate


class Neighbors(TypedDict):
    first: str
    second: str
    cyclic: int
    full: int


class FieldSummary(TypedDict):
    deals: int
    reused: int
    added: int
    contrasts: list[Contrast]
    predecessors: list[Neighbors]


def paired_estimates(cyclic: Sequence[float], full: Sequence[float]) -> tuple[Estimate, ...]:
    if not cyclic or len(cyclic) != len(full):
        raise ValueError("Unequal or empty paired deal blocks")
    old = np.asarray(cyclic, dtype=float)
    new = np.asarray(full, dtype=float)
    indices = np.random.default_rng(BOOTSTRAP_SEED).integers(
        len(old), size=(BOOTSTRAP_DRAWS, len(old))
    )
    estimates = []
    for vector in (old, new, new - old):
        lo, hi = np.quantile(vector[indices].mean(axis=1), [0.025, 0.975])
        estimates.append(Estimate(mean=float(vector.mean()), low=float(lo), high=float(hi)))
    return tuple(estimates)


def summarize(field: Field, added: Sequence[TableRow]) -> FieldSummary:
    grid = dict(field.original)
    for row in added:
        key = row["seed"], _seating(row)
        if key in grid or row["population"] != field.name:
            raise ValueError(f"Duplicate or misassigned new table in {field.name}")
        grid[key] = row
    seats = list(permutations(field.lineup))
    if grid.keys() != {(s, seating) for s in field.seeds for seating in seats}:
        raise ValueError(f"Incomplete permutation grid in {field.name}")
    cyclic_counts: Counter[tuple[str, str]] = Counter()
    full_counts: Counter[tuple[str, str]] = Counter()
    for (seed, seating), row in grid.items():
        reference = field.original[seed, field.lineup]
        counts = [o["actions"] for o in row["outcomes"].values()]
        if row["goal"] != reference["goal"] or counts != [24] * 4:
            raise ValueError(f"Different goal suit or per-seat turn counts in {row['game']}")
        transitions = predecessor_counts(seed, seating, sum(counts))
        full_counts.update(transitions)
        if (seed, seating) in field.original:
            cyclic_counts.update(transitions)
    contrasts = []
    cycles = [rotate(field.lineup, r) for r in range(4)]

    def gaps(seatings: Sequence[Seating], a: str, b: str) -> list[float]:
        return [
            sum(
                grid[s, t]["outcomes"][a]["profit"] - grid[s, t]["outcomes"][b]["profit"]
                for t in seatings
            )
            / len(seatings)
            for s in field.seeds
        ]

    for first, second in combinations(field.lineup, 2):
        cyclic, full, change = paired_estimates(
            gaps(cycles, first, second), gaps(seats, first, second)
        )
        contrasts.append(
            Contrast(first=first, second=second, cyclic=cyclic, full=full, change=change)
        )
    predecessors = [
        Neighbors(first=a, second=b, cyclic=cyclic_counts[a, b], full=full_counts[a, b])
        for a, b in permutations(field.lineup, 2)
    ]
    return FieldSummary(
        deals=len(field.seeds),
        reused=len(field.original),
        added=len(added),
        contrasts=contrasts,
        predecessors=predecessors,
    )


def _cell(value: Estimate) -> str:
    effect = value["mean"]
    color = "74,175,140" if effect >= 0 else "220,107,90"
    alpha = min(0.60, abs(effect) / 50)
    return (
        f'<td style="background:rgba({color},{alpha:.2f})">{effect:+.2f} '
        f"[{value['low']:+.2f}, {value['high']:+.2f}]</td>"
    )


def render_seating_section(summary: Mapping[str, FieldSummary]) -> str:
    html = [
        "<h2>All 24 seat permutations</h2><p>Within-table chip differences and pointwise 95% "
        "intervals from paired resampling of whole deals. Change compares full seating coverage "
        "with the original four rotations on the same deals.</p>"
    ]
    for name, field in summary.items():
        html.append(
            f"<h3>{escape(name)}</h3><p>{field['deals']} deals, {field['reused']} reused "
            f'and {field["added"]} additional games.</p><div class="scroll"><table><thead>'
            "<tr><th>Pair</th><th>Cyclic gap</th><th>Full gap</th><th>Change</th>"
            "</tr></thead><tbody>"
        )
        for c in field["contrasts"]:
            html.append(
                f"<tr><th>{escape(c['first'])} &minus; {escape(c['second'])}</th>"
                + _cell(c["cyclic"])
                + _cell(c["full"])
                + _cell(c["change"])
                + "</tr>"
            )
        html.append(
            "</tbody></table></div><details><summary>Realized predecessor transitions</summary>"
            "<table><thead><tr><th>Previous → current policy</th><th>Four rotations</th>"
            "<th>All permutations</th></tr></thead><tbody>"
        )
        for predecessor in field["predecessors"]:
            html.append(
                f"<tr><th>{escape(predecessor['first'])} → {escape(predecessor['second'])}</th>"
                f"<td>{predecessor['cyclic']}</td><td>{predecessor['full']}</td></tr>"
            )
        html.append("</tbody></table></details>")
    return "".join(html)


def verified_summary(root: Path) -> dict[str, FieldSummary]:
    """Recompute every estimate from the archived input digests and the augmentation ledger."""
    directory = root / "seating"
    manifest = json.loads((directory / "manifest.json").read_bytes())
    groups: defaultdict[str, list[TableRow]] = defaultdict(list)
    for raw in read_rows(directory):
        groups[raw["population"]].append(cast(TableRow, raw))
    if groups.keys() != DESIGN.keys():
        raise ValueError("Unexpected set of fields in seating ledger")
    summary = {}
    for name in DESIGN:
        field = load_field(root, name)
        stored = manifest["config"][name]
        if (stored["original_sha256"], stored["config_hash"]) != (
            field.source_digest,
            field.config.config_hash(),
        ):
            raise ValueError(f"Seating input changed for {name}")
        summary[name] = summarize(field, groups[name])
    if json.loads((directory / "summary.json").read_bytes()) != summary:
        raise ValueError("Stored seating summary differs from table ledgers")
    return summary


def run(root: Path, workers: int) -> None:
    fields = [load_field(root, name) for name in DESIGN]
    directory = root / "seating"
    directory.mkdir(exist_ok=False)
    config = {
        f.name: {
            "lineup": f.lineup,
            "first_seed": f.seeds.start,
            "deals": len(f.seeds),
            "config_hash": f.config.config_hash(),
            "original_sha256": f.source_digest,
        }
        for f in fields
    }
    command = f'python -m scripts.solver_seating_sensitivity "{root}" --workers {workers}'
    planned = sum(20 * len(f.seeds) for f in fields)
    manifest: dict[str, Any] = {
        "status": "running",
        "planned_games": planned,
        "completed_games": 0,
        "scorable_games": 0,
        "void_games": 0,
        "rerun_command": command,
        "config": config,
        "config_hash": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
        "provenance": implementation_provenance(),
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    write_json(directory / "manifest.json", manifest)
    write_note(
        directory,
        purpose="Exhaustive direct seating test. CPU only, zero provider calls. "
        "Reuse 704 original tables, add 3520 new. Verify all 24 seats per deal, then report "
        "all within-table contrasts and actual predecessor counts under the frozen protocol.",
    )
    digest = hashlib.sha256()
    rows: defaultdict[str, list[TableRow]] = defaultdict(list)
    jobs = (job for f in fields for job in missing_jobs(f))
    try:
        with (directory / "tables.jsonl").open("xb") as fp, ProcessPoolExecutor(workers) as pool:
            for row in pool.map(play, jobs, chunksize=4):
                line = (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
                fp.write(line)
                digest.update(line)
                rows[row["population"]].append(row)
                manifest["completed_games"] += 1
        summary = {f.name: summarize(f, rows[f.name]) for f in fields}
        write_json(directory / "summary.json", summary)
        manifest.update(status="completed", scorable_games=planned, table_sha256=digest.hexdigest())
    finally:
        if manifest["status"] == "running":
            manifest["status"] = "interrupted"
        write_json(directory / "manifest.json", manifest)
        write_note(directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    run(args.root, args.workers)
