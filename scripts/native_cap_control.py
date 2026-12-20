"""Measure the within-native effect of a one-operation turn on the original 32 deals."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml
from scripts.solver_native_challenge import (
    FIRST_SEED,
    LINEUP,
    N_SEEDS,
    TICKS,
    JsonRecord,
    digest,
    encoded,
    native_game,
    summarize,
)
from scripts.solver_study import write_json
from scripts.verify_solver_study import verify_source
from scripts.write_run_note import write_note

from figgiebench.runner.provenance import implementation_provenance

REFERENCE_MANIFEST = "ee7270db9751518821d4675b36eb48d1df24eeae9e6f6f351f97446b54084c71"
REFERENCE_TABLES = "0c49c006ce83d8cea669e6912ec73cd095e3652f6557f2f4397aea7b54737d17"
JOBS = tuple((seed, r) for seed in range(FIRST_SEED, FIRST_SEED + N_SEEDS) for r in range(4))
FOCUS = "taker_minus_sharklive"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archive(root: Path) -> tuple[JsonRecord, list[JsonRecord]]:
    directory = root / "native"
    manifest_path = directory / "manifest.json"
    journal = directory / "tables.jsonl"
    if sha(manifest_path) != REFERENCE_MANIFEST or sha(journal) != REFERENCE_TABLES:
        raise ValueError("Archived reference manifest or table bytes differ from RUN_0059")
    manifest: JsonRecord = json.loads(manifest_path.read_bytes())
    if (
        manifest["status"] != "completed"
        or manifest["table_sha256"] != REFERENCE_TABLES
        or manifest["config_hash"] != digest(manifest["config"])
        or manifest["config"]["max_ops_per_turn"] != 20
    ):
        raise ValueError("Invalid native reference receipts")
    return manifest, [json.loads(line) for line in journal.read_bytes().splitlines()]


def play(job: tuple[int, int]) -> tuple[JsonRecord, str]:
    reference = native_game(job)
    return native_game(job, max_ops_per_turn=1), digest(reference)


def paired_summary(control: list[JsonRecord], reference: list[JsonRecord]) -> JsonRecord:
    differences = []
    for expected, one, twenty in zip(JOBS, control, reference, strict=True):
        if any((row["seed"], row["rotation"]) != expected for row in (one, twenty)):
            raise ValueError("Missing or out-of-order native control table")
        if any(one[k] != twenty[k] for k in ("goal", "deal_hash", "schedule_hash")):
            raise ValueError(f"Native deal or turn order mismatch at {expected}")
        outcomes = {}
        for role in LINEUP:
            left, right = one["outcomes"][role], twenty["outcomes"][role]
            if (
                left["seat"] != right["seat"]
                or left["turns"] != TICKS
                or left["operations"] > TICKS
            ):
                raise ValueError(f"Native seat or operations mismatch at {expected}")
            outcomes[role] = {"seat": left["seat"], "profit": left["profit"] - right["profit"]}
        differences.append({**one, "outcomes": outcomes})
    # Identical seed clusters, rotations, RNG and percentile estimator in all three summaries.
    return {
        "one": summarize(control),
        "twenty": summarize(reference),
        "one_minus_twenty": summarize(differences),
    }


def collect(
    directory: Path, manifest: JsonRecord, reference: list[JsonRecord], workers: int
) -> list[JsonRecord]:
    rows = []
    with ProcessPoolExecutor(workers) as pool, (directory / "tables.jsonl").open("xb") as out:
        for (one, replay_hash), original in zip(pool.map(play, JOBS), reference, strict=True):
            if replay_hash != digest(original):
                raise ValueError(
                    f"Archived 20-operation table failed to reproduce: {one['seed']}, "
                    f"rotation {one['rotation']}"
                )
            out.write(encoded(one))
            out.flush()
            rows.append(one)
            manifest.update(completed_games=len(rows), verified_baseline_replays=len(rows))
            if len(rows) % 16 == 0:
                write_json(directory / "manifest.json", manifest)
                print(f"cap control: {len(rows)}/{len(JOBS)} matched pairs", flush=True)
    return rows


def run(root: Path, workers: int) -> None:
    if workers < 1:
        raise ValueError("Expected a positive worker count")
    original, reference = archive(root)
    directory = root / "native-cap1"
    directory.mkdir(exist_ok=False)
    config = {**original["config"], "max_ops_per_turn": 1}
    frozen = directory / "config.yaml"
    frozen.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    command = f'python -m scripts.native_cap_control --root "{root}" --workers {workers}'
    manifest: JsonRecord = {
        "config": config,
        "config_hash": digest(config),
        "provenance": implementation_provenance(),
        "script_sha256": sha(Path(__file__)),
        "native_runner_sha256": sha(Path(__file__).with_name("solver_native_challenge.py")),
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
        "baseline_manifest_sha256": REFERENCE_MANIFEST,
        "baseline_tables_sha256": REFERENCE_TABLES,
        "rerun_command": command,
        "planned_games": len(JOBS),
        "completed_games": 0,
        "verified_baseline_replays": 0,
        "scorable_games": 0,
        "void_games": 0,
        "status": "running",
    }
    write_json(directory / "manifest.json", manifest)
    write_note(
        directory,
        frozen,
        "Within-native operation cap. 128 intervention games and 128 "
        "20-operation reference verification replays. CPU only, zero provider calls.",
    )
    try:
        rows = collect(directory, manifest, reference, workers)
        result = paired_summary(rows, reference)
        write_json(directory / "summary.json", result)
        manifest.update(status="completed", scorable_games=len(rows), summary_sha256=digest(result))
    except BaseException as exc:
        manifest.update(status="interrupted", interruption=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        journal = directory / "tables.jsonl"
        if journal.is_file():
            manifest["table_sha256"] = sha(journal)
        write_json(directory / "manifest.json", manifest)
        write_note(directory, frozen)


def verified_result(root: Path) -> JsonRecord:
    original, reference = archive(root)
    directory = root / "native-cap1"
    manifest = json.loads((directory / "manifest.json").read_bytes())
    journal = directory / "tables.jsonl"
    result = paired_summary(
        [json.loads(line) for line in journal.read_bytes().splitlines()], reference
    )
    if (
        manifest["status"] != "completed"
        or any(
            manifest[key] != len(JOBS)
            for key in ("planned_games", "completed_games", "scorable_games")
        )
        or manifest["void_games"] != 0
        or manifest["verified_baseline_replays"] != len(JOBS)
        or manifest["config"] != {**original["config"], "max_ops_per_turn": 1}
        or digest(manifest["config"]) != manifest["config_hash"]
        or manifest["baseline_manifest_sha256"] != REFERENCE_MANIFEST
        or manifest["baseline_tables_sha256"] != REFERENCE_TABLES
        or sha(journal) != manifest["table_sha256"]
        or result != json.loads((directory / "summary.json").read_bytes())
        or digest(result) != manifest["summary_sha256"]
    ):
        raise ValueError("Native operation-cap evidence failed verification")
    source = manifest
    if manifest["git_dirty"]:
        replay = root / "release-replay" / "native-cap1"
        source = json.loads((replay / "manifest.json").read_bytes())
        if (
            source["git_dirty"]
            or source["status"] != "completed"
            or any(
                source[k] != manifest[k]
                for k in (
                    "config_hash",
                    "baseline_manifest_sha256",
                    "baseline_tables_sha256",
                    "table_sha256",
                    "summary_sha256",
                    "verified_baseline_replays",
                    "scorable_games",
                    "planned_games",
                    "completed_games",
                    "void_games",
                )
            )
            or sha(replay / "tables.jsonl") != manifest["table_sha256"]
            or digest(json.loads((replay / "summary.json").read_bytes()))
            != manifest["summary_sha256"]
        ):
            raise ValueError("Dirty native control requires a matching clean-source replication")
    verify_source(source, "native_cap_control.py")
    verify_source(source, "solver_native_challenge.py", "native_runner_sha256")
    return result


def render_cap_section(root: Path) -> str:
    result = verified_result(root)
    parts = [
        "<h2>Native operation-cap control</h2><p>32 matched deals, four seat rotations "
        "per deal. Switching every seat from 20 operations to one changes each policy's "
        "opportunity to trade. Changes are in net chips per game. Intervals resample whole "
        "deals and use pointwise 95% coverage.</p><table><thead><tr><th>Policy or profit gap"
        "</th><th>20 operations</th><th>One operation</th><th>Change</th><th>95% interval "
        "for change</th></tr></thead><tbody>"
    ]
    for group in ("paired_profit", "mean_profit"):
        items = result["one_minus_twenty"][group]
        for name in sorted(items, key=lambda x: (x != FOCUS, x)):
            value = items[name]
            label = name.replace("_minus_", " minus ").replace("no_flow", "no-flow")
            if name == FOCUS:
                label += " (primary)"
            style = "30,150,116" if value["mean"] >= 0 else "202,88,75"
            opacity = min(0.65, abs(value["mean"]) / 80)
            parts.append(
                f"<tr><th>{label}</th><td>{result['twenty'][group][name]['mean']:+.2f}</td>"
                f"<td>{result['one'][group][name]['mean']:+.2f}</td>"
                f'<td style="background:rgba({style},{opacity:.2f})">{value["mean"]:+.2f}</td>'
                f"<td>{value['low']:+.2f} to {value['high']:+.2f}</td></tr>"
            )
    return "".join(parts) + "</tbody></table>"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    opts = parser.parse_args()
    run(opts.root, opts.workers)
