"""Verify matching model qualifications and their full bills before a staged league."""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

import httpx
import orjson
import yaml
from dotenv import load_dotenv

from figgiebench.cli.main import (
    _analyze_and_write,
    _git_state,
    _preflight_cost_projection,
    _prepare_resume,
)
from figgiebench.runner.artifacts import (
    RunWriter,
    load_call_records,
    load_game_records,
    record_status,
)
from figgiebench.runner.config import BenchmarkConfig, load_config
from figgiebench.runner.provenance import implementation_provenance
from figgiebench.runner.quality import check_quality
from figgiebench.runner.routes import capture_routes
from figgiebench.runner.tournament import BenchmarkRunner


def _subset_quality(
    directory: Path, selected: list[str], config: BenchmarkConfig
) -> dict[str, Any]:
    """Preserve the canonical failed gate when checking an explicitly selected subset."""
    quality_path = directory / "quality.json"
    original = quality_path.read_bytes() if quality_path.exists() else None
    try:
        result = check_quality(directory, selected, config.preflight.quality)
        manifest = orjson.loads((directory / "manifest.json").read_bytes())
        if manifest["status"] == "stopped" and _selected_completed(directory, selected, manifest):
            # All planned games of these selected treatments completed. A failure
            # in another population cannot turn their complete sample into a void.
            result["failures"] = [
                f
                for f in result["failures"]
                if f
                not in {
                    "run did not complete all games without voids",
                    "unresolved calls remain in the durable journal",
                }
            ]
            result["passed"] = not result["failures"]
            result["scope"] = "All planned games of selected treatments completed; parent stopped"
        return result
    finally:
        if original is None:
            quality_path.unlink(missing_ok=True)
        else:
            quality_path.write_bytes(original)


def _selected_completed(directory: Path, selected: list[str], manifest: dict[str, Any]) -> bool:
    source = BenchmarkConfig.model_validate(manifest["config"])
    plans = BenchmarkRunner(source).plan()
    expected = {p.game_id for p in plans if set(selected) & set(p.seating)}
    records = list(load_game_records(directory))
    complete = {r["game_id"] for r in records if record_status(r)[0] is None}
    return bool(expected) and expected <= complete


def qualification(  # noqa: PLR0912, PLR0915 - independent admission guards before any call
    config: BenchmarkConfig, selections: list[tuple[Path, list[str]]]
) -> dict[str, Any]:
    """Require complete exact selected treatments and reserve excluded ambiguous bills."""
    provenance = implementation_provenance()
    if config.budget.max_calls is None or config.budget.max_cost_usd is None:
        raise ValueError("Staged execution requires finite registered call and dollar caps")
    models = {a.id: a for a in config.agents if a.type == "llm"}
    observed: dict[str, Any] = {}
    sources = []
    total_cost = 0.0
    total_calls = 0
    unknown_calls = 0
    reserved_cost = 0.0
    seen = set()
    for directory, selected in selections:
        if directory.resolve() in seen:
            raise ValueError("A qualification directory may be charged only once")
        seen.add(directory.resolve())
        manifest = orjson.loads((directory / "manifest.json").read_bytes())
        if manifest["status"] not in {"completed", "stopped"} or manifest["git_dirty"] is not False:
            raise ValueError("Qualification must be closed and generated from clean source")
        source_config = BenchmarkConfig.model_validate(manifest["config"])
        if source_config.config_hash() != manifest["config_hash"]:
            raise ValueError("Qualification config hash mismatch")
        billing = directory / "billing.json"
        if billing.exists() and orjson.loads(billing.read_bytes()).get("unresolved_calls"):
            raise ValueError("Qualification has unresolved in-flight calls")
        for field in ("source_sha256", "dependencies", "python", "prompt_files"):
            if manifest["provenance"][field] != provenance[field]:
                raise ValueError(f"Qualification implementation mismatch: {field}")
        if len(set(selected)) != len(selected):
            raise ValueError("Select unique agent IDs per qualification")
        if (
            selected
            and manifest["status"] == "stopped"
            and not _selected_completed(directory, selected, manifest)
        ):
            raise ValueError("Stopped parent has incomplete selected treatment games")
        specs = {a["id"]: a for a in manifest["config"]["agents"]}
        for agent in selected:
            if agent not in models or agent in observed or agent not in specs:
                raise ValueError("Missing, duplicate or unregistered qualifying model")
            current = models[agent].model_dump(mode="json")
            if specs[agent] != current:
                raise ValueError(f"Changed model/provider/prompt/settings for {agent}")
            if manifest["config"]["rules"] != config.rules.model_dump(mode="json"):
                raise ValueError("Qualification rules mismatch")
            if manifest["config"]["market"] != config.market.model_dump(mode="json"):
                raise ValueError("Qualification market mismatch")
        records = load_call_records(directory)
        if any(r["cost_usd"] is None and r["player_id"] in selected for r in records):
            raise ValueError("Unknown billing for a selected qualifying treatment")
        unknown = sum(r["cost_usd"] is None for r in records)
        reservation = manifest.get("budget", {}).get("limits", {}).get("max_call_cost_usd")
        if unknown and (not reservation or not math.isfinite(reservation)):
            raise ValueError("Unknown billing cannot be reserved conservatively")
        phase_reserved = unknown * (reservation or 0)
        phase_cost = sum(r["cost_usd"] or 0 for r in records)
        total_cost += phase_cost
        reserved_cost += phase_reserved
        unknown_calls += unknown
        total_calls += len(records)
        # The canonical all-model gate remains unchanged. Subset qualification is
        # saved separately and never overwrites the original failed sample.
        quality: dict[str, Any] = (
            _subset_quality(directory, selected, config)
            if selected
            else {"passed": True, "models": {}, "scope": "Accounting only; not qualifying evidence"}
        )
        if not quality["passed"]:
            raise ValueError(f"Qualification rejected: {quality['failures']}")
        observed.update(quality["models"])
        sources.append(
            {
                "directory": str(directory),
                "selected_models": selected,
                "config_hash": manifest["config_hash"],
                "all_phase_cost_usd": phase_cost,
                "unselected_unknown_calls": unknown,
                "unselected_unknown_reserved_usd": phase_reserved,
                "quality": quality,
            }
        )
    if set(observed) != set(models):
        raise ValueError("Every final model must have an exact qualifying treatment")
    # Round up for budget restoration; never silently lose fractional charges.
    spend = math.ceil((total_cost + reserved_cost) * 1_000_000) / 1_000_000
    projection = _preflight_cost_projection(config, {"models": observed}, {"spent_usd": spend})
    if not projection["passed"]:
        raise ValueError("Observed forecast including all qualification bills exceeds allowance")
    if total_calls >= config.budget.max_calls or spend >= config.budget.max_cost_usd:
        raise ValueError("Qualification exhausted the registered execution allowance")
    return {
        "passed": True,
        "sources": sources,
        "models": observed,
        "spent_usd": spend,
        "known_cost_usd": total_cost,
        "unselected_unknown_calls": unknown_calls,
        "unselected_unknown_reserved_usd": reserved_cost,
        "calls": total_calls,
        "cost_projection": projection,
        "selection_rule": "Exact treatment and quality, never qualification profit. "
        "Newly qualified models may face fixed bots; forecast is planning evidence only.",
        "registered_config_hash": config.config_hash(),
    }


def _free_quota(
    config: BenchmarkConfig, directory: Path, skip: frozenset[str] = frozenset()
) -> None:
    free = [
        a for a in config.agents if a.params.get("provider", {}).get("model", "").endswith(":free")
    ]
    if not free:
        return
    plans = [p for p in BenchmarkRunner(config).plan() if p.game_id not in skip]
    requested = sum(a.id in plan.seating for a in free for plan in plans) * math.ceil(
        (config.market.max_decisions or 0) / config.rules.num_players
    )
    environment = free[0].params["provider"].get("api_key_env", "OPENROUTER_API_KEY")
    response = httpx.get(
        "https://openrouter.ai/api/v1/key",
        timeout=30,
        headers={"Authorization": "Bearer " + os.environ[environment]},
    )
    response.raise_for_status()
    quota = response.json()["data"].get("free_model_daily_requests")
    if not quota or quota.get("remaining", 0) < requested:
        raise ValueError("Verified free-model quota cannot cover the planned final requests")
    filename = f"free-quota-resume-{len(skip)}.json" if skip else "free-quota.json"
    (directory / filename).write_bytes(orjson.dumps({"quota": quota, "planned": requested}))


def _verified_cost(data: dict[str, Any], generation: str) -> float | None:
    value = data.get("total_cost")
    if data.get("id") != generation or data.get("is_byok") is not False:
        return None
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        return None
    return float(value) if math.isfinite(value) and value >= 0 else None


def recover_unknown_bills(directory: Path) -> bool:
    """Keep raw failures; append verified costs. A 404 or ambiguous attempt stays unknown."""
    load_dotenv(".env", override=False)
    manifest = orjson.loads((directory / "manifest.json").read_bytes())
    if manifest["status"] not in {"stopped", "interrupted"}:
        return False
    pending = [r for r in load_call_records(directory) if r["cost_usd"] is None]
    if not pending:
        return True
    agents = {a["id"]: a for a in manifest["config"]["agents"]}
    returns = {}
    for line in (directory / "calls.jsonl").read_bytes().splitlines():
        row = orjson.loads(line)
        if row.get("event") == "returned":
            returns[row["call_id"]] = row
    receipts = directory / "receipt-recovery"
    receipts.mkdir(exist_ok=True)
    writer = RunWriter(directory)
    with httpx.Client(timeout=30) as client:
        for call in pending:
            row = returns.get(call["call_id"], {})
            generation = row.get("response_metadata", {}).get("response_id")
            provider = agents[call["player_id"]]["params"].get("provider", {})
            if (
                not generation
                or row.get("usage", {}).get("attempts") != 1
                or provider.get("type") not in {"openrouter", "openrouter_decisions"}
            ):
                return False
            environment = provider.get("api_key_env", "OPENROUTER_API_KEY")
            response = client.get(
                "https://openrouter.ai/api/v1/generation",
                params={"id": generation},
                headers={"Authorization": "Bearer " + os.environ[environment]},
            )
            receipt = receipts / f"{call['call_id']}-{time.time_ns()}.json"
            receipt.write_bytes(
                orjson.dumps(
                    {"status": response.status_code, "body": response.json()},
                    option=orjson.OPT_INDENT_2,
                )
            )
            if response.status_code != 200:
                return False
            cost = _verified_cost(response.json().get("data", {}), generation)
            if cost is None:
                return False
            writer.reconcile_call(call["call_id"], cost, evidence=str(receipt))
    return not any(r["cost_usd"] is None for r in load_call_records(directory))


def await_verified_bills(directory: Path, polls: int = 20) -> bool:
    """Make bounded receipt checks with 30-second pauses; no model calls meanwhile."""
    for attempt in range(polls):
        if (directory / "STOP_REQUESTED").exists():
            return False
        try:
            if recover_unknown_bills(directory):
                return True
        except httpx.HTTPError:
            pass
        if attempt + 1 < polls:
            print("Waiting for an authenticated receipt; model spending remains halted", flush=True)
            time.sleep(30)
    return False


async def _watch_run(runner: BenchmarkRunner, directory: Path) -> None:
    """Stop new paid requests on an explicit stop or the first mandatory truncation."""
    offset = 0
    partial = b""
    journal = directory / "calls.jsonl"
    while True:
        if (directory / "STOP_REQUESTED").exists():
            await runner.budget.abort("operator stop requested; draining active calls")
            return
        if journal.exists():
            with journal.open("rb") as handle:
                handle.seek(offset)
                partial += handle.read()
                offset = handle.tell()
            lines = partial.split(b"\n")
            partial = lines.pop()
            for line in lines:
                try:
                    row = orjson.loads(line)
                except orjson.JSONDecodeError:
                    await runner.budget.abort(
                        "unreadable durable journal; stop before further spend"
                    )
                    return
                if (
                    row.get("event") == "returned"
                    and row.get("usage", {}).get("outcome") == "truncated"
                ):
                    await runner.budget.abort(
                        "mandatory zero-truncation gate failed; draining active calls"
                    )
                    return
        await asyncio.sleep(1)


async def _run_watched(
    runner: BenchmarkRunner, writer: RunWriter, directory: Path, skip: frozenset[str] = frozenset()
) -> None:
    watcher = asyncio.create_task(_watch_run(runner, directory))
    try:
        await runner.run(sink=writer, skip=skip)
    finally:
        watcher.cancel()
        with suppress(asyncio.CancelledError):
            await watcher


def resume_checked(
    config: BenchmarkConfig, directory: Path, note_command: list[str]
) -> tuple[BenchmarkRunner, RunWriter]:
    """Resume the exact frozen experiment after pricing every pending call."""
    sha, dirty = _git_state()
    if dirty is not False or not sha or (directory / "STOP_REQUESTED").exists():
        raise ValueError("Clean source and no operator stop required for paid resume")
    if not await_verified_bills(directory):
        raise ValueError("Billing still ambiguous; no resumed model calls")
    capture_routes(config, directory)
    runner = BenchmarkRunner(config, git_sha=sha, git_dirty=False)
    writer = RunWriter(directory)
    skip = _prepare_resume(writer, runner)
    llms = {a.id for a in config.agents if a.type == "llm"}
    remaining = sum(len(llms & set(p.seating)) for p in runner.plan() if p.game_id not in skip)
    remaining *= math.ceil((config.market.max_decisions or 0) / config.rules.num_players)
    if config.budget.max_calls is None or remaining + runner.budget.calls > config.budget.max_calls:
        raise ValueError("Frozen call ceiling cannot cover replayed and remaining tables")
    if runner.budget.halt_reason:
        raise ValueError("Frozen execution budget exhausted")
    _free_quota(config, directory, skip)
    writer.start(runner.outcome.manifest(), resume=True)
    subprocess.run(note_command, check=True)
    try:
        asyncio.run(_run_watched(runner, writer, directory, skip))
    except KeyboardInterrupt:
        runner.outcome.interrupted = True
    writer.finalize(runner.outcome.manifest())
    subprocess.run(note_command, check=True)
    return runner, writer


def execute(  # noqa: PLR0915 - qualified execution, bounded recovery and final gates
    config: BenchmarkConfig, admission: dict[str, Any], directory: Path, frozen: Path
) -> None:
    """Carry all qualification spend into the hard budget and check final quality."""
    sha, dirty = _git_state()
    if dirty is not False or not sha:
        raise ValueError("Clean source commit required before paid execution")
    if (
        admission.get("passed") is not True
        or admission.get("registered_config_hash") != config.config_hash()
    ):
        raise ValueError("Execution requires admission for this exact registered configuration")
    payload = config.model_dump(mode="json")
    payload["preflight"]["enabled"] = False
    payload["notes"] += " Staged exact-treatment qualifications in admission.json; all their "
    payload["notes"] += "charges carried into this budget. Final quality checked independently."
    final = BenchmarkConfig.model_validate(payload)
    if (directory / "manifest.json").exists():
        raise ValueError("Refusing to overwrite an existing final experiment")
    frozen.parent.mkdir(parents=True, exist_ok=True)
    frozen.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    directory.mkdir(parents=True, exist_ok=True)
    capture_routes(final, directory)
    _free_quota(final, directory)
    (directory / "admission.json").write_bytes(orjson.dumps(admission, option=orjson.OPT_INDENT_2))
    (directory / "cost-projection.json").write_bytes(
        orjson.dumps(admission["cost_projection"], option=orjson.OPT_INDENT_2)
    )
    runner = BenchmarkRunner(final, git_sha=sha, git_dirty=dirty)
    carry = {
        "spent_usd": admission["spent_usd"],
        "calls": admission["calls"],
        "priced_calls": admission["calls"] - admission["unselected_unknown_calls"],
        "unpriced_calls": admission["unselected_unknown_calls"],
        "games": 0,
    }
    runner.budget_carryover = carry
    runner.outcome.budget_carryover = carry
    runner.budget.restore(**carry)
    writer = RunWriter(directory)
    writer.start(runner.outcome.manifest())
    note_command = [
        sys.executable,
        "scripts/write_run_note.py",
        str(directory),
        "--config",
        str(frozen),
        "--purpose",
        "Final league after staged matching "
        "qualifications; all qualifying phase costs carried into its hard budget",
    ]
    subprocess.run(note_command, check=True)
    print(
        f"Staged league: {final.total_games} games; "
        f"qualification carryover ${carry['spent_usd']:.6f}",
        flush=True,
    )
    interrupted = False
    try:
        asyncio.run(_run_watched(runner, writer, directory))
    except KeyboardInterrupt:
        interrupted = True
        runner.outcome.interrupted = True
    writer.finalize(runner.outcome.manifest())
    for recovery in range(2):
        if interrupted or runner.budget.halt_reason != (
            "unknown call cost: reconcile provider billing before continuing"
        ):
            break
        print(f"Receipt-verified recovery {recovery + 1}/2; same frozen allowance", flush=True)
        try:
            runner, writer = resume_checked(final, directory, note_command)
        except ValueError as exc:
            print(f"Recovery blocked: {exc}", flush=True)
            break
        interrupted = runner.outcome.interrupted
    quality = check_quality(directory, list(admission["models"]), config.preflight.quality)
    subprocess.run(note_command, check=True)
    if writer.scorable_games and quality["passed"] and runner.outcome.status == "completed":
        try:
            _analyze_and_write(
                directory,
                bootstrap_samples=final.evaluation.bootstrap_samples,
                confidence_level=final.evaluation.confidence_level,
            )
        except ValueError as exc:
            print(f"No admitted ranking: {exc}", flush=True)
    print("Final quality:", quality["passed"], quality["failures"], flush=True)
    if interrupted or not quality["passed"]:
        raise SystemExit(3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--qualification",
        action="append",
        required=True,
        help="RUN_DIR=agent1,agent2; RUN_DIR=- charges an excluded phase only (each once)",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frozen-config", type=Path, required=True)
    parser.add_argument("--execute", action="store_true", help="Without this flag, no model calls")
    args = parser.parse_args()
    selected = []
    for value in args.qualification:
        path, models = value.rsplit("=", 1)
        selected.append((Path(path), [] if models == "-" else models.split(",")))
    config = load_config(args.config)
    admitted = qualification(config, selected)
    print(
        "Admission passed; guarded projection USD",
        admitted["cost_projection"]["guarded_total_cost_usd"],
    )
    if args.execute:
        execute(config, admitted, args.output, args.frozen_config)
