"""A paid final run is admitted only after a clean, sufficiently sized reliability gate."""

from __future__ import annotations

from pathlib import Path

import orjson
import pytest
from typer.testing import CliRunner

from figgiebench.cli import main
from figgiebench.providers.base import LLMRequest, LLMResponse
from figgiebench.runner.artifacts import RunWriter
from figgiebench.runner.config import QualitySpec
from figgiebench.runner.quality import check_quality
from figgiebench.runner.tournament import BenchmarkRunner
from figgiebench.telemetry.usage import CallOutcome, TokenUsage
from tests.integration.test_run_integrity import llm_config

pytestmark = pytest.mark.integration


async def _clean_sample(path: Path) -> RunWriter:
    runner = BenchmarkRunner(
        llm_config().model_copy(update={"deals": 1}), git_sha="tested", git_dirty=False
    )
    writer = RunWriter(path)
    writer.start(runner.outcome.manifest())
    outcome = await runner.run(sink=writer)
    writer.finalize(outcome.manifest())
    return writer


async def test_gate_requires_overall_validity_and_a_minimum_sample(tmp_path: Path):
    writer = await _clean_sample(tmp_path / "run")
    gate = check_quality(writer.path, ["model"], QualitySpec(min_calls_per_model=30))
    assert gate["passed"]
    assert gate["models"]["model"]["calls"] == 40
    assert not check_quality(writer.path, ["model"], QualitySpec(min_calls_per_model=100))["passed"]


async def test_dirty_results_cannot_pass_the_gate(tmp_path: Path):
    writer = await _clean_sample(tmp_path / "run")
    manifest_path = writer.path / "manifest.json"
    manifest = orjson.loads(manifest_path.read_bytes())
    manifest["git_dirty"] = True
    manifest_path.write_bytes(orjson.dumps(manifest))
    assert not check_quality(writer.path, ["model"], QualitySpec())["passed"]


def test_automatic_preflight_carries_spend_and_uses_disjoint_seeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(main, "_git_state", lambda: ("tested", False))
    payload = llm_config().model_dump(mode="json")
    payload["deals"] = 1
    payload["preflight"] = {
        "enabled": True,
        "deals": 1,
        "seed_start": 900,
        "quality": {"min_calls_per_model": 30},
    }
    config_path = tmp_path / "config.json"
    config_path.write_bytes(orjson.dumps(payload))
    result = CliRunner().invoke(
        main.app, ["run", str(config_path), "-o", str(tmp_path / "run"), "-q"]
    )
    assert result.exit_code == 0, result.output
    final = orjson.loads((tmp_path / "run" / "manifest.json").read_bytes())
    preliminary = orjson.loads((tmp_path / "run" / "preflight" / "manifest.json").read_bytes())
    assert preliminary["config"]["seed_start"] != final["config"]["seed_start"]
    assert final["budget"]["calls"] == 80
    assert final["budget_carryover"]["calls"] == 40


def test_sparse_league_preflight_uses_its_own_seeds_and_subset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(main, "_git_state", lambda: ("tested", False))
    payload = llm_config().model_dump(mode="json")
    payload["deals"] = 5
    population = payload["populations"][0]
    population["deal_indices"] = [4]
    payload["populations"].append({**population, "name": "unused"})
    payload["preflight"] = {
        "enabled": True,
        "deals": 1,
        "seed_start": 900,
        "populations": [population["name"]],
        "quality": {"min_calls_per_model": 30},
    }
    path = tmp_path / "config.json"
    path.write_bytes(orjson.dumps(payload))
    result = CliRunner().invoke(main.app, ["run", str(path), "-o", str(tmp_path / "run"), "-q"])
    assert result.exit_code == 0, result.output
    preflight = orjson.loads((tmp_path / "run/preflight/manifest.json").read_bytes())
    final = orjson.loads((tmp_path / "run/manifest.json").read_bytes())
    assert preflight["planned_games"] == 4
    assert preflight["config"]["populations"][0]["deal_indices"] is None
    assert final["planned_games"] == 8
    assert final["budget"]["calls"] == 120
    assert final["budget_carryover"]["calls"] == 40


def test_cost_projection_failure_stops_before_final_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(main, "_git_state", lambda: ("tested", False))
    monkeypatch.setattr(main, "_preflight_cost_projection", lambda *_: {"passed": False})
    payload = llm_config().model_dump(mode="json")
    payload["preflight"] = {
        "enabled": True,
        "deals": 1,
        "seed_start": 900,
        "max_projected_cost_usd": 1,
        "quality": {"min_calls_per_model": 30},
    }
    path = tmp_path / "config.json"
    path.write_bytes(orjson.dumps(payload))
    directory = tmp_path / "run"
    result = CliRunner().invoke(main.app, ["run", str(path), "-o", str(directory), "-q"])
    assert result.exit_code == 3, result.output
    assert "final run not started" in result.output
    assert (directory / "preflight/manifest.json").exists()
    assert not (directory / "manifest.json").exists()
    assert not (directory / "calls.jsonl").exists()


def test_failed_gate_never_starts_the_final_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(main, "_git_state", lambda: ("tested", False))
    payload = llm_config().model_dump(mode="json")
    payload["preflight"] = {
        "enabled": True,
        "deals": 1,
        "seed_start": 900,
        "quality": {"min_calls_per_model": 100},
    }
    config_path = tmp_path / "config.json"
    config_path.write_bytes(orjson.dumps(payload))
    result = CliRunner().invoke(
        main.app, ["run", str(config_path), "-o", str(tmp_path / "run"), "-q"]
    )
    assert result.exit_code == 3
    assert not (tmp_path / "run" / "games.jsonl").exists()


async def test_gate_keeps_failures_from_archived_games(tmp_path: Path):
    writer = await _clean_sample(tmp_path / "run")
    # Resume removes void games from games.jsonl. Their lifetime calls still count.
    for _ in range(5):
        call_id = writer.call_started(
            "archived-void", "model", LLMRequest(system="x", user="y", schema={}), {}
        )
        writer.call_finished(
            call_id,
            LLMResponse(text="", usage=TokenUsage(cost_usd=0, outcome=CallOutcome.TIMEOUT)),
        )
    gate = check_quality(writer.path, ["model"], QualitySpec(min_calls_per_model=30))
    assert not gate["passed"]
    assert gate["models"]["model"]["calls"] == 45
    assert gate["models"]["model"]["usable"] == 40


async def test_reconciliation_cannot_make_an_unparsed_success_usable(tmp_path: Path):
    writer = await _clean_sample(tmp_path / "run")
    call_id = writer.call_started(
        "unfinished", "model", LLMRequest(system="x", user="y", schema={}), {}
    )
    writer.call_finished(call_id, LLMResponse(text="not JSON", usage=TokenUsage(cost_usd=None)))
    writer.reconcile_call(call_id, 0.01, evidence="test ledger receipt")
    gate = check_quality(writer.path, ["model"], QualitySpec(min_calls_per_model=30))
    assert gate["models"]["model"]["calls"] == 41
    assert gate["models"]["model"]["usable"] == 40
    assert gate["models"]["model"]["unknown_cost_calls"] == 0


async def test_latency_gate_includes_queue_and_agent_time_not_only_http(tmp_path: Path):
    writer = await _clean_sample(tmp_path / "run")
    records = [orjson.loads(line) for line in writer.games_path.read_bytes().splitlines()]
    for record in records:
        for decision in record["decisions"]:
            if decision["player_id"] == "model":
                decision["wall_latency_ms"] = 10_000
    writer.games_path.write_bytes(b"\n".join(orjson.dumps(row) for row in records) + b"\n")
    gate = check_quality(
        writer.path, ["model"], QualitySpec(min_calls_per_model=30, max_p95_latency_ms=5_000)
    )
    assert not gate["passed"]
    assert gate["models"]["model"]["p95_latency_ms"] == 10_000
