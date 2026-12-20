"""Returned and uncertain calls survive cancellation without finished game artifacts."""

from __future__ import annotations

import asyncio
from pathlib import Path

import orjson
import polars as pl
import pytest

from figgiebench.providers.base import LLMRequest, LLMResponse
from figgiebench.providers.stub import StubClient
from figgiebench.runner.artifacts import RunWriter, load_game_records
from figgiebench.runner.tournament import BenchmarkRunner
from figgiebench.telemetry.hashing import sha256_of
from figgiebench.telemetry.usage import TokenUsage
from tests.integration.test_run_integrity import BID_HEARTS, llm_config, run_into

pytestmark = pytest.mark.integration


class HangingSecondCall(StubClient):
    def __init__(self) -> None:
        super().__init__([BID_HEARTS], usage=TokenUsage(cost_usd=0.03))
        self.waiting = asyncio.Event()

    async def complete(self, request: LLMRequest) -> LLMResponse:
        if self.calls:
            self.waiting.set()
            await asyncio.Future()
        return await super().complete(request)


async def test_cancellation_preserves_returned_cost_and_an_uncertain_admission(tmp_path: Path):
    config = llm_config()
    runner = BenchmarkRunner(config)
    client = HangingSecondCall()
    runner.builder._clients[sha256_of(config.agents[0].params["provider"])] = client
    writer = RunWriter(tmp_path / "run")
    writer.start(runner.outcome.manifest())
    task = asyncio.create_task(runner.run(sink=writer))
    await asyncio.wait_for(client.waiting.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    writer.finalize(runner.outcome.manifest())
    assert not list(load_game_records(writer.games_path))
    state = writer.prepare_resume(config.config_hash(), provenance=runner.provenance)
    assert state.calls == 2
    assert state.spent_usd == pytest.approx(0.03)
    assert state.unresolved_calls == state.unpriced_calls == 1
    billing = orjson.loads((writer.path / "billing.json").read_bytes())
    assert billing["known_cost_usd"] == pytest.approx(0.03)
    assert billing["total_cost_usd"] is None


async def test_journal_and_game_do_not_double_charge_returned_calls(tmp_path: Path):
    runner, writer = await run_into(tmp_path / "run", llm_config(max_games=4))
    state = writer.prepare_resume(runner.config.config_hash(), provenance=runner.provenance)
    assert state.calls == runner.budget.calls == 40
    assert state.unresolved_calls == 0
    billing = orjson.loads((writer.path / "billing.json").read_bytes())
    assert billing["calls"] == 40
    assert billing["known_cost_usd"] == pytest.approx(state.spent_usd)
    rows = pl.read_parquet(writer.path / "decisions.parquet").filter(pl.col("player_id") == "model")
    assert rows["raw_response"].to_list() == [BID_HEARTS] * 40
    assert all(
        decision["raw_response"] == BID_HEARTS
        for record in load_game_records(writer.games_path)
        for decision in record["decisions"]
        if decision["player_id"] == "model"
    )


async def test_resume_rejects_changed_implementation_before_mutating_artifacts(tmp_path: Path):
    runner, writer = await run_into(tmp_path / "run", llm_config(max_games=4))
    before = writer.games_path.read_bytes()
    changed = {**runner.provenance, "source_sha256": "different"}
    with pytest.raises(ValueError, match="implementation, prompts or dependencies changed"):
        writer.prepare_resume(runner.config.config_hash(), provenance=changed)
    assert writer.games_path.read_bytes() == before


async def test_resume_preserves_original_sha_and_attempt_history(tmp_path: Path):
    runner = BenchmarkRunner(llm_config(max_games=4), git_sha="original")
    writer = RunWriter(tmp_path / "run")
    writer.start(runner.outcome.manifest())
    outcome = await runner.run(sink=writer)
    writer.finalize(outcome.manifest())
    writer.prepare_resume(runner.config.config_hash(), provenance=runner.provenance)
    resumed = {**outcome.manifest(), "git_sha": "documentation-only-commit"}
    writer.start(resumed, resume=True)
    writer.finalize(resumed)
    manifest = orjson.loads((writer.path / "manifest.json").read_bytes())
    assert manifest["origin_manifest"]["git_sha"] == "original"
    history = [
        orjson.loads(line) for line in (writer.path / "attempts.jsonl").read_bytes().splitlines()
    ]
    assert len({entry["attempt_id"] for entry in history}) == 2


async def test_reconciled_uncertain_charge_is_counted_once(tmp_path: Path):
    runner = BenchmarkRunner(llm_config())
    writer = RunWriter(tmp_path / "run")
    writer.start(runner.outcome.manifest())
    call_id = writer.call_started("game", "model", LLMRequest(system="x", user="y", schema={}), {})
    writer.call_finished(call_id, None, "connection lost")
    writer.reconcile_call(call_id, 0.02, evidence="provider ledger export #123")
    with pytest.raises(ValueError, match="already"):
        writer.reconcile_call(call_id, 0.02, evidence="same receipt")
    writer.finalize(runner.outcome.manifest())
    state = writer.prepare_resume(runner.config.config_hash(), provenance=runner.provenance)
    assert state.spent_usd == pytest.approx(0.02)
    assert state.calls == state.priced_calls == 1
    assert state.unresolved_calls == state.unpriced_calls == 0


async def test_unknown_total_retains_known_final_attempt_subtotal(tmp_path: Path):
    runner = BenchmarkRunner(llm_config())
    writer = RunWriter(tmp_path / "run")
    writer.start(runner.outcome.manifest())
    call_id = writer.call_started("game", "model", LLMRequest(system="x", user="y", schema={}), {})
    writer.call_finished(
        call_id,
        LLMResponse(
            text="{}",
            usage=TokenUsage(cost_usd=None),
            metadata={"known_final_attempt_cost_usd": 0.04},
        ),
    )
    writer.finalize(runner.outcome.manifest())
    billing = orjson.loads((writer.path / "billing.json").read_bytes())
    assert billing["known_cost_usd"] == pytest.approx(0.04)
    assert billing["total_cost_usd"] is None
    state = writer.prepare_resume(runner.config.config_hash(), provenance=runner.provenance)
    assert state.spent_usd == pytest.approx(0.04)
    assert state.calls == state.unpriced_calls == 1
