"""The whole pipeline: plan, run, write, analyse, replay."""

from __future__ import annotations

from pathlib import Path

import orjson
import polars as pl
import pytest

from figgiebench.agents.replay import ReplayMismatchError
from figgiebench.evaluation.analysis import analyze_run
from figgiebench.evaluation.report import render_report
from figgiebench.runner.artifacts import write_run
from figgiebench.runner.budget import BudgetGuard
from figgiebench.runner.config import BenchmarkConfig
from figgiebench.runner.replay import find_record, replay_record
from figgiebench.runner.tournament import BenchmarkRunner, estimate_run
from figgiebench.telemetry.usage import CallOutcome, TokenUsage

pytestmark = pytest.mark.integration

CONFIG = {
    "name": "pipeline-test",
    "seed_start": 5000,
    "deals": 6,
    "seat_rotation": True,
    "concurrency": 4,
    "market": {"scheduler": "round_robin", "max_decisions": 60},
    "agents": [
        {"id": "fund", "type": "fundamentalist"},
        {"id": "bf", "type": "bottom_feeder"},
        {"id": "mm", "type": "spread"},
        {"id": "sell", "type": "seller"},
        {"id": "noise", "type": "noise"},
    ],
    "populations": [
        {"name": "alpha", "agents": ["fund", "bf", "mm", "sell"]},
        {"name": "beta", "agents": ["fund", "noise", "mm", "sell"]},
    ],
    "evaluation": {"bootstrap_samples": 500},
}


@pytest.fixture
def config() -> BenchmarkConfig:
    return BenchmarkConfig.model_validate(CONFIG)


@pytest.fixture
async def run_dir(config: BenchmarkConfig, tmp_path: Path) -> Path:
    outcome = await BenchmarkRunner(config, git_sha="deadbeef").run()
    return write_run(outcome, tmp_path / "run")


def test_the_plan_covers_every_deal_and_rotation(config: BenchmarkConfig):
    plans = BenchmarkRunner(config).plan()
    assert len(plans) == config.total_games == 48
    assert len({plan.game_id for plan in plans}) == len(plans)

    block = [plan for plan in plans if plan.block_id == "alpha:0"]
    assert len(block) == 4
    # Same cards in every rotation of a block; that is the point of pairing.
    assert len({plan.deal for plan in block}) == 1
    for seat in range(4):
        assert len({plan.seating[seat] for plan in block}) == 4


async def test_run_writes_every_artefact(run_dir: Path):
    for name in (
        "manifest.json",
        "games.jsonl",
        "games.parquet",
        "decisions.parquet",
        "events.parquet",
        "provider-outcomes.csv",
        "provider-errors.csv",
    ):
        assert (run_dir / name).exists(), name

    games = pl.read_parquet(run_dir / "games.parquet")
    assert games.height == 48 * 4
    assert set(games["population"].unique()) == {"alpha", "beta"}
    # Zero-sum: every game's profits cancel.
    totals = games.group_by("game_id").agg(pl.col("net_profit").sum())
    assert totals["net_profit"].abs().to_list() == [0] * totals.height


async def test_manifest_records_what_is_needed_to_reproduce(run_dir: Path):
    manifest = orjson.loads((run_dir / "manifest.json").read_bytes())
    assert manifest["git_sha"] == "deadbeef"
    assert manifest["config_hash"]
    assert manifest["config"]["name"] == "pipeline-test"
    assert manifest["planned_games"] == manifest["completed_games"] == 48


async def test_analysis_produces_a_leaderboard_and_report(run_dir: Path):
    analysis = analyze_run(run_dir, bootstrap_samples=500)
    assert analysis.games == 48
    assert analysis.blocks == 12
    assert any("6 unique seeds for 12 rotation blocks" in w for w in analysis.warnings)
    assert set(analysis.populations) == {"alpha", "beta"}

    frame = analysis.leaderboard_frame()
    assert set(frame["agent"]) == {"fund", "bf", "mm", "sell", "noise"}
    assert any(abs(value) > 0 for value in frame["paired_pnl"].to_list())
    assert "valid_call_pct" in frame.columns

    report = render_report(analysis, {"config": {"name": "pipeline-test"}})
    assert "## Leaderboard" in report
    assert "## Pairwise differences" in report
    assert "fund" in report


async def test_beliefs_are_scored_for_agents_that_report_them(run_dir: Path):
    analysis = analyze_run(run_dir, bootstrap_samples=200)
    fundamentalist = analysis.agents["fund"]
    assert fundamentalist.calibration.predictions > 0
    assert 0.0 <= fundamentalist.calibration.brier <= 2.0
    assert analysis.agents["mm"].calibration.predictions == 0


async def test_agents_that_never_call_a_model_have_no_cost(run_dir: Path):
    analysis = analyze_run(run_dir, bootstrap_samples=200)
    assert all(summary.cost_usd is None for summary in analysis.agents.values())


async def test_a_short_run_is_flagged_as_exploratory(run_dir: Path):
    analysis = analyze_run(run_dir, bootstrap_samples=200)
    assert any("exploratory" in warning for warning in analysis.warnings)


async def test_every_stored_game_replays_exactly(run_dir: Path):
    records = [orjson.loads(line) for line in (run_dir / "games.jsonl").read_bytes().splitlines()]
    assert records
    for record in records:
        replayed = await replay_record(record, verify=True)
        assert replayed.game_id == record["game_id"]


async def test_replay_checks_reported_profit_even_when_balances_match(run_dir: Path):
    record = find_record(run_dir)
    for field in ("net_profit", "majority_share", "card_payout", "trading_pnl"):
        outcome = record["outcomes"][0]
        outcome[field] += 1
        with pytest.raises(ReplayMismatchError, match=field):
            await replay_record(record)
        outcome[field] -= 1
    for field in ("goal_suit", "goal_size"):
        previous = record.pop(field)
        with pytest.raises(ReplayMismatchError, match=field):
            await replay_record(record)
        record[field] = previous


async def test_replay_finds_a_game_by_id(run_dir: Path):
    record = find_record(run_dir, "alpha-d00002-r1")
    assert record["game_id"] == "alpha-d00002-r1"
    with pytest.raises(LookupError):
        find_record(run_dir, "no-such-game")


class TestBudget:
    async def test_a_game_limit_stops_the_run_early(self, config: BenchmarkConfig, tmp_path: Path):
        capped = config.model_copy(
            update={"budget": config.budget.model_copy(update={"max_games": 5})}
        )
        outcome = await BenchmarkRunner(capped).run()
        assert len(outcome.results) < len(outcome.plans)
        assert outcome.budget.stop_reason is not None
        # Partial runs still write valid artefacts, but only complete rotation blocks
        # are scored: five games are one full block and one fragment.
        path = write_run(outcome, tmp_path / "partial")
        analysis = analyze_run(path, bootstrap_samples=200)
        assert len(outcome.results) == 5
        assert analysis.games == 4
        assert analysis.excluded["incomplete_blocks"] == 1

    async def test_cost_is_metered_and_unpriced_calls_are_tracked(self):
        guard = BudgetGuard(max_cost_usd=0.05)
        await guard.record_call(TokenUsage(cost_usd=0.02))
        await guard.record_call(TokenUsage(cost_usd=None, outcome=CallOutcome.OK))

        state = guard.as_dict()
        assert state["spent_usd"] == pytest.approx(0.02)
        assert state["unpriced_calls"] == 1
        assert state["stop_reason"] is None, "an unpriced call must not satisfy a cost limit"

        await guard.record_call(TokenUsage(cost_usd=0.04))
        assert "cost limit" in str(guard.as_dict()["stop_reason"])

    async def test_call_limit(self):
        guard = BudgetGuard(max_calls=2)
        await guard.record_call(TokenUsage())
        assert guard.as_dict()["stop_reason"] is None
        await guard.record_call(TokenUsage())
        assert "call limit" in str(guard.as_dict()["stop_reason"])


def test_estimate_projects_size_without_running(config: BenchmarkConfig):
    projection = estimate_run(config)
    assert projection["games"] == 48
    assert projection["decisions_per_game"] == 60
    assert projection["total_decisions"] == 48 * 60
    assert projection["estimated_model_calls"] == 0
