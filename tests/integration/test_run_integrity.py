"""What a long, paid run needs from the runner: honest stops, nothing lost, clean resumes."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import ClassVar

import orjson
import polars as pl
import pytest
from typer.testing import CliRunner

from figgiebench.agents import build_agent
from figgiebench.agents.base import BaseAgent
from figgiebench.agents.llm.agent import LLMAgent
from figgiebench.agents.replay import replay_game
from figgiebench.cli import main
from figgiebench.engine.agent import Decision
from figgiebench.engine.config import GameConfig, MarketConfig, Scheduler
from figgiebench.engine.game import GameEngine, GameResult
from figgiebench.engine.state import Observation
from figgiebench.evaluation.analysis import analyze_run
from figgiebench.providers.stub import StubClient
from figgiebench.runner.artifacts import RunWriter, game_record, load_game_records
from figgiebench.runner.budget import BudgetGuard
from figgiebench.runner.config import BenchmarkConfig
from figgiebench.runner.replay import replay_record
from figgiebench.runner.tournament import BenchmarkRunner
from figgiebench.telemetry.usage import CallOutcome, TokenUsage

pytestmark = pytest.mark.integration

BID_HEARTS = orjson.dumps(
    {
        "action": {"type": "bid", "suit": "hearts", "price": 6},
        "belief": {"spades": 0.25, "clubs": 0.25, "hearts": 0.25, "diamonds": 0.25},
    }
).decode()

CALLS_PER_GAME = 10
"""40 round-robin decisions over four seats: the model seat is asked ten times a game."""


def llm_config(**budget: object) -> BenchmarkConfig:
    return BenchmarkConfig.model_validate(
        {
            "name": "integrity",
            "seed_start": 700,
            "deals": 3,
            "seat_rotation": True,
            "concurrency": 1,
            "market": {"scheduler": "round_robin", "max_decisions": 40},
            "agents": [
                {
                    "id": "model",
                    "type": "llm",
                    "params": {
                        "track": "rules_only",
                        "provider": {"type": "stub", "responses": [BID_HEARTS]},
                    },
                },
                {"id": "fund", "type": "fundamentalist"},
                {"id": "sell", "type": "seller"},
                {"id": "noise", "type": "noise"},
            ],
            "populations": [{"name": "p", "agents": ["model", "fund", "sell", "noise"]}],
            "evaluation": {"bootstrap_samples": 200},
            "budget": budget,
        }
    )


async def run_into(
    directory: Path, config: BenchmarkConfig, **kwargs: object
) -> tuple[BenchmarkRunner, RunWriter]:
    runner = BenchmarkRunner(config)
    writer = RunWriter(directory)
    writer.start(runner.outcome.manifest())
    outcome = await runner.run(sink=writer, **kwargs)  # type: ignore[arg-type]
    writer.finalize(outcome.manifest())
    return runner, writer


class TestBudgetHalts:
    async def test_a_halt_aborts_the_game_in_flight_and_voids_it(self, tmp_path: Path):
        # Four games use 40 calls; the fifth is cut off after five of its ten.
        runner, writer = await run_into(tmp_path / "run", llm_config(max_calls=45))
        records = list(load_game_records(writer.games_path))

        assert [r["status"] for r in records] == ["complete"] * 4 + ["void"]
        void = records[-1]
        assert void["ended_reason"] == "aborted"
        assert void["void_kind"] == "aborted"
        assert "call limit" in str(runner.budget.halt_reason)
        assert (
            sum(o["usage"]["calls"] for record in records for o in record["outcomes"])
            == runner.budget.calls
            == 45
        )
        assert writer.prepare_resume(runner.config.config_hash()).calls == 45
        # No scorable game contains a decision the model was not allowed to make.
        for record in records[:4]:
            assert not any(d["metadata"].get("skipped") for d in record["decisions"])

    async def test_the_analysis_scores_only_complete_blocks(self, tmp_path: Path):
        _, writer = await run_into(tmp_path / "run", llm_config(max_calls=45))
        analysis = analyze_run(writer.path, bootstrap_samples=200)

        assert analysis.games == 4
        assert analysis.blocks == 1
        assert analysis.excluded["void_games"] == 1
        assert analysis.excluded["void_kinds"] == {"aborted": 1}
        assert any("void game" in warning for warning in analysis.warnings)

    async def test_a_game_cap_lets_games_in_flight_finish_honestly(self, tmp_path: Path):
        config = llm_config(max_games=3).model_copy(update={"concurrency": 2})
        runner, writer = await run_into(tmp_path / "run", config)
        records = list(load_game_records(writer.games_path))

        assert len(records) == 3
        assert all(record["status"] == "complete" for record in records)
        assert runner.budget.halt_reason is None
        assert "game limit" in str(runner.budget.stop_reason)
        # Three games cannot fill a four-seating block, so nothing is scorable.
        with pytest.raises(ValueError, match="no scorable games"):
            analyze_run(writer.path, bootstrap_samples=200)

    async def test_an_unavailable_model_halts_the_run(self):
        guard = BudgetGuard()
        client = StubClient([""], outcome=CallOutcome.UNAVAILABLE_MODEL)
        agents = [
            LLMAgent("model", client=client, budget=guard),
            build_agent("sell", "seller"),
            build_agent("noise", "noise"),
            build_agent("fund", "fundamentalist"),
        ]
        result = await GameEngine(
            game_id="g",
            seed=1,
            agents=agents,
            config=GameConfig(
                market=MarketConfig(scheduler=Scheduler.ROUND_ROBIN, max_decisions=40)
            ),
            abort_check=lambda: guard.halt_reason,
        ).run()
        assert len(client.calls) == 1
        assert "model unavailable" in str(guard.halt_reason)
        assert result.outcome_for("model").usage.calls == 1
        assert result.decisions[-1].usage is not None
        assert result.decisions[-1].usage["outcome"] == "unavailable_model"

    async def test_the_call_that_hits_the_cost_limit_is_saved(self, tmp_path: Path):
        guard = BudgetGuard(max_cost_usd=0.01)
        client = StubClient([BID_HEARTS], usage=TokenUsage(cost_usd=0.02))
        result = await GameEngine(
            game_id="paid",
            seed=1,
            agents=[
                LLMAgent("model", client=client, budget=guard),
                build_agent("sell", "seller"),
                build_agent("noise", "noise"),
                build_agent("fund", "fundamentalist"),
            ],
            abort_check=lambda: guard.halt_reason,
        ).run()
        writer = RunWriter(tmp_path / "run")
        writer.start({"config_hash": "paid"})
        writer.game_finished(result, None)
        state = writer.prepare_resume("paid")
        assert state.calls == 1
        assert state.spent_usd == pytest.approx(guard.spent_usd)
        assert result.decisions[-1].metadata["unapplied"]
        await replay_game(result)
        await replay_record(game_record(result))


class TestNothingIsLost:
    async def test_each_game_is_on_disk_before_the_next_one_finishes(self, tmp_path: Path):
        runner = BenchmarkRunner(llm_config())
        writer = RunWriter(tmp_path / "run")
        writer.start(runner.outcome.manifest())
        seen: list[tuple[int, int]] = []

        def progress(done: int, total: int, result: GameResult) -> None:
            seen.append((done, len(list(load_game_records(writer.games_path)))))

        await runner.run(progress=progress, sink=writer)
        assert len(seen) == 12
        assert all(done == on_disk for done, on_disk in seen)
        assert "game p-d00000-r0 complete" in (writer.path / "run.log").read_text("utf-8")

    async def test_an_interrupted_run_resumes_without_replaying_or_refunding(self, tmp_path: Path):
        config = llm_config()
        directory = tmp_path / "run"
        runner = BenchmarkRunner(config)
        writer = RunWriter(directory)
        writer.start(runner.outcome.manifest())

        task: asyncio.Task[object]

        def interrupt_after_six(done: int, total: int, result: GameResult) -> None:
            if done == 6:
                task.cancel()

        task = asyncio.create_task(runner.run(progress=interrupt_after_six, sink=writer))
        with pytest.raises(asyncio.CancelledError):
            await task
        assert runner.outcome.status == "interrupted"
        writer.finalize(runner.outcome.manifest())
        with writer.games_path.open("ab") as handle:
            handle.write(b'{"game_id": "p-d00002-r')  # a write cut off by the crash

        resumed = BenchmarkRunner(config)
        writer = RunWriter(directory)
        state = writer.prepare_resume(config.config_hash())
        assert len(state.completed_ids) == 6
        assert state.torn_lines == 1
        assert state.calls == 6 * CALLS_PER_GAME
        resumed.budget.restore(
            spent_usd=state.spent_usd,
            calls=state.calls,
            priced_calls=state.priced_calls,
            unpriced_calls=state.unpriced_calls,
            games=len(state.completed_ids),
        )
        writer.start(resumed.outcome.manifest(), resume=True)
        played: list[str] = []
        outcome = await resumed.run(
            sink=writer,
            skip=state.completed_ids,
            progress=lambda done, total, result: played.append(result.game_id),
        )
        writer.finalize(outcome.manifest())

        assert not set(played) & state.completed_ids
        assert outcome.completed
        assert outcome.status == "completed"
        assert outcome.resumed_games == 6
        ids = [record["game_id"] for record in load_game_records(directory)]
        assert sorted(ids) == sorted(plan.game_id for plan in outcome.plans)
        assert resumed.budget.calls == 12 * CALLS_PER_GAME
        assert analyze_run(directory, bootstrap_samples=200).games == 12

    async def test_resume_refuses_a_different_experiment(self, tmp_path: Path):
        _, writer = await run_into(tmp_path / "run", llm_config(max_games=4))
        with pytest.raises(ValueError, match="mix two experiments"):
            RunWriter(writer.path).prepare_resume(llm_config(max_calls=999).config_hash())

    async def test_a_crashing_game_is_recorded_and_the_run_goes_on(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        original = GameEngine.run

        async def flaky(self: GameEngine) -> GameResult:
            if self.game_id == "p-d00001-r2":
                message = "engine bug"
                raise RuntimeError(message)
            return await original(self)

        monkeypatch.setattr(GameEngine, "run", flaky)
        runner, writer = await run_into(tmp_path / "run", llm_config())

        failed = [
            orjson.loads(line)
            for line in (writer.path / "failed-games.jsonl").read_bytes().splitlines()
        ]
        assert [entry["game_id"] for entry in failed] == ["p-d00001-r2"]
        assert "engine bug" in failed[0]["traceback"]
        assert runner.outcome.status == "stopped"
        assert len(list(load_game_records(writer.games_path))) == 11

        analysis = analyze_run(writer.path, bootstrap_samples=200)
        assert analysis.games == 8
        assert analysis.excluded["incomplete_blocks"] == 1


class _Exploding(BaseAgent):
    kind: ClassVar[str] = "exploding"

    async def act(self, observation: Observation) -> Decision:
        message = "adapter bug"
        raise RuntimeError(message)


async def test_an_agent_crash_voids_the_game():
    agents = [
        _Exploding("boom"),
        build_agent("sell", "seller"),
        build_agent("noise", "noise"),
        build_agent("fund", "fundamentalist"),
    ]
    config = GameConfig(market=MarketConfig(scheduler=Scheduler.ROUND_ROBIN, max_decisions=20))
    result = await GameEngine(game_id="g", seed=3, agents=agents, config=config).run()
    record = game_record(result)
    assert record["status"] == "void"
    assert record["void_kind"] == "agent_error"
    assert "adapter bug" in str(record["void_reason"])


@pytest.mark.parametrize("partially_priced", [False, True])
async def test_subscription_diagnostics_preserve_unknown_cost(
    tmp_path: Path, partially_priced: bool
):
    runner = BenchmarkRunner(llm_config().model_copy(update={"deals": 1}))
    outcome = await runner.run()
    writer = RunWriter(tmp_path / "run")
    writer.start(outcome.manifest())
    for index, result in enumerate(outcome.results):
        record = game_record(result, outcome.plan_for(result.game_id))
        for decision in record["decisions"]:
            if decision["usage"] and not (partially_priced and index == 0):
                decision["usage"]["cost_usd"] = None
        for seat in record["outcomes"]:
            if seat["player_id"] == "model" and not (partially_priced and index == 0):
                seat["usage"]["cost_usd"] = None
        with writer.games_path.open("ab") as handle:
            handle.write(orjson.dumps(record) + b"\n")
    writer.finalize(outcome.manifest())
    costs = pl.read_csv(writer.path / "provider-outcomes.csv")["cost_usd"]
    assert costs.to_list() == [None]
    assert analyze_run(writer.path, bootstrap_samples=200).agents["model"].cost_usd is None


def test_a_stopped_run_exits_nonzero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A game cap leaves a partial run; automation must not read it as a success."""
    monkeypatch.setattr(main, "_git_state", lambda: ("tested", False))
    config_path = tmp_path / "config.json"
    config_path.write_bytes(orjson.dumps(llm_config(max_games=2).model_dump(mode="json")))
    result = CliRunner().invoke(
        main.app, ["run", str(config_path), "-o", str(tmp_path / "run"), "-q"]
    )
    assert result.exit_code == 2, result.output
    manifest = orjson.loads((tmp_path / "run" / "manifest.json").read_bytes())
    assert manifest["status"] == "stopped"
