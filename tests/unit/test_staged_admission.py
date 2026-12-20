"""Paid execution refuses incompatible qualifications and retains their full bills."""

from pathlib import Path
from types import SimpleNamespace

import httpx
import orjson
import pytest
from scripts import run_admitted_league as staged

from figgiebench.runner.config import load_config
from figgiebench.runner.provenance import implementation_provenance
from figgiebench.runner.tournament import BenchmarkRunner


@pytest.fixture
def qualifying_run(tmp_path, monkeypatch):
    config = load_config("configs/production/cheap-league-assisted.yaml")
    names = [agent.id for agent in config.agents if agent.type == "llm"]
    directory = tmp_path / "qualification"
    directory.mkdir()
    manifest = {
        "status": "completed",
        "git_dirty": False,
        "provenance": implementation_provenance(),
        "config": config.model_dump(mode="json"),
        "config_hash": config.config_hash(),
    }
    (directory / "manifest.json").write_bytes(orjson.dumps(manifest))
    original = orjson.dumps({"passed": False, "failures": ["unselected legacy treatment failed"]})
    (directory / "quality.json").write_bytes(original)
    records = [{"player_id": name, "cost_usd": 0.0001} for name in names for _ in range(144)]
    monkeypatch.setattr(staged, "load_call_records", lambda _: records)

    def quality(path, selected, settings):
        result = {
            "passed": True,
            "failures": [],
            "models": {name: {"calls": 144, "known_cost_usd": 0.0144} for name in selected},
        }
        (path / "quality.json").write_bytes(orjson.dumps(result))
        return result

    monkeypatch.setattr(staged, "check_quality", quality)
    return config, directory, names, manifest, records, original


def test_admission_keeps_original_gate_and_carries_all_qualifying_calls(qualifying_run):
    config, directory, names, _, records, original = qualifying_run
    result = staged.qualification(config, [(directory, names)])
    assert result["passed"]
    assert result["calls"] == len(records) == 144 * len(names)
    assert result["spent_usd"] >= sum(row["cost_usd"] for row in records)
    assert result["cost_projection"]["preflight_cost_usd"] == result["spent_usd"]
    assert (directory / "quality.json").read_bytes() == original


@pytest.mark.parametrize("change", ["source", "prompt", "route", "output", "market"])
def test_changed_qualification_is_rejected_before_any_execution(qualifying_run, change):
    config, directory, names, manifest, _, _ = qualifying_run
    if change == "source":
        manifest["provenance"]["source_sha256"] = "another-implementation"
    elif change == "prompt":
        manifest["provenance"]["prompt_files"] = {}
    elif change == "market":
        manifest["config"]["market"]["max_decisions"] = 24
    else:
        model = next(a for a in manifest["config"]["agents"] if a["id"] == names[0])
        if change == "output":
            model["params"]["max_output_tokens"] = 1
        else:
            model["params"]["provider"]["extra_body"]["provider"]["only"] = ["another-route"]
    (directory / "manifest.json").write_bytes(orjson.dumps(manifest))
    with pytest.raises(ValueError, match=r"mismatch|Changed"):
        staged.qualification(config, [(directory, names)])


def test_missing_models_unknown_bills_and_duplicate_runs_fail_closed(qualifying_run):
    config, directory, names, _, records, _ = qualifying_run
    with pytest.raises(ValueError, match="Every final model"):
        staged.qualification(config, [(directory, names[:-1])])
    with pytest.raises(ValueError, match="only once"):
        staged.qualification(config, [(directory, names), (directory, names)])
    records[-1]["cost_usd"] = None
    with pytest.raises(ValueError, match="Unknown billing"):
        staged.qualification(config, [(directory, names[:-1])])


@pytest.mark.parametrize("stop_kind", ["file", "truncation"])
async def test_watchdog_stops_new_spend_without_cancelling_live_calls(tmp_path: Path, stop_kind):
    runner = BenchmarkRunner(load_config("configs/production/cheap-league-assisted.yaml"))
    if stop_kind == "file":
        (tmp_path / "STOP_REQUESTED").touch()
    else:
        (tmp_path / "calls.jsonl").write_bytes(
            orjson.dumps({"event": "returned", "usage": {"outcome": "truncated"}}) + b"\n"
        )
    await staged._watch_run(runner, tmp_path)
    assert runner.budget.halt_reason is not None
    assert await runner.budget.reserve() == runner.budget.halt_reason


def test_stopped_parent_requires_every_selected_planned_game(qualifying_run, monkeypatch):
    config, directory, names, manifest, _, _ = qualifying_run
    manifest["status"] = "stopped"
    (directory / "manifest.json").write_bytes(orjson.dumps(manifest))
    games = [{"game_id": p.game_id, "status": "complete"} for p in BenchmarkRunner(config).plan()]
    monkeypatch.setattr(staged, "load_game_records", lambda _: games)
    assert staged.qualification(config, [(directory, names)])["passed"]
    games.pop()
    with pytest.raises(ValueError, match="incomplete selected"):
        staged.qualification(config, [(directory, names)])


def test_unknown_unselected_charge_is_reserved_once_and_never_admitted(qualifying_run, monkeypatch):
    config, directory, names, manifest, records, _ = qualifying_run
    second = directory.parent / "replacement"
    second.mkdir()
    (second / "manifest.json").write_bytes(orjson.dumps(manifest))
    replacement = [{"player_id": names[-1], "cost_usd": 0.0001} for _ in range(144)]
    records[-1]["cost_usd"] = None
    manifest["budget"] = {"limits": {"max_call_cost_usd": 0.12}}
    (directory / "manifest.json").write_bytes(orjson.dumps(manifest))
    monkeypatch.setattr(
        staged, "load_call_records", lambda path: records if path == directory else replacement
    )
    result = staged.qualification(config, [(directory, names[:-1]), (second, [names[-1]])])
    assert result["unselected_unknown_calls"] == 1
    assert result["unselected_unknown_reserved_usd"] == 0.12
    assert result["spent_usd"] >= result["known_cost_usd"] + 0.12
    with pytest.raises(ValueError, match="Unknown billing for a selected"):
        staged.qualification(config, [(directory, names)])


@pytest.mark.parametrize("value", [None, True, -1, float("nan"), "0"])
def test_ambiguous_receipt_never_establishes_a_zero_charge(value):
    assert (
        staged._verified_cost({"id": "gen-1", "is_byok": False, "total_cost": value}, "gen-1")
        is None
    )


@pytest.mark.parametrize(
    "status,attempts,expected", [(200, 1, True), (404, 1, False), (200, 2, False)]
)
def test_authenticated_single_attempt_receipt_is_required_before_resume(
    qualifying_run, monkeypatch, status, attempts, expected
):
    _, directory, names, manifest, _, _ = qualifying_run
    manifest["status"] = "stopped"
    (directory / "manifest.json").write_bytes(orjson.dumps(manifest))
    (directory / "calls.jsonl").write_bytes(
        orjson.dumps(
            {
                "event": "returned",
                "call_id": "call-1",
                "usage": {"attempts": attempts},
                "response_metadata": {"response_id": "gen-1"},
            }
        )
        + b"\n"
    )
    pending = [{"call_id": "call-1", "player_id": names[0], "cost_usd": None}]
    monkeypatch.setattr(staged, "load_call_records", lambda _: pending)
    monkeypatch.setenv("OPENROUTER_API_KEY", "unit-key")
    reconciled = []

    def reconcile(call_id, cost, *, evidence):
        assert Path(evidence).exists()
        reconciled.append((call_id, cost))
        pending[0]["cost_usd"] = cost

    monkeypatch.setattr(staged, "RunWriter", lambda _: SimpleNamespace(reconcile_call=reconcile))

    class Client:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def get(self, url, **kwargs):
            assert url == "https://openrouter.ai/api/v1/generation"
            return httpx.Response(
                status, json={"data": {"id": "gen-1", "is_byok": False, "total_cost": 0}}
            )

    monkeypatch.setattr(httpx, "Client", Client)
    assert staged.recover_unknown_bills(directory) is expected
    assert reconciled == ([("call-1", 0.0)] if expected else [])


def test_accounting_only_phase_is_charged_without_qualifying_a_model(qualifying_run, monkeypatch):
    config, directory, names, manifest, records, _ = qualifying_run
    excluded = directory.parent / "excluded"
    excluded.mkdir()
    (excluded / "manifest.json").write_bytes(orjson.dumps(manifest))
    monkeypatch.setattr(staged, "load_call_records", lambda _: records)
    result = staged.qualification(config, [(directory, names), (excluded, [])])
    assert result["calls"] == len(records) * 2
    assert result["sources"][1]["quality"]["models"] == {}
    assert set(result["models"]) == set(names)
