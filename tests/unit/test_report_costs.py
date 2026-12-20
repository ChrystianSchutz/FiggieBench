"""Public game prices retain the cost of failed and replayed final attempts."""

from pathlib import Path

import orjson
import pytest
from scripts import build_assisted_report as report

from figgiebench.runner.config import load_config


@pytest.mark.parametrize("is_final", [True, False])
@pytest.mark.parametrize("unknown", [True, False])
def test_game_price_amortizes_failed_attempts_without_inventing_unknown_costs(
    tmp_path: Path, monkeypatch, is_final: bool, unknown: bool
):
    directory = tmp_path / "phase"
    directory.mkdir()
    config = load_config("configs/production/cheap-league-assisted.yaml")
    manifest = {
        "status": "completed",
        "config": config.model_dump(mode="json"),
        "git_sha": "fixture",
        "git_dirty": False,
        "config_hash": config.config_hash(),
        "completed_games": 1,
        "void_games": 1,
        "budget": {"limits": {"max_call_cost_usd": 0.12}},
    }
    (directory / "manifest.json").write_bytes(orjson.dumps(manifest))
    (directory / "calls.jsonl").write_bytes(b"fixture\n")
    calls = [
        {
            "player_id": "luna",
            "cost_usd": None if unknown and index == 0 else 0.001,
            "call_outcome": "ok",
            "output_tokens": 10,
            "reasoning_tokens": 0,
            "wall_latency_ms": 20,
        }
        for index in range(24)
    ]
    games = [
        {"status": status, "outcomes": [{"player_id": "luna"}]} for status in ("complete", "void")
    ]
    monkeypatch.setattr(report, "load_call_records", lambda _: calls)
    monkeypatch.setattr(report, "load_game_records", lambda _: iter(games))
    data = report.collect(tmp_path, directory if is_final else tmp_path / "unplayed")
    row = data["experiments"][0]["models"][0]
    assert row["completed_seat_games"] == 1
    assert row["calls"] == 24
    if unknown:
        assert row["usd_per_game"] is None
        assert row["usd_per_12_calls"] is None
        assert data["unknown_cost_reserved_usd"] == 0.12
    else:
        assert row["usd_per_12_calls"] == pytest.approx(0.012)
        assert row["usd_per_game"] == pytest.approx(0.024 if is_final else 0.012)
        assert data["known_call_cost_usd"] == pytest.approx(0.024)


@pytest.mark.parametrize("tampered", [False, True])
def test_report_preserves_frozen_schedule_after_working_config_changes(
    tmp_path, monkeypatch, tampered
):
    directory = tmp_path / "phase"
    directory.mkdir()
    config = load_config("configs/production/cheap-league-assisted.yaml")
    manifest = {
        "status": "completed",
        "config": config.model_dump(mode="json"),
        "git_sha": "fixture",
        "git_dirty": False,
        "config_hash": "tampered" if tampered else config.config_hash(),
        "completed_games": 0,
        "budget": {"limits": {"max_call_cost_usd": 0.12}},
    }
    (directory / "manifest.json").write_bytes(orjson.dumps(manifest))
    (directory / "calls.jsonl").write_bytes(b"fixture\n")

    def changed_working_config(_):
        raise AssertionError("An existing experiment must not reread the current registration")

    monkeypatch.setattr(report, "load_config", changed_working_config)
    monkeypatch.setattr(report, "load_call_records", lambda _: [])
    monkeypatch.setattr(report, "load_game_records", lambda _: iter(()))
    if tampered:
        with pytest.raises(ValueError, match="configuration hash"):
            report.collect(tmp_path, directory)
    else:
        data = report.collect(tmp_path, directory)
        assert data["source_config_hash"] == config.config_hash()
        assert data["design"]["table_games"] == config.total_games
        assert data["design"]["independent_deals"] == config.deals
