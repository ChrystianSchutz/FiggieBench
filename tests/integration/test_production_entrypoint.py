"""Production sizing and allowances are explicit before any provider is contacted."""

from pathlib import Path

import orjson
from typer.testing import CliRunner

import figgiebench.cli.main as cli
from figgiebench.runner.config import BenchmarkConfig, load_config

PROFILE = Path(__file__).resolve().parents[2] / "configs" / "production" / "high-end.yaml"


def test_production_pilot_uses_separate_seeds_and_an_explicit_allowance(monkeypatch):
    captured: list[BenchmarkConfig] = []

    def record(config, directory, **kwargs):
        captured.append(config)

    monkeypatch.setattr(cli, "_run_config", record)
    runner = CliRunner()
    result = runner.invoke(
        cli.app,
        ["production", "--budget-usd", "100", "--pilot-deals", "50", "--config", str(PROFILE)],
    )
    assert result.exit_code == 0, result.output
    config = captured[0]
    planned = load_config(PROFILE)
    assert config.deals == 50
    assert config.total_games == 200
    assert config.budget.max_cost_usd == 100
    assert config.seed_start + config.deals < planned.seed_start
    assert config.preflight.enabled and config.require_clean_git
    assert config.agents == planned.agents


def test_full_production_keeps_the_registered_sample_and_requires_budget(monkeypatch):
    captured: list[BenchmarkConfig] = []

    def record(config, directory, **kwargs):
        captured.append(config)

    monkeypatch.setattr(cli, "_run_config", record)
    runner = CliRunner()
    missing = runner.invoke(cli.app, ["production", "--config", str(PROFILE)])
    assert missing.exit_code != 0 and not captured
    result = runner.invoke(cli.app, ["production", "--budget-usd", "800", "--config", str(PROFILE)])
    assert result.exit_code == 0, result.output
    assert captured[0].deals == 200
    assert captured[0].budget.max_cost_usd == 800


def test_production_check_never_starts_model_generations(monkeypatch):
    checked: list[BenchmarkConfig] = []

    def check(config, directory):
        checked.append(config)

    def forbidden(*args, **kwargs):
        raise AssertionError("a read-only check must not call the runner")

    monkeypatch.setattr(cli, "capture_routes", check)
    monkeypatch.setattr(cli, "_run_config", forbidden)
    monkeypatch.setattr(cli, "_git_state", lambda: ("clean", False))
    result = CliRunner().invoke(
        cli.app, ["production", "--budget-usd", "800", "--check", "--config", str(PROFILE)]
    )
    assert result.exit_code == 0, result.output
    assert len(checked) == 1
    assert "zero model calls" in result.output


def test_default_production_is_a_small_explicit_sol_bridge(monkeypatch):
    captured: list[BenchmarkConfig] = []
    monkeypatch.setattr(
        cli, "_run_config", lambda config, *_args, **_kwargs: captured.append(config)
    )
    result = CliRunner().invoke(cli.app, ["production", "--budget-usd", "20"])
    assert result.exit_code == 0, result.output
    config = captured[0]
    assert config.deals == 10 and config.total_games == 40
    assert config.budget.max_cost_usd == 20
    assert {agent.id for agent in config.agents} == {"fundamentalist", "sol", "luna", "muse"}
    assert config.preflight.enabled and config.require_clean_git
    assert config.preflight.max_projected_cost_usd == 5.5
    assert config.concurrency == 4
    assert config.preflight.max_cost_usd == 4.5
    sol = next(agent for agent in config.agents if agent.id == "sol")
    assert sol.params["max_output_tokens"] == 128000
    route = sol.params["provider"]["extra_body"]["provider"]
    assert route["only"] == ["openai/flex"]
    assert not route["allow_fallbacks"]


def test_production_requires_a_conservative_per_call_reservation(tmp_path, monkeypatch):
    captured: list[BenchmarkConfig] = []
    monkeypatch.setattr(
        cli, "_run_config", lambda config, *_args, **_kwargs: captured.append(config)
    )
    payload = load_config(PROFILE).model_dump(mode="json")
    payload["budget"]["max_call_cost_usd"] = None
    unreserved = tmp_path / "unreserved.json"
    unreserved.write_bytes(orjson.dumps(payload))
    result = CliRunner().invoke(
        cli.app, ["production", "--budget-usd", "800", "--config", str(unreserved)]
    )
    assert result.exit_code == 1 and not captured
    assert "max_call_cost_usd" in result.output


def test_validate_warns_when_a_dollar_cap_admits_at_mean_cost(tmp_path):
    payload = load_config(PROFILE).model_dump(mode="json")
    reserved = CliRunner().invoke(cli.app, ["validate", str(PROFILE)])
    assert reserved.exit_code == 0, reserved.output
    assert "mean observed cost" not in reserved.output
    payload["budget"].update(max_cost_usd=10, max_call_cost_usd=None)
    unreserved = tmp_path / "unreserved.json"
    unreserved.write_bytes(orjson.dumps(payload))
    result = CliRunner().invoke(cli.app, ["validate", str(unreserved)])
    assert result.exit_code == 0, result.output
    assert "mean observed cost" in result.output
