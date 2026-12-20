"""Benchmark configuration validation."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from figgiebench.runner.config import BenchmarkConfig, load_config
from figgiebench.runner.rotation import rotate

MINIMAL = {
    "name": "test",
    "deals": 5,
    "agents": [
        {"id": "a", "type": "noise"},
        {"id": "b", "type": "seller"},
        {"id": "c", "type": "spread"},
        {"id": "d", "type": "fundamentalist"},
    ],
    "populations": [{"name": "p1", "agents": ["a", "b", "c", "d"]}],
}


def build(**overrides) -> BenchmarkConfig:
    payload = {**MINIMAL, **overrides}
    return BenchmarkConfig.model_validate(payload)


def test_minimal_config_is_valid():
    config = build()
    assert config.total_games == 5 * 4
    assert config.games_per_population == 20


def test_seat_rotation_off_means_one_game_per_deal():
    assert build(seat_rotation=False).total_games == 5


def test_unknown_keys_are_rejected():
    with pytest.raises(ValueError, match="Extra inputs"):
        build(unknwon_key=1)


def test_population_must_reference_declared_agents():
    with pytest.raises(ValueError, match="unknown agents"):
        build(populations=[{"name": "p", "agents": ["a", "b", "c", "zzz"]}])


def test_population_must_seat_the_right_number_of_agents():
    with pytest.raises(ValueError, match="seats 3 agents"):
        build(populations=[{"name": "p", "agents": ["a", "b", "c"]}])


def test_population_may_not_seat_an_agent_twice():
    with pytest.raises(ValueError, match="same agent twice"):
        build(populations=[{"name": "p", "agents": ["a", "a", "b", "c"]}])


def test_agent_ids_must_be_unique():
    duplicated = [*MINIMAL["agents"], {"id": "a", "type": "noise"}]  # type: ignore[misc]
    with pytest.raises(ValueError, match="unique"):
        build(agents=duplicated, populations=[{"name": "p", "agents": ["a", "b", "c", "d"]}])


def test_at_least_one_population_is_required():
    with pytest.raises(ValueError, match="at least one population"):
        build(populations=[])


def test_evaluation_settings_are_range_checked():
    with pytest.raises(ValueError, match="confidence_level"):
        build(evaluation={"confidence_level": 0.4})
    with pytest.raises(ValueError, match="bootstrap_samples"):
        build(evaluation={"bootstrap_samples": 10})
    with pytest.raises(ValueError, match="belief checkpoints"):
        build(evaluation={"belief_checkpoints": [1.5]})


def test_config_hash_is_stable_and_sensitive():
    first = build()
    assert first.config_hash() == build().config_hash()
    assert first.config_hash() != build(deals=6).config_hash()


def test_engine_config_round_trips():
    config = build(rules={"duration_ms": 60_000}, market={"max_decisions": 42})
    engine = config.to_game_config()
    assert engine.rules.duration_ms == 60_000
    assert engine.market.max_decisions == 42


def test_load_config_reads_yaml(tmp_path: Path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(MINIMAL), encoding="utf-8")
    assert load_config(path).name == "test"


def test_load_config_rejects_a_non_mapping(tmp_path: Path):
    path = tmp_path / "config.yaml"
    path.write_text("- just\n- a list\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must contain a YAML mapping"):
        load_config(path)


def test_shipped_configs_are_valid():
    for path in sorted(Path("configs/benchmark").glob("*.yaml")):
        assert load_config(path).name


class TestRotation:
    def test_rotation_is_a_left_shift(self):
        assert rotate(["a", "b", "c", "d"], 1) == ("b", "c", "d", "a")
        assert rotate(["a", "b", "c", "d"], 0) == ("a", "b", "c", "d")
        assert rotate(["a", "b", "c", "d"], 4) == ("a", "b", "c", "d")

    def test_every_agent_holds_every_seat_exactly_once(self):
        agents = ["a", "b", "c", "d"]
        seatings = [rotate(agents, r) for r in range(4)]
        for agent in agents:
            seats = sorted(seating.index(agent) for seating in seatings)
            assert seats == [0, 1, 2, 3]

    def test_rotation_of_an_empty_list(self):
        assert rotate([], 3) == ()
