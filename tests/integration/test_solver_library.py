"""Public solver presets match the evaluated policies and reset between rounds."""

from pathlib import Path
from typing import cast

import pytest

from figgiebench.agents import build_agent
from figgiebench.agents.algorithmic.external_shark import ExternalShark
from figgiebench.engine import run_game
from figgiebench.runner.config import load_config
from figgiebench.solver import SolverPreset, create_solver


async def test_public_solvers_match_the_frozen_showcase_and_reset_between_rounds():
    config = load_config(Path(__file__).parents[2] / "configs/benchmark/solver-showcase.yaml")
    control = [build_agent(spec.id, spec.type, spec.params) for spec in config.agents]
    agents = [
        create_solver("inventory_taker", "inventory_taker"),
        create_solver("adaptive_maker"),
        create_solver("hybrid_maker", "hybrid_maker"),
        build_agent("reference", "fundamentalist"),
    ]
    game = config.to_game_config()
    expected = await run_game(game_id="library", seed=73, agents=control, config=game)
    for _ in range(2):
        result = await run_game(game_id="library", seed=73, agents=agents, config=game)
        assert len(result.decisions) == 96
        assert all(d.accepted and not d.failure for d in result.decisions)
        assert [d.requested_action for d in result.decisions] == [
            d.requested_action for d in expected.decisions
        ]
        assert [o.net_profit for o in result.outcomes] == [o.net_profit for o in expected.outcomes]


def test_external_solver_presets_construct_without_source(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for preset in ("shark", "sharklive"):
        external = create_solver("external", preset)
        assert isinstance(external, ExternalShark)
        assert external.params()["preset"] == preset


def test_unknown_preset_names_the_available_choices():
    with pytest.raises(ValueError, match=r"Unknown solver preset.*inventory_taker"):
        create_solver("client", cast(SolverPreset, "typo"))
