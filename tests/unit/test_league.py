from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from figgiebench.cli.main import _preflight_cost_projection
from figgiebench.evaluation.ratings import rate_league
from figgiebench.runner.budget import BudgetGuard
from figgiebench.runner.config import BenchmarkConfig, load_config
from figgiebench.runner.tournament import BenchmarkRunner, estimate_run


def test_paid_league_is_balanced_connected_and_cost_bounded():
    config = load_config(Path("configs/production/cheap-league.yaml"))
    plans = BenchmarkRunner(config).plan()
    models = {agent.id for agent in config.agents if agent.type == "llm"}
    assert len(plans) == config.total_games == 160
    assert len({plan.deal_seed for plan in plans}) == 20
    assert Counter(
        agent for plan in plans for agent in plan.seating if agent in models
    ) == dict.fromkeys(models, 80)
    for model in models:
        assert Counter(
            plan.seating.index(model) for plan in plans if model in plan.seating
        ) == dict.fromkeys(range(4), 20)
    for left, right in combinations(models, 2):
        shared = [p for p in plans if {left, right} <= set(p.seating)]
        assert len(shared) == 32
        assert len({p.deal_seed for p in shared}) == len(shared) // 4
    assert estimate_run(config)["estimated_model_calls"] == 5760
    assert config.budget.max_cost_usd == 9.3
    assert config.budget.max_cost_usd + 0.166 + 5 * 0.1 < 10
    assert config.preflight.max_cost_usd == 3.0
    assert config.require_clean_git and config.preflight.enabled
    for agent in config.agents:
        if agent.type == "llm":
            params = agent.params
            assert params["provider"]["base_url"] == "https://openrouter.ai/api/v1"
            reasoning = params["provider"]["extra_body"]["reasoning"]
            assert params["max_output_tokens"] >= 32000
            assert "max_tokens" not in reasoning
            assert reasoning["enabled"]
            assert not params["provider"]["extra_body"]["provider"]["allow_fallbacks"]


def test_archived_seven_league_has_equal_seats_direct_pairs_and_bridge_settings():
    config = load_config("configs/archive/cheap-league-seven-assisted-free-mercury.yaml")
    plans = BenchmarkRunner(config).plan()
    agents = {agent.id: agent for agent in config.agents if agent.type == "llm"}
    assert len(agents) == 7
    assert len(plans) == 112
    assert len({plan.deal_seed for plan in plans}) == 14
    for agent in agents:
        appearances = [plan for plan in plans if agent in plan.seating]
        assert len(appearances) == 56
        assert Counter(plan.seating.index(agent) for plan in appearances) == dict.fromkeys(
            range(4), 14
        )
        for opponent in ["fundamentalist", *(other for other in agents if other != agent)]:
            shared = [plan for plan in appearances if opponent in plan.seating]
            assert len(shared) == 24
            assert len({plan.deal_seed for plan in shared}) == 6
    assert sum(sum(agent in agents for agent in plan.seating) * 12 for plan in plans) == 4704
    assert estimate_run(config)["estimated_model_calls"] >= 4704
    assert config.budget.max_cost_usd is not None
    assert config.budget.max_cost_usd + 0.1655065078 + 0.5 + 0.5 + 0.030602787 + 0.3 < 10
    assert all(agent.params["track"] == "assisted" for agent in agents.values())
    assert agents["jev"].params["action_menu"] == "market_grid_v2"
    assert agents["deepseek"].params["max_output_tokens"] == 262144
    assert agents["mimo"].params["max_output_tokens"] == 131072
    assert "mercury" not in agents
    assert agents["mercury_decide"].params["provider"]["min_interval_s"] >= 3
    bridge = load_config("configs/production/bridge-sol.yaml")
    for bridge_agent in bridge.agents:
        if bridge_agent.id in {"luna", "muse"}:
            assert bridge_agent.params == agents[bridge_agent.id].params


def test_current_six_league_is_balanced_without_free_quota_dependency():
    config = load_config("configs/production/cheap-league-assisted.yaml")
    plans = BenchmarkRunner(config).plan()
    models = {a.id for a in config.agents if a.type == "llm"}
    assert models == {"luna", "muse", "deepseek", "glm", "solar", "jev"}
    assert len(models) == 6 and len(plans) == 80
    assert len({p.deal_seed for p in plans}) == 10
    assert Counter(a for p in plans for a in p.seating if a in models) == dict.fromkeys(models, 40)
    for a in models:
        appearances = [p for p in plans if a in p.seating]
        assert Counter(p.seating.index(a) for p in appearances) == dict.fromkeys(range(4), 10)
        assert all("fundamentalist" in p.seating for p in appearances)
    for a, b in combinations(models, 2):
        shared = [p for p in plans if {a, b} <= set(p.seating)]
        assert len(shared) == 16 and len({p.deal_seed for p in shared}) == 4
    assert all(
        not a.params["provider"]["model"].endswith(":free")
        for a in config.agents
        if a.type == "llm"
    )
    assert sum(len(models & set(p.seating)) * 12 for p in plans) == 2880


async def test_small_sol_bridge_keeps_reservation_room_after_a_passing_forecast():
    payload = load_config("configs/production/bridge-sol.yaml").model_dump(mode="json")
    payload["budget"]["max_cost_usd"] = 10
    config = BenchmarkConfig.model_validate(payload)
    quality = {
        "models": {
            a.id: {"calls": 144, "known_cost_usd": 0.3} for a in config.agents if a.type == "llm"
        }
    }
    projection = _preflight_cost_projection(config, quality, {"spent_usd": 0.9})
    assert projection["passed"]
    budget = BudgetGuard(max_cost_usd=10, max_call_cost_usd=config.budget.max_call_cost_usd)
    budget.restore(
        spent_usd=0.9 + projection["expected_final_cost_usd"],
        calls=1800,
        priced_calls=1800,
        unpriced_calls=0,
        games=39,
    )
    for _ in range(config.concurrency):
        assert await budget.reserve() is None
    assert config.preflight.max_projected_cost_usd is not None
    assert config.budget.max_call_cost_usd is not None
    assert config.budget.max_cost_usd is not None
    assert (
        config.preflight.max_projected_cost_usd
        + config.concurrency * config.budget.max_call_cost_usd
        < config.budget.max_cost_usd
    )
    for row in quality["models"].values():
        row["known_cost_usd"] = 0.555
    # This still fits the dollar cap but leaves insufficient parallel reservation room.
    assert not _preflight_cost_projection(config, quality, {"spent_usd": 1.665})["passed"]


@pytest.mark.parametrize("indices", [[], [0, 0], [-1], [25]])
def test_invalid_sparse_deals_are_rejected(indices):
    payload = load_config("configs/production/cheap-league.yaml").model_dump(mode="json")
    payload["populations"][0]["deal_indices"] = indices
    with pytest.raises(ValueError, match="deal_indices"):
        BenchmarkConfig.model_validate(payload)


@pytest.mark.parametrize(
    "selected", [[], ["missing"], ["split-00-a"], ["split-00-a", "split-00-a"]]
)
def test_invalid_preflight_subset_is_rejected(selected):
    payload = load_config("configs/production/cheap-league.yaml").model_dump(mode="json")
    payload["preflight"]["populations"] = selected
    with pytest.raises(ValueError, match="preflight populations"):
        BenchmarkConfig.model_validate(payload)


def frame(*, tied: bool = False, disconnected: bool = False, deals: int = 4) -> pl.DataFrame:
    rows = []
    for deal in range(deals):
        groups = [["anchor", "a", "b", "c"]]
        if disconnected:
            groups.append(["d", "e", "f", "g"])
        for group_index, group in enumerate(groups):
            for rotation in range(4):
                for i, agent in enumerate(group):
                    profit = 0 if tied else (len(group) - i) * 10 + deal * (i - 1)
                    rows.append(
                        {
                            "game_id": f"{group_index}-{deal}-{rotation}",
                            "block_id": f"{group_index}-{deal}",
                            "rotation": rotation,
                            "seed": deal,
                            "player_id": agent,
                            "net_profit": profit,
                            "status": "complete",
                        }
                    )
    return pl.DataFrame(rows)


def test_ratings_are_order_invariant_finite_and_anchored():
    games = frame()
    first = rate_league(games, anchor="anchor", samples=100)
    shuffled = rate_league(
        games.sample(fraction=1, shuffle=True, seed=72), anchor="anchor", samples=100
    )
    assert first == shuffled
    assert first["independent_deals"] == 4
    assert first["valid_bootstrap_samples"] == 100
    assert first["ratings"][0]["agent_id"] == "anchor"
    assert first["ratings"][0]["rating"] == 1000
    assert all(np.isfinite(row["rating"]) for row in first["ratings"])
    assert all(pair["games"] == 16 and pair["deal_seeds"] == 4 for pair in first["coverage"])


def test_all_ties_are_equal_ratings_and_half_scores():
    result = rate_league(frame(tied=True), anchor="anchor", samples=100)
    assert all(row["rating"] == row["low"] == row["high"] == 1000 for row in result["ratings"])
    assert all(pair["score_rate"] == 0.5 for pair in result["coverage"])


def test_disconnected_models_need_bridge_games():
    with pytest.raises(ValueError, match="disconnected"):
        rate_league(frame(disconnected=True), anchor="anchor", samples=100)


def test_partial_rotations_cannot_enter_ratings():
    with pytest.raises(ValueError, match="rotation blocks"):
        rate_league(frame().slice(1), anchor="anchor", samples=100)


def test_single_deal_cannot_produce_confidence_interval():
    with pytest.raises(ValueError, match="two independent"):
        rate_league(frame(deals=1), anchor="anchor", samples=100)


def test_cost_projection_includes_preflight_and_safety_margin():
    config = load_config("configs/production/cheap-league.yaml")
    quality = {
        "models": {
            agent.id: {"calls": 144, "known_cost_usd": 0.1}
            for agent in config.agents
            if agent.type == "llm"
        }
    }
    projection = _preflight_cost_projection(config, quality, {"spent_usd": 0.6})
    assert projection["expected_final_cost_usd"] == pytest.approx(4)
    assert projection["guarded_total_cost_usd"] == pytest.approx(6.6)
    assert projection["passed"]
    quality["models"]["deepseek"]["known_cost_usd"] = 1
    assert not _preflight_cost_projection(config, quality, {"spent_usd": 1.5})["passed"]
