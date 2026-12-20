from collections import Counter
from itertools import pairwise

import pytest
from scripts.solver_seating_sensitivity import (
    Field,
    missing_jobs,
    paired_estimates,
    predecessor_counts,
    render_seating_section,
    summarize,
)
from scripts.solver_study import TableOutcome, TableRow

from figgiebench.agents.registry import build_agent
from figgiebench.engine.config import GameConfig, MarketConfig, Scheduler
from figgiebench.engine.game import run_game
from figgiebench.runner.config import BenchmarkConfig
from figgiebench.runner.rotation import rotate


def row(seed: int, seats: tuple[str, ...], ordinal: int, field: str) -> TableRow:
    outcomes = {
        name: TableOutcome(
            seat=i,
            profit=(i - 1) * seed,
            cash_flow=0,
            majority=0,
            cards=0,
            goal_cards=0,
            maker_fills=0,
            taker_fills=0,
            rejections=0,
            actions=24,
            brier=None,
        )
        for i, name in enumerate(seats)
    }
    return TableRow(
        game="fixture",
        seed=seed,
        population=field,
        rotation=ordinal,
        goal="clubs",
        outcomes=outcomes,
    )


def test_grid_reuses_exactly_four_without_counting_duplicates():
    lineup = ("random", "spread", "hoarder", "taker")
    cfg = BenchmarkConfig.model_validate(
        {
            "name": "fixture",
            "seed_start": 25,
            "deals": 2,
            "agents": [{"id": n, "type": "random"} for n in lineup],
            "populations": [{"name": "direct", "agents": list(lineup)}],
        }
    )
    original = {
        (s, rotate(lineup, i)): row(s, rotate(lineup, i), i, "direct")
        for i in range(4)
        for s in (25, 26)
    }
    field = Field("fixture", cfg, lineup, original, "fixture")
    added = [
        row(plan.deal_seed, plan.seating, plan.rotation, field.name)
        for plan, _, _ in missing_jobs(field)
    ]
    assert len(added) == 40
    summary = summarize(field, added)
    assert summary["added"] + summary["reused"] == 48
    assert len(summary["contrasts"]) == 6
    assert {p["full"] for p in summary["predecessors"]} == {48 * 95 // 12}
    assert "Realized predecessor" in render_seating_section({"fixture": summary})
    with pytest.raises(ValueError, match="Duplicate"):
        summarize(field, [*added, added[0]])
    with pytest.raises(ValueError, match="Incomplete"):
        summarize(field, added[1:])


async def test_reconstructed_predecessors_match_actual_engine_decisions():
    seats = ("a", "b", "c", "d")
    for seed in (199, 205):
        game = await run_game(
            game_id="fixture",
            seed=seed,
            agents=[build_agent(a, "random") for a in seats],
            config=GameConfig(
                market=MarketConfig(scheduler=Scheduler.ROUND_ROBIN, max_decisions=17)
            ),
        )
        order = [d.player_id for d in game.decisions]
        assert predecessor_counts(seed, seats, 17) == Counter(pairwise(order))


def test_matched_bootstrap_uses_the_same_resampled_deals_for_change():
    cyclic, full, change = paired_estimates([-50, 0, 50], [-45, 5, 55])
    assert cyclic["low"] < 0 < cyclic["high"]
    assert change == {"mean": 5, "low": 5, "high": 5}
    assert full["mean"] == 5
