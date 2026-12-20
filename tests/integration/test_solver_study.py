"""Regression coverage for paired seats and the statistical unit of the solver study."""

from pathlib import Path

from scripts.solver_report import interval, summarize
from scripts.solver_study import play

from figgiebench.engine.config import GameConfig, MarketConfig, Scheduler
from figgiebench.engine.state import GameRules
from figgiebench.runner.config import load_config
from figgiebench.runner.rotation import build_plan
from figgiebench.runner.tournament import BenchmarkRunner


async def test_showcase_uses_normal_config_and_tournament_entrypoints():
    config_file = Path(__file__).parents[2] / "configs/benchmark/solver-showcase.yaml"
    config = load_config(config_file).model_copy(update={"deals": 1})
    outcome = await BenchmarkRunner(config).run()
    assert len(outcome.results) == 4 and not outcome.failed_games
    for result in outcome.results:
        assert len(result.decisions) == 96
        assert all(d.failure is None and d.accepted for d in result.decisions)


def test_equivalent_policies_get_identical_outcomes_under_substitution():
    opponents = ["noise", "seller", "spread"]
    plans = build_plan(
        populations=[("a", ["first", *opponents]), ("b", ["second", *opponents])],
        deals=1,
        seed_start=13,
        rules=GameRules(),
    )
    specs: dict[str, tuple[str, dict[str, object]]] = {name: (name, {}) for name in opponents}
    specs.update(first=("noise", {}), second=("noise", {}))
    game = GameConfig(market=MarketConfig(scheduler=Scheduler.POISSON, max_decisions=24))
    for i in range(4):
        left = play((plans[i], specs, game))
        right = play((plans[i + 4], specs, game))
        assert left["outcomes"].pop("first") == right["outcomes"].pop("second")
        assert left["outcomes"] == right["outcomes"]


def test_paired_interval_removes_common_deal_shock():
    data = {}
    for seed, shock in enumerate((-90, -60, 0, 180)):
        row = dict.fromkeys(
            (
                "cash_flow",
                "cards",
                "majority",
                "maker_fills",
                "taker_fills",
                "rejections",
                "actions",
            ),
            0,
        )
        data[seed] = [{**row, "profit": shock + 7, "brier": None}] * 4
    stats = summarize(data, {0: -90, 1: -60, 2: 0, 3: 180}, 0.975)
    assert stats["delta"] == 7
    assert stats["interval"] == [7, 7]
    assert (stats["deals"], stats["games"]) == (4, 16)
    assert stats["brier"] is None
    assert interval([-50, 50])[0] < 0
