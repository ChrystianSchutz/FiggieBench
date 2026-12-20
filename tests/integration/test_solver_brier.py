"""Score synthetic forecasts through the same engine and ledger path as the study."""

from collections.abc import Mapping, Sequence

import numpy as np
import pytest
from scripts import solver_study

from figgiebench.agents.base import BaseAgent
from figgiebench.engine.agent import Decision
from figgiebench.engine.cards import DeckConfiguration
from figgiebench.engine.config import GameConfig, MarketConfig, Scheduler
from figgiebench.engine.deal import deal_round
from figgiebench.engine.state import Observation
from figgiebench.inference.belief import BeliefState
from figgiebench.runner.rotation import GamePlan


class _ForecastSeat(BaseAgent):
    def __init__(self, agent_id: str, forecasts: Sequence[BeliefState | None]) -> None:
        super().__init__(agent_id)
        self.forecasts = iter(forecasts)

    async def act(self, observation: Observation) -> Decision:
        return Decision(belief=next(self.forecasts))


def test_stored_brier_uses_last_reported_forecast_and_actual_paying_suit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Twelve spades force clubs to pay. The forecasts are fixed test inputs.
    deck = DeckConfiguration.from_counts(spades=12, clubs=10, hearts=8, diamonds=10)
    deal = deal_round(np.random.default_rng(19), configuration=deck)
    correct = BeliefState(spades=0, clubs=1, hearts=0, diamonds=0)
    wrong = BeliefState(spades=1, clubs=0, hearts=0, diamonds=0)
    uniform = BeliefState(spades=0.25, clubs=0.25, hearts=0.25, diamonds=0.25)
    forecasts = {
        "oracle": (wrong, correct, None),
        "wrong": (correct, wrong, None),
        "uniform": (wrong, uniform, None),
        "abstain": (None, None, None),
    }

    def build_fixture(agent_id: str, role: str, params: Mapping[str, object]) -> _ForecastSeat:
        return _ForecastSeat(agent_id, forecasts[role])

    monkeypatch.setattr(solver_study, "build_agent", build_fixture)
    plan = GamePlan("brier-fixture", "fixture", 0, 19, 0, tuple(forecasts), deal, "fixture:0")
    game = GameConfig(market=MarketConfig(scheduler=Scheduler.ROUND_ROBIN, max_decisions=12))
    row = solver_study.play((plan, {role: (role, {}) for role in forecasts}, game))

    assert row["goal"] == "clubs"
    assert all(outcome["actions"] == 3 for outcome in row["outcomes"].values())
    scores = {role: outcome["brier"] for role, outcome in row["outcomes"].items()}
    # Expand ||p - e_clubs||² as 1 - 2*p_clubs + ||p||², independently of play().
    for role, forecast in (("oracle", correct), ("wrong", wrong), ("uniform", uniform)):
        norm_squared = sum(p * p for p in forecast.as_array())
        assert scores[role] == 1 - 2 * forecast.clubs + norm_squared
    assert scores == {"oracle": 0.0, "wrong": 2.0, "uniform": 0.75, "abstain": None}
