"""Golden tests: pin behaviour so unintended changes show up as a diff.

Regenerate with ``uv run python scripts/generate_golden.py`` and only when the change
is deliberate. A diff here means published results are no longer comparable, which
calls for a benchmark-version bump.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from figgiebench.agents import build_agent
from figgiebench.engine.cards import SuitCounts
from figgiebench.engine.config import GameConfig, MarketConfig, Scheduler
from figgiebench.engine.game import GameEngine
from figgiebench.engine.state import GameRules
from figgiebench.inference.posterior import posterior_from_hand
from figgiebench.inference.valuation import ReferenceValuation

DATA = Path(__file__).parent / "data"


def load(name: str) -> dict:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", sorted(load("inference.json")))
def test_inference_matches_golden(case: str):
    expected = load("inference.json")[case]
    hand = SuitCounts(**expected["hand"])
    posterior = posterior_from_hand(hand)

    assert list(posterior.probabilities) == pytest.approx(expected["deck_posterior"], abs=1e-9)
    assert posterior.goal_probabilities().as_dict() == pytest.approx(
        expected["goal_probabilities"], abs=1e-9
    )

    valuations = ReferenceValuation().evaluate(posterior, hand, rules=GameRules()).as_dict()
    for suit, row in expected["valuations"].items():
        for key, value in row.items():
            actual = valuations[suit][key]
            if isinstance(value, str):
                assert actual == value
            else:
                assert actual == pytest.approx(value, abs=1e-4), f"{case}/{suit}/{key}"


@pytest.mark.parametrize("case", sorted(load("games.json")))
async def test_game_matches_golden(case: str):
    expected = load("games.json")[case]
    seed = int(case.removeprefix("seed_"))
    agents = [build_agent(f"{kind}_{i}", kind) for i, kind in enumerate(expected["agents"])]
    config = GameConfig(market=MarketConfig(scheduler=Scheduler.ROUND_ROBIN, max_decisions=200))
    result = await GameEngine(
        game_id=f"golden-{seed}", seed=seed, agents=agents, config=config
    ).run()

    assert result.settlement.goal_suit.value == expected["goal_suit"]
    assert result.settlement.goal_size == expected["goal_size"]
    assert len(result.trades) == expected["trades"]
    assert len(result.decisions) == expected["decisions"]
    for outcome, row in zip(result.outcomes, expected["outcomes"], strict=True):
        assert outcome.player_id == row["player_id"]
        assert outcome.final_cash == row["final_cash"]
        assert outcome.goal_cards == row["goal_cards"]
        assert outcome.final_wealth == row["final_wealth"]
        assert outcome.net_profit == row["net_profit"]
