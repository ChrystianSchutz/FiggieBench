"""Regenerate the golden fixtures in ``tests/golden/data``.

Golden files pin *current* behaviour so that an unintended change shows up as a diff.
They are not an independent check of correctness -- that is what the differential tests
against SciPy and the Monte Carlo deal in ``tests/unit`` are for. Regenerate only when
a change to the posterior, the valuation model or the engine is deliberate, and say so
in CHANGELOG.md with a benchmark-version bump.

Usage::

    uv run python scripts/generate_golden.py
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from figgiebench.agents import build_agent
from figgiebench.engine.cards import SuitCounts
from figgiebench.engine.config import GameConfig, MarketConfig, Scheduler
from figgiebench.engine.game import GameEngine
from figgiebench.engine.state import GameRules
from figgiebench.inference.posterior import posterior_from_hand
from figgiebench.inference.valuation import ReferenceValuation

DATA = Path(__file__).resolve().parents[1] / "tests" / "golden" / "data"

HANDS = {
    "long_spades": SuitCounts(spades=6, clubs=2, hearts=1, diamonds=1),
    "balanced": SuitCounts(spades=3, clubs=3, hearts=2, diamonds=2),
    "extreme": SuitCounts(spades=9, clubs=1),
    "goal_heavy": SuitCounts(spades=2, clubs=5, hearts=2, diamonds=1),
}

GAMES = [
    (1042, ["fundamentalist", "bottom_feeder", "noise", "seller"]),
    (7, ["fundamentalist", "spread", "pickoff", "tilt"]),
    (99, ["random", "hoarder", "chartist", "noise"]),
]


def inference_fixture() -> dict[str, object]:
    """Posteriors and valuations for a handful of representative hands."""
    rules = GameRules()
    model = ReferenceValuation()
    payload: dict[str, object] = {}
    for name, hand in HANDS.items():
        posterior = posterior_from_hand(hand)
        valuations = model.evaluate(posterior, hand, rules=rules)
        payload[name] = {
            "hand": hand.as_dict(),
            "deck_posterior": [round(p, 10) for p in posterior.probabilities],
            "goal_probabilities": {
                suit: round(value, 10)
                for suit, value in posterior.goal_probabilities().as_dict().items()
            },
            "valuations": {
                suit: {
                    key: (round(value, 6) if isinstance(value, float) else value)
                    for key, value in row.items()
                }
                for suit, row in valuations.as_dict().items()
            },
        }
    return payload


async def game_fixture() -> dict[str, object]:
    """Final balances for a few fully deterministic algorithmic games."""
    payload: dict[str, object] = {}
    for seed, kinds in GAMES:
        agents = [build_agent(f"{kind}_{i}", kind) for i, kind in enumerate(kinds)]
        config = GameConfig(market=MarketConfig(scheduler=Scheduler.ROUND_ROBIN, max_decisions=200))
        result = await GameEngine(
            game_id=f"golden-{seed}", seed=seed, agents=agents, config=config
        ).run()
        payload[f"seed_{seed}"] = {
            "agents": kinds,
            "goal_suit": result.settlement.goal_suit.value,
            "goal_size": result.settlement.goal_size,
            "trades": len(result.trades),
            "decisions": len(result.decisions),
            "outcomes": [
                {
                    "player_id": outcome.player_id,
                    "final_cash": outcome.final_cash,
                    "goal_cards": outcome.goal_cards,
                    "final_wealth": outcome.final_wealth,
                    "net_profit": outcome.net_profit,
                }
                for outcome in result.outcomes
            ],
        }
    return payload


def main() -> None:
    """Write both fixtures."""
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "inference.json").write_text(
        json.dumps(inference_fixture(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (DATA / "games.json").write_text(
        json.dumps(asyncio.run(game_fixture()), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"wrote fixtures to {DATA}")


if __name__ == "__main__":
    main()
