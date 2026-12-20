import json
from pathlib import Path

import pytest
from scripts.contest_match import (
    PLAYERS,
    Row,
    _decision_calls,
    _validate_calls,
    attribution,
    recompute_local,
    summarize,
)

from figgiebench.agents.registry import build_agent
from figgiebench.agents.replay import ReplayAgent
from figgiebench.engine.actions import NoOp
from figgiebench.engine.cards import SuitCounts
from figgiebench.engine.game import run_game
from figgiebench.engine.state import GameRules
from figgiebench.runner.config import load_config
from figgiebench.runner.rotation import rotate


async def test_local_reconstruction_checks_forecasts_and_digests_without_provider():
    path = Path(__file__).parents[2] / "configs/benchmark/contest-v5-20261212.yaml"
    cfg = load_config(path)
    agents = [
        ReplayAgent(p, [NoOp()] * 8)
        if p == "astra63"
        else build_agent(p, cfg.agent_spec(p).type, cfg.agent_spec(p).params)
        for p in PLAYERS
    ]
    result = await run_game(game_id="fixture", seed=814, agents=agents, config=cfg.to_game_config())
    game = result.as_dict()
    await recompute_local(game, cfg)
    decision = next(d for d in game["decisions"] if d["player_id"] == "contest")
    decision["belief"] = {}
    with pytest.raises(ValueError, match="local belief differs"):
        await recompute_local(game, cfg)
    decision["observation_digest"] = "invalid"
    with pytest.raises(ValueError, match="observation_digest"):
        await recompute_local(game, cfg)


@pytest.mark.parametrize("initiator", ["buyer", "seller"])
def test_fill_attribution_accounts_for_bystanders_and_reconciles(initiator):
    game: Row = {
        "goal_suit": "spades",
        "deal": {"goal_size": 10},
        "events": [
            {
                "event_type": "trade",
                "buyer": "buyer",
                "seller": "seller",
                "price": 7,
                "suit": "spades",
                "aggressor": initiator,
            }
        ],
        "outcomes": [
            {
                "player_id": p,
                "seat": seat,
                "net_profit": profit,
                "initial_hand": SuitCounts(before, 2, 2, 2).as_dict(),
                "final_hand": SuitCounts(after, 2, 2, 2).as_dict(),
            }
            for seat, (p, before, after, profit) in enumerate(
                [
                    ("buyer", 3, 4, 83),
                    ("seller", 2, 1, -33),
                    ("leader", 3, 3, -20),
                    ("other", 2, 2, -30),
                ]
            )
        ],
    }
    parts = attribution([game], GameRules())
    assert parts["buyer"]["buy" if initiator == "buyer" else "bid"] == 53
    assert parts["seller"]["sell" if initiator == "seller" else "offer"] == -3
    assert parts["leader"]["other_trades"] == -50
    assert parts["other"]["other_trades"] == 0
    game["outcomes"][1]["net_profit"] += 1
    with pytest.raises(ValueError, match="reconcile"):
        attribution([game], GameRules())


def test_difference_uses_all_rotations_and_resamples_whole_deals():
    games = []
    for seed, advantage in [(1, 21), (2, -15)]:
        for r in range(4):
            scores = [
                {
                    "player_id": p,
                    "seat": seat,
                    "net_profit": seat + (advantage if p == "contest" else 0),
                }
                for seat, p in enumerate(rotate(PLAYERS, r))
            ]
            games.append(
                {
                    "population": "duel",
                    "rotation": r,
                    "seed": seed,
                    "deal": {"seed": seed},
                    "outcomes": scores,
                    "status": "complete",
                }
            )
    report = summarize(games, [1, 2])
    assert report["deal_differences"] == {1: 21, 2: -15}
    assert report["contest_minus_astra"] == 3
    assert report["exploratory_95pct"] == [-15, 21]
    with pytest.raises(ValueError, match="Missing"):
        summarize(games[1:], [1, 2])


@pytest.fixture
def one_turn_each() -> Row:
    return {
        "game_id": "g1",
        "decisions": [
            {
                "player_id": p,
                "failure": None,
                "accepted": True,
                "metadata": {"call_id": "c1"},
                "raw_response": "recorded",
            }
            for p in PLAYERS
        ],
        "outcomes": [{"player_id": p, "usage": {"calls": int(p == "astra63")}} for p in PLAYERS],
    }


def test_decision_integrity_rejects_reuse_or_local_calls(one_turn_each):
    game = one_turn_each
    assert _decision_calls([game], 4) == {"c1": "g1"}
    with pytest.raises(ValueError, match="repeated"):
        _decision_calls([game, game], 4)
    game["outcomes"][0]["usage"]["calls"] = 1
    with pytest.raises(ValueError, match="Unexpected call count"):
        _decision_calls([game], 4)


@pytest.mark.parametrize("attempt,text", [("a2", "recorded"), ("a1", "modified"), ("a1", "")])
def test_journal_requires_exact_response_from_original_attempt(
    tmp_path, one_turn_each, attempt, text
):
    started = {
        "event": "started",
        "call_id": "c1",
        "attempt_id": "a1",
        "game_id": "g1",
        "player_id": "astra63",
        "request": {"reasoning_effort": "medium"},
        "provider": {"provider": "subscription:codex", "model": "gpt-6.3-astra"},
    }
    returned = {"event": "returned", "call_id": "c1", "attempt_id": attempt, "text": text}
    (tmp_path / "calls.jsonl").write_text(
        json.dumps(started) + "\n" + json.dumps(returned) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Unmatched attempt"):
        _validate_calls(tmp_path, [one_turn_each], 4)
