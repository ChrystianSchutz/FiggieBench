from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scripts.contest_fit import FIELDS, METRICS, Scores, field_summary, focal_scores, paired_summary
from scripts.fit_order_signals import collect, fit
from scripts.write_run_note import run_key

from figgiebench.agents.algorithmic.order_signals import ORDER_SIGNALS


def test_cpu_comparison_resamples_deals_and_pairs_rotations():
    scores: Scores = {
        (arm, seed, r): [r + (seed if arm == "flow" else 0)] * len(METRICS)
        for arm in ("baseline", "flow")
        for seed in (-2, 4)
        for r in range(4)
    }
    results = paired_summary(scores, [-2, 4])
    assert results["Profit"] == [1.5, 2.5, 1, -2, 4]


def test_field_bootstrap_preserves_opposite_effects_on_same_deal():
    arms: dict[int, Scores] = {}
    for t, sign in ((32, 1), (48, -1)):
        arms[t] = {
            (f"{field}-{p}", s, r): [r + (sign * s if p == "treatment" else 0)] * len(METRICS)
            for field in FIELDS
            for p in ("treatment", "control")
            for s in (1, 3)
            for r in range(4)
        }
    summary = field_summary(arms, [1, 3])
    assert summary["overall"]["Profit"] == [1.5, 1.5, 0, 0, 0]
    assert summary["retail-32"]["Profit"] == [1.5, 3.5, 2, 1, 3]
    with pytest.raises(ValueError, match="Both horizons"):
        field_summary({32: arms[32]}, [1, 3])


def test_cpu_comparison_scores_focal_forecasts_and_checks_opponents():
    game: dict[str, Any] = {
        "goal_suit": "hearts",
        "outcomes": [
            {
                "player_id": "p",
                "usage": {"calls": 0},
                "net_profit": 10,
                "trading_pnl": 5,
                "card_payout": 10,
                "majority_share": 45,
            },
            {"player_id": "q", "usage": {"calls": 0}},
        ],
        "decisions": [
            {
                "player_id": p,
                "accepted": True,
                "failure": None,
                "belief": {"hearts": prob, "clubs": 1 - prob, "diamonds": 0, "spades": 0},
            }
            for prob in (0.5, 1.0)
            for p in "pqrs"
        ],
    }
    assert focal_scores(game, "p", 8) == [10, 0.25, 0, 5, 10, 45]
    with pytest.raises(ValueError, match="Incomplete"):
        focal_scores(game, "p", 12)
    game["decisions"][1]["accepted"] = False
    with pytest.raises(ValueError, match="rejected"):
        focal_scores(game, "p", 8)


def test_training_uses_pre_trade_hands_and_only_the_aggressor():
    before = {"hearts": 3, "diamonds": 2, "clubs": 4, "spades": 1}
    after = {**before, "hearts": 2}
    outcomes = [
        {"player_id": "p", "initial_hand": before, "final_hand": after, "usage": {"calls": 0}},
        {"player_id": "q", "initial_hand": after, "final_hand": before, "usage": {"calls": 0}},
    ]
    game = {
        "outcomes": outcomes,
        "events": [
            {"event_type": "trade", "sim_time_ms": 5, "buyer": "q", "seller": "p", "suit": "hearts"}
        ],
        "decisions": [
            {
                "accepted": True,
                "failure": None,
                "player_id": "p",
                "trade_price": 8,
                "trade_suit": "hearts",
                "applied_at_ms": 5,
                "normalized_action": {"type": "sell", "suit": "hearts"},
            }
        ],
    }
    opportunities = np.zeros((7, 7))
    chosen = np.zeros((4, 2, 7, 7))
    collect(game, opportunities, chosen)
    assert opportunities.sum() == 4
    assert chosen.sum() == chosen[3, 1, 3, 2] == 1
    assert before["hearts"] == 3 and after["hearts"] == 2
    game["outcomes"] = [{"usage": {"calls": 1}, "player_id": "x", "initial_hand": before}]
    with pytest.raises(ValueError, match="CPU"):
        collect(game, opportunities, chosen)


def test_likelihood_shrinks_empty_cells_to_neutral_and_weights_are_bounded():
    total = np.zeros((7, 7))
    total[1, 1] = 100
    chosen = np.zeros((4, 2, 7, 7))
    with pytest.raises(ValueError, match="training examples"):
        fit(total, chosen)
    chosen[:, :, 1, 1] = 3
    assert not fit(total, chosen).any()
    weights = np.asarray(ORDER_SIGNALS)
    assert weights.shape == (4, 2, 7, 7)
    assert weights.min() >= -2 and weights.max() <= 1.5


def test_external_archive_requires_explicit_matching_mirror(tmp_path, monkeypatch):
    workspace = tmp_path.resolve()
    logical = workspace / "results" / "example"
    archive = workspace / "other"
    assert run_key(workspace, logical) == "results/example"
    with pytest.raises(ValueError):
        run_key(workspace, logical / ".." / ".." / "escape")
    # Emulate a Windows junction without requiring symbolic-link privileges.
    original = Path.resolve
    monkeypatch.setattr(
        Path, "resolve", lambda path: archive / "example" if path == logical else original(path)
    )
    with pytest.raises(ValueError, match="External run"):
        run_key(workspace, logical)
    with pytest.raises(ValueError, match="External run"):
        run_key(workspace, logical, archive / "wrong")
    assert run_key(workspace, logical, archive) == "results/example"
