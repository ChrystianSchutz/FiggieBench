from __future__ import annotations

import pytest
from scripts.native_cap_control import FOCUS, JOBS, paired_summary
from scripts.solver_native_challenge import FIRST_SEED, LINEUP, TICKS, JsonRecord, native_game

from figgiebench.agents.algorithmic.external_shark import BLOBS, SOURCE_DIR


def tables(intervention: bool) -> list[JsonRecord]:
    rows = []
    for seed, rotation in JOBS:
        outcomes = {}
        for i, role in enumerate(LINEUP):
            common = 100 * (seed - FIRST_SEED) + rotation
            sign = 1 if i < 2 else -1
            outcomes[role] = {
                "seat": (i - rotation) % 4,
                "turns": TICKS,
                "operations": TICKS,
                "profit": sign * (common + int(intervention) * 4),
            }
        rows.append(
            {
                "seed": seed,
                "rotation": rotation,
                "deal_hash": str(seed),
                "goal": "clubs",
                "schedule_hash": str(2 * seed),
                "outcomes": outcomes,
            }
        )
    return rows


def test_paired_gap_retains_cross_arm_and_seat_covariance() -> None:
    result = paired_summary(tables(True), tables(False))
    for key in ("mean", "low", "high"):
        assert result["one_minus_twenty"]["paired_profit"][FOCUS][key] == 8
        assert result["one_minus_twenty"]["mean_profit"]["taker"][key] == 4


@pytest.mark.parametrize("field", ["deal_hash", "schedule_hash", "goal"])
def test_reject_mismatch_between_arms(field: str) -> None:
    one = tables(True)
    one[3][field] = "wrong"
    with pytest.raises(ValueError, match="deal or turn order mismatch"):
        paired_summary(one, tables(False))


@pytest.mark.skipif(
    not all((SOURCE_DIR / p).is_file() for p in BLOBS), reason="Optional native fixture"
)
def test_cap_is_applied_to_all_seats_in_original_engine() -> None:
    one = native_game((43, 0), ticks=6, max_ops_per_turn=1)
    twenty = native_game((43, 0), ticks=6)
    assert one["deal_hash"] == twenty["deal_hash"]
    assert one["schedule_hash"] == twenty["schedule_hash"]
    assert all(p["operations"] <= 6 for p in one["outcomes"].values())
    assert any(p["operations"] > 6 for p in twenty["outcomes"].values())
    assert native_game((43, 0), ticks=6, max_ops_per_turn=1) == one
