from __future__ import annotations

from copy import deepcopy

import pytest
from scripts.shark_search import (
    ROLES,
    SEEDS,
    choose,
    focal_seed_means,
    play,
    report,
    spec_grid,
)
from scripts.solver_native_challenge import JsonRecord

from figgiebench.agents.algorithmic.external_shark import (
    BLOBS,
    SOURCE_DIR,
    ExternalShark,
    load_upstream,
)
from figgiebench.agents.algorithmic.shark_presets import OVERRIDES, shark_parameters


def fake_grid(phase: str, winner: str | None = None) -> list[JsonRecord]:
    first, count = SEEDS[phase]
    rows: list[JsonRecord] = []
    for seed in range(first, first + count):
        for field, candidate, lineup in spec_grid(phase, winner):
            for rotation in range(4):
                names = ROLES[rotation:] + ROLES[:rotation]
                outcomes = {name: {"seat": i, "profit": 0} for i, name in enumerate(names)}
                # Stocks win the screen; all challengers tie. The protocol still
                # selects one challenger and reports its held-out loss.
                outcomes["focal"]["profit"] = 12 if candidate in {"shark", "sharklive"} else 5
                outcomes["opponent_1"]["profit"] = 2
                rows.append(
                    {
                        "seed": seed,
                        "rotation": rotation,
                        "lineup": lineup,
                        "field": field,
                        "candidate": candidate,
                        "deal_hash": str(seed),
                        "schedule_hash": str(seed),
                        "outcomes": outcomes,
                    }
                )
    return rows


def test_frozen_selection_heldout_contrasts_and_pairing():
    rows = fake_grid("dev")
    assert len(rows) == 640
    choice = choose(focal_seed_means(rows, "dev"))
    assert choice["winner"] == min(OVERRIDES)
    holdout = fake_grid("holdout", choice["winner"])
    assert len(holdout) == 896
    summary = report(holdout, choice["winner"])
    assert summary["primary_contrasts"]["shark"]["low"] == -7
    assert summary["direct_gap_to_sharklive"]["low"] == 3
    assert not summary["beats_both_on_substitution"]
    with pytest.raises(ValueError, match="Incomplete"):
        focal_seed_means(rows[:-1], "dev")
    tampered = deepcopy(rows)
    tampered[0]["schedule_hash"] = "changed"
    with pytest.raises(ValueError, match="schedule"):
        focal_seed_means(tampered, "dev")


@pytest.mark.skipif(
    not all((SOURCE_DIR / p).is_file() for p in BLOBS), reason="Optional Shark fixture"
)
def test_immutable_presets_and_native_field_composition():
    _, module = load_upstream()
    original = deepcopy(module.SHARK_LIVE)
    base = module.SharkBot(**original).params
    for name, changed in OVERRIDES.items():
        candidate = module.SharkBot(**shark_parameters(name, module.SHARK_LIVE)).params
        assert {
            k for k in vars(base) if getattr(candidate, k) != getattr(base, k)
        } == changed.keys()
        assert ExternalShark("test", preset=name).params()["preset"] == name
    assert original == module.SHARK_LIVE
    rows = [
        play((37, 0, field, "fast_quote", lineup), ticks=4)
        for field, name, lineup in spec_grid("dev", None)
        if name == "fast_quote"
    ]
    assert len(rows) == 2
    assert rows[0]["deal_hash"] == rows[1]["deal_hash"]
    assert rows[0]["schedule_hash"] == rows[1]["schedule_hash"]
