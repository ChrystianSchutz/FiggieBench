import json
from collections.abc import Iterable
from itertools import product
from pathlib import Path
from typing import Any

import pytest
from scripts.reservation_report import TABLES, report

from figgiebench.runner.rotation import rotate


@pytest.fixture
def grid(tmp_path):
    manifest = {
        "status": "completed",
        "scorable_games": 48,
        "void_games": 0,
        "config": {"seed_start": 10, "deals": 2},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    games = []
    for pop, seed, rotation in product(TABLES, (10, 11), range(4)):
        rows = []
        for seat, player in enumerate(rotate(TABLES[pop], rotation)):
            profit = seat + seed
            if player == "reservation":
                profit += {"direct": -9, "retail": 4, "informed": 2}[pop.split("-")[0]]
            rows.append({"seat": seat, "player_id": player, "net_profit": profit})
        games.append(
            {
                "game_id": f"{pop}-{seed}-{rotation}",
                "population": pop,
                "seed": seed,
                "deal": {"hands": [seed]},
                "rotation": rotation,
                "status": "complete",
                "outcomes": rows,
            }
        )
    return games


def write_games(path: Path, games: Iterable[dict[str, Any]]) -> None:
    (path / "games.jsonl").write_text("".join(json.dumps(g) + "\n" for g in games))


def test_field_mean_pairs_deals_and_excludes_direct(tmp_path, grid):
    write_games(tmp_path, reversed(grid))
    results = report(tmp_path)
    assert results["direct"]["delta"] == -9
    assert results["field mean"] == {
        "deals": 2,
        "reservation": 15,
        "hybrid": 12,
        "delta": 3,
        "low": 3,
        "high": 3,
        "wins": 2,
        "losses": 0,
    }


@pytest.mark.parametrize("damage", ["shift", "duplicate", "opponent", "missing", "void", "cards"])
def test_rejects_broken_pairs(tmp_path, grid, damage):
    if damage == "shift":
        for game in grid:
            if game["population"].startswith("informed"):
                game["seed"] += 50
    elif damage == "duplicate":
        grid[0]["rotation"] = grid[1]["rotation"]
        grid[0]["outcomes"] = grid[1]["outcomes"]
    elif damage == "opponent":
        grid[0]["outcomes"][1]["player_id"] = "stranger"
    elif damage == "missing":
        grid = [g for g in grid if g["seed"] == 10]
    elif damage == "cards":
        grid[0]["deal"]["hands"] = [42]
    else:
        grid[0]["status"] = "void"
    write_games(tmp_path, grid)
    with pytest.raises(ValueError, match=r"Unexpected|Seat mismatch|Missing|Different cards"):
        report(tmp_path)
