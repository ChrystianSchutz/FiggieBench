from itertools import product

import pytest
from scripts.challenger_report import BOTS, FIELDS, summarize

from figgiebench.runner.rotation import rotate


def test_primary_uses_matched_fields_and_requires_complete_rotations():
    tables = {"direct": BOTS}
    tables.update({f"{f}-{b}": (b, *others) for f, others in FIELDS.items() for b in BOTS})
    games = []
    for name, seed, r in product(tables, (10, 11), range(4)):
        players = rotate(tables[name], r)
        rows = []
        for seat, p in enumerate(players):
            profit = seat + seed
            if p == "counterparty":
                profit += 100 if name == "direct" else (4 if name.startswith("retail-") else 2)
            rows.append({"player_id": p, "seat": seat, "net_profit": profit})
        games.append(
            {
                "population": name,
                "seed": seed,
                "deal": {"hands": [seed]},
                "rotation": r,
                "status": "complete",
                "outcomes": rows,
            }
        )
    report, _ = summarize(reversed(games), [10, 11])
    assert report["counterparty"]["delta"] == 3
    assert report["counterparty"]["interval"] == [3, 3]
    assert report["counterparty"]["direct"] == 112
    with pytest.raises(ValueError, match="Missing"):
        summarize(games[:-1], [10, 11])
    with pytest.raises(ValueError, match="duplicate"):
        summarize([*games, games[0]], [10, 11])
    games[-1]["status"] = "void"
    with pytest.raises(ValueError, match="incomplete"):
        summarize(games, [10, 11])
