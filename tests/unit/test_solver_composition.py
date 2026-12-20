import csv
import hashlib
import json

import numpy as np
import pytest
import yaml
from scripts.solver_composition import (
    FIELDS,
    POLICIES,
    SEEDS,
    analyze,
    crossover,
    read_means,
    read_tables,
    report,
)
from scripts.solver_study import study_config


def test_mixture_band_and_five_chip_equivalence_boundary():
    profits = np.zeros((64, 4, 3))
    # Perfectly paired common shocks must cancel before estimating uncertainty.
    profits += np.arange(64)[:, None, None]
    profits[:, :3, 0] += 2
    profits[:, 3, 0] -= 18
    profits[:, :, 1] += 5
    results = analyze(profits)
    curve = results["mixture"]
    assert curve["endpoints"] == [-2, 18]
    assert curve["bounds"] == [[-2, 18], [-2, 18]]
    assert curve["crossing"] == curve["lower_crossing"] == curve["upper_crossing"] == 0.1
    assert results["taker"]["mean"] == 3
    assert results["taker"]["passes"]
    assert not results["no_flow"]["passes"]
    assert crossover(0, 2) is None
    assert crossover(-1, -2) is None


@pytest.mark.parametrize("error", ["missing", "duplicate", "nonfinite", "foreign_seed", "extra"])
def test_corrupted_field_grid_fails_closed(tmp_path, error):
    path = tmp_path / "means.csv"
    rows = [[s, f, 1, 2, 3] for s in SEEDS for f in FIELDS]
    if error == "missing":
        rows.pop()
    elif error == "duplicate":
        rows[-1] = rows[0]
    elif error == "nonfinite":
        rows[0][-1] = "nan"
    elif error == "foreign_seed":
        rows[0][0] = -1
    else:
        rows[0].append(77)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("seed", "field", *POLICIES))
        writer.writerows(rows)
    with pytest.raises(ValueError):
        read_means(path)


def test_unrecognized_finite_profits_cannot_replace_archival_report(tmp_path):
    prior = tmp_path / "index.html"
    prior.write_bytes(b"prior release")
    with pytest.raises(ValueError, match="published"):
        report(np.zeros((64, 4, 3)), tmp_path)
    assert prior.read_bytes() == b"prior release"


def test_journal_and_matching_modified_manifest_cannot_impersonate_archived_run(tmp_path):
    config = study_config("composition", tmp_path)
    frozen = config.model_dump(mode="json")
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(frozen), encoding="utf-8")
    journal = b'{"profit":-16}\n'
    (tmp_path / "tables.jsonl").write_bytes(journal)
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "config": frozen,
                "config_hash": config.config_hash(),
                "table_sha256": hashlib.sha256(journal).hexdigest(),
                "git_dirty": False,
                "planned_games": 3072,
                "completed_games": 3072,
                "scorable_games": 3072,
                "void_games": 0,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unexpected replication"):
        read_tables(tmp_path)
