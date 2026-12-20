import csv
import hashlib
import json
import zipfile

import pytest
from scripts import solver_effects
from scripts.solver_effects import CSV_COLUMNS, DESIGNS, KIT_FILES, analyze, verified_figure


@pytest.mark.parametrize(
    "defect", ["field", "deal", "contrast", "duplicate", "shared", "nan", "inf"]
)
def test_primary_estimates_reject_corrupted_replication_grid(tmp_path, defect):
    records = [
        (study, field, seed, policy, comparator, 3.0, 2.0, 1.0)
        for study, (seeds, fields, pairs) in DESIGNS.items()
        for policy, comparator in pairs
        for field in fields
        for seed in seeds
    ]
    if defect == "field":
        records = [r for r in records if not (r[0] == "confirm" and r[1] == "informed")]
    elif defect == "deal":
        records = [r for r in records if r[2] != 871000]
    elif defect == "contrast":
        records = [r for r in records if r[3:5] != ("taker", "reference")]
    elif defect == "duplicate":
        records[1] = records[0]
    elif defect == "shared":
        # The reference also appears in a second contrast. This row's difference is consistent.
        records[0] = (*records[0][:5], 3.0, 1.0, 2.0)
    else:
        records[0] = (*records[0][:-1], float(defect))
    path = tmp_path / "field-seed-means.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(CSV_COLUMNS)
        writer.writerows(records)
    with pytest.raises(ValueError):
        analyze(path)


def test_report_rejects_a_plot_from_another_export(tmp_path):
    hashes = {}
    for name in KIT_FILES:
        data = name.encode()
        hashes[name] = hashlib.sha256(data).hexdigest()
        (tmp_path / name).write_bytes(data)
    (tmp_path / "manifest.json").write_text(json.dumps({"sha256": hashes}), encoding="utf-8")
    with zipfile.ZipFile(tmp_path / "replication-kit.zip", "w") as archive:
        for name in (*KIT_FILES, "manifest.json"):
            archive.write(tmp_path / name, name)
    assert verified_figure(tmp_path) == b"held-out-effects.png"
    (tmp_path / "held-out-effects.png").write_bytes(b"replacement plot")
    with pytest.raises(ValueError, match=r"held-out-effects\.png"):
        verified_figure(tmp_path)


def test_failed_reanalysis_preserves_previous_release(tmp_path, monkeypatch):
    output = tmp_path / "research"
    output.mkdir()
    old_plot = output / "held-out-effects.png"
    old_plot.write_bytes(b"first release")

    def inconsistent_analysis(root, stage):
        (stage / old_plot.name).write_bytes(b"invalid replacement")
        raise ValueError("Independent reconstruction disagrees")

    monkeypatch.setattr(solver_effects, "build_kit", inconsistent_analysis)
    with pytest.raises(ValueError, match="reconstruction disagrees"):
        solver_effects.export(tmp_path)
    assert old_plot.read_bytes() == b"first release"
