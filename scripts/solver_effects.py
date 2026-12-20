"""Export paired deal-level estimates and independently analyze their sensitivity to field mix."""

import argparse
import csv
import hashlib
import json
import math
import shutil
import uuid
import zipfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import mean, median
from typing import Any

import numpy as np

LABELS = {
    "confirm": "Original fields",
    "hybrid_confirm": "Hybrid holdout",
    "shark-holdout": "Native holdout",
}
DISPLAY = {
    "taker": "Inventory taker",
    "reference": "Reference",
    "no_flow": "Adaptive maker",
    "online_static_prices": "Hybrid maker",
    "protected_maker": "Protected maker",
    "shark": "Shark",
    "sharklive": "SharkLive",
}
CSV_COLUMNS = (
    "study",
    "field",
    "seed",
    "policy",
    "comparator",
    "policy_profit",
    "comparator_profit",
    "difference",
)
KIT_FILES = (
    "README.md",
    "field-seed-means.csv",
    "effect-estimates.json",
    "solver_effects.py",
    "held-out-effects.pdf",
    "held-out-effects.png",
)

# The portable reanalysis targets the six released contrasts and their frozen deal grids.
# Encode the design independently of the input so a missing field or seed is detectable.
DESIGNS = {
    "confirm": (
        range(871000, 871064),
        ("informed", "liquidity", "momentum", "retail"),
        (("taker", "reference"), ("no_flow", "reference")),
    ),
    "hybrid_confirm": (
        range(1391000, 1391048),
        ("informed", "retail", "shark", "sharklive"),
        (("online_static_prices", "taker"), ("online_static_prices", "no_flow")),
    ),
    "shark-holdout": (
        range(1791000, 1791032),
        ("counter", "crowded"),
        (("protected_maker", "shark"), ("protected_maker", "sharklive")),
    ),
}


def collect(root: Path) -> list[dict[str, Any]]:
    from scripts.shark_search import focal_seed_means, selected_dev  # noqa: PLC0415
    from scripts.solver_study import read_rows  # noqa: PLC0415

    records: list[dict[str, Any]] = []

    def append(
        study: str, field: str, seed: int, policy: str, baseline: str, *, a: float, b: float
    ) -> None:
        records.append(
            dict(zip(CSV_COLUMNS, (study, field, seed, policy, baseline, a, b, a - b), strict=True))
        )

    for study in ("confirm", "hybrid_confirm"):
        data: defaultdict[tuple[str, int, str], dict[int, float]] = defaultdict(dict)
        for r in read_rows(root / study):
            if r["population"] != "direct":
                field, name = r["population"].split("__")
                rotations = data[field, r["seed"], name]
                if r["rotation"] in rotations:
                    raise ValueError(f"Duplicate rotation in {r['game']}")
                rotations[r["rotation"]] = r["outcomes"][name]["profit"]
        comparisons = DESIGNS[study][2]
        for field, seed in sorted({(f, s) for f, s, _ in data}):
            for policy, baseline in comparisons:
                a, b = data[field, seed, policy], data[field, seed, baseline]
                if a.keys() != {0, 1, 2, 3} or a.keys() != b.keys():
                    raise ValueError(f"Incomplete rotations: {study}/{field}/{seed}")
                append(study, field, seed, policy, baseline, a=mean(a.values()), b=mean(b.values()))

    winner, _ = selected_dev(root)
    cfg = json.loads((root / "shark-holdout" / "manifest.json").read_bytes())["config"]
    native = focal_seed_means(read_rows(root / "shark-holdout"), "holdout", winner)
    for f in ("crowded", "counter"):
        for baseline in ("shark", "sharklive"):
            for i, (a, b) in enumerate(zip(native[f, winner], native[f, baseline], strict=True)):
                append("shark-holdout", f, cfg["seed_start"] + i, winner, baseline, a=a, b=b)
    return records


def estimate(rows: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    """Use one observation per independent deal, with equal weighting of fixed fields."""
    grid = {(int(r["seed"]), r["field"]): float(r["difference"]) for r in rows}
    seeds, fields, _ = DESIGNS[rows[0]["study"]]
    if len(grid) != len(rows) or grid.keys() != {(s, f) for s in seeds for f in fields}:
        raise ValueError("Incomplete or duplicated seed-by-field grid")
    a = np.array([[grid[s, f] for f in fields] for s in seeds])
    d = a.mean(axis=1)
    rng = np.random.default_rng(7253 if rows[0]["study"] == "shark-holdout" else 74429)
    draws = rng.integers(0, len(d), size=(10000, len(d)))
    low, high = np.percentile(d[draws].mean(axis=1), [1.25, 98.75])
    leave_seed = (d.sum() - d) / (len(d) - 1)
    omitted = {f: float(np.delete(a, i, axis=1).mean()) for i, f in enumerate(fields)}
    return {
        "deals": len(seeds),
        "fields": len(fields),
        "mean": float(d.mean()),
        "ci_97_5": [float(low), float(high)],
        "median": median(d.tolist()),
        "positive_deals": int((d > 0).sum()),
        "zero_deals": int((d == 0).sum()),
        "leave_one_deal_range": [float(leave_seed.min()), float(leave_seed.max())],
        "leave_one_field_out": omitted,
    }


def analyze(csv_path: Path) -> list[dict[str, Any]]:
    grouped: defaultdict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    observations: dict[tuple[str, str, int, str], float] = {}
    with csv_path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != CSV_COLUMNS:
            raise ValueError("Unexpected CSV columns")
        for row in reader:
            a, b, diff = (
                float(row[k]) for k in ("policy_profit", "comparator_profit", "difference")
            )
            if not all(map(math.isfinite, (a, b, diff))) or abs(a - b - diff) > 1e-9:
                raise ValueError("Paired difference does not match component profits")
            for name, value in ((row["policy"], a), (row["comparator"], b)):
                key = row["study"], row["field"], int(row["seed"]), name
                if observations.setdefault(key, value) != value:
                    raise ValueError(f"Contradictory profit for a shared observation: {key}")
            grouped[row["study"], row["policy"], row["comparator"]].append(row)
    contrasts = [(s, p, c) for s, (_, _, pairs) in DESIGNS.items() for p, c in pairs]
    if set(grouped) != set(contrasts):
        raise ValueError("Missing or unexpected primary contrast")
    return [
        {"study": s, "policy": p, "comparator": c, **estimate(grouped[s, p, c])}
        for s, p, c in contrasts
    ]


def plot(effects: Sequence[Mapping[str, Any]], directory: Path) -> None:
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    paper = plt.figure(figsize=(11.8, 6.4), layout="constrained")
    ax, omitted = paper.subplots(1, 2, width_ratios=(1.6, 1), sharey=True)
    labels = []
    colors = {"confirm": "#276477", "hybrid_confirm": "#a65119", "shark-holdout": "#615087"}
    for i, v in enumerate(effects):
        label = (
            f"{LABELS[v['study']]} ({v['deals']} deals)\n"
            f"{DISPLAY[v['policy']]} vs {DISPLAY[v['comparator']]}"
        )
        labels.append(label)
        color = colors[v["study"]]
        low, high = v["ci_97_5"]
        ax.plot([low, high], [i, i], color=color, linewidth=2)
        ax.scatter(v["mean"], i, color=color, zorder=3)
        ax.annotate(
            f"{v['mean']:+.2f}",
            (v["mean"], i),
            xytext=(1, 9),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
        values = list(v["leave_one_field_out"].values())
        omitted.plot([min(values), max(values)], [i, i], color=color, linewidth=1)
        omitted.scatter(values, [i] * len(values), marker="|", s=140, color=color)
    for panel in (ax, omitted):
        panel.axvline(0, color="#525252", linewidth=0.9, linestyle="--")
        panel.grid(axis="x", color="#dadada", linewidth=0.5)
        panel.spines[["top", "right", "left"]].set_visible(False)
        panel.tick_params(axis="y", length=0)
        panel.set_xlabel("Difference in net chips per game")
    ax.set_yticks(range(len(labels)), labels, fontsize=9)
    ax.set_ylim(len(labels) - 0.4, -0.65)
    ax.set_title("Paired mean and 97.5% interval", loc="left", fontsize=12)
    omitted.set_title("Omit one opponent field at a time", loc="left", fontsize=12)
    paper.suptitle("Figgie policy comparisons on held-out deals", fontsize=16, fontweight="bold")
    paper.savefig(directory / "held-out-effects.pdf", metadata={"CreationDate": None})
    paper.savefig(directory / "held-out-effects.png", dpi=190)
    plt.close(paper)


def write_analysis(csv_path: Path, directory: Path) -> list[dict[str, Any]]:
    effects = analyze(csv_path)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "effect-estimates.json").write_text(
        json.dumps(effects, indent=2) + "\n", encoding="utf-8"
    )
    plot(effects, directory)
    return effects


def export(root: Path) -> None:
    output = root / "research"
    output.mkdir(exist_ok=True)
    # Published files should inherit the destination ACL, including on Windows.
    stage = output / f".build-{uuid.uuid4().hex}"
    stage.mkdir()
    try:
        build_kit(root, stage)
        for path in sorted(stage.iterdir(), key=lambda p: p.suffix == ".zip"):
            path.replace(output / path.name)
    finally:
        shutil.rmtree(stage)


def verified_figure(directory: Path) -> bytes:
    """Read the plotted PNG only if every local companion matches the same release ZIP."""
    with zipfile.ZipFile(directory / "replication-kit.zip") as bundle:
        expected = {*KIT_FILES, "manifest.json"}
        if sorted(bundle.namelist()) != sorted(expected):
            raise ValueError("Unexpected replication kit members")
        manifest = bundle.read("manifest.json")
        digests = json.loads(manifest)["sha256"]
        if (directory / "manifest.json").read_bytes() != manifest or set(digests) != set(KIT_FILES):
            raise ValueError("Replication manifest mismatch")
        for name in KIT_FILES:
            raw = bundle.read(name)
            if (
                hashlib.sha256(raw).hexdigest() != digests[name]
                or (directory / name).read_bytes() != raw
            ):
                raise ValueError(f"Mismatched replication artifact: {name}")
        return bundle.read("held-out-effects.png")


def build_kit(root: Path, dest: Path) -> None:
    csv_path = dest / "field-seed-means.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(collect(root))
    stats = write_analysis(csv_path, dest)
    standard = json.loads((root / "summary.json").read_bytes())
    search = json.loads((root / "shark-holdout" / "summary.json").read_bytes())
    for row in stats:
        key, policy, comparator = row["study"], row["policy"], row["comparator"]
        if key == "shark-holdout":
            original = search["primary_contrasts"][comparator]
            target = [original["mean"], original["low"], original["high"]]
        else:
            label = f"{policy} vs {comparator}" if comparator == "no_flow" else policy
            original = standard[key]["panels"]["pooled"][label]
            target = [original["delta"], *original["interval"]]
        if not np.allclose([row["mean"], *row["ci_97_5"]], target, atol=1e-10, rtol=0):
            raise ValueError(
                f"Independent CSV reconstruction disagrees with primary {key}/{policy}"
            )
    readme = """# Figgie paired-effect replication kit

Each CSV row is the average of four cyclic rotations for a policy and its
comparator in one fixed opponent field on one deal. Seed labels are identifiers.
No raw game transcripts, model requests or credentials are included.

The three studies have disjoint deals. The six contrasts form three families
of two, each with nominal family coverage of 95%. Within a family the same
deals underlie both contrasts. The point estimator averages fields within deal,
then averages deals. Percentile intervals use 10,000 paired bootstrap samples.
The right-hand plot gives descriptive estimates for alternative field mixtures.
Those ticks are not confidence bounds or additional experiments. The JSON also
reports median paired gain, positive deals and leave-one-deal-out ranges.
With just two native fields, each omission leaves a single field.

From this extracted directory, install NumPy and Matplotlib, then run:

    python solver_effects.py --csv field-seed-means.csv --output reproduced

This reproduces the numerical table and figures without FiggieBench, its
engine, or the original private run files. The experiment commit, table hashes
and analysis dependencies are recorded in manifest.json.
"""
    (dest / "README.md").write_text(readme, encoding="utf-8")
    (dest / "solver_effects.py").write_bytes(Path(__file__).read_bytes())
    from importlib.metadata import version  # noqa: PLC0415
    from platform import python_version  # noqa: PLC0415

    sources = {}
    for phase in ("confirm", "hybrid_confirm", "shark-holdout"):
        manifest = json.loads((root / phase / "manifest.json").read_bytes())
        sources[phase] = {key: manifest[key] for key in ("git_sha", "table_sha256", "config_hash")}
    manifest = {
        "sources": sources,
        "python": python_version(),
        "numpy": np.__version__,
        "matplotlib": version("matplotlib"),
        "sha256": {
            name: hashlib.sha256((dest / name).read_bytes()).hexdigest() for name in KIT_FILES
        },
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    with zipfile.ZipFile(dest / "replication-kit.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name in (*KIT_FILES, "manifest.json"):
            archive.write(dest / name, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--root", type=Path, help="Export the kit from completed FiggieBench runs.")
    source.add_argument("--csv", type=Path, help="Independently analyze an exported CSV.")
    parser.add_argument("--output", type=Path, default=Path("reproduced"))
    args = parser.parse_args()
    if args.csv:
        write_analysis(args.csv, args.output)
    else:
        export(args.root)
