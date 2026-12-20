"""Audit fresh paired games and estimate the effect of counterparty frequencies."""

import argparse
import csv
import hashlib
import json
import shutil
import uuid
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

FIELDS = ("retail", "informed", "shark", "sharklive")
POLICIES = ("taker", "no_flow", "online_static_prices")
LABELS = ("Inventory taker", "Adaptive maker", "Hybrid")
SEEDS = range(2301000, 2301064)
CONFIG_HASH = "ccebe374772ec0c72c6a6267fa31c1adbb91b21a74d138f314232b225d78c629"
# Recorded after RUN_0067. These authenticate the published evidence independently
# of mutable local manifests; they are not part of the preregistered analysis.
JOURNAL_HASH = "fbc5a138d3ed6bbf1db1ace4ecd5503cc900cee414d66d6915cd6ff83e23ec42"
FIELD_MEANS_HASH = "20c03c7dfddc14967b6a02275e810dd2532002ecff63df0548d0d378dfd85c37"
type Array = NDArray[np.float64]


def read_tables(directory: Path) -> Array:
    from scripts.solver_study import read_rows  # noqa: PLC0415
    from scripts.verify_solver_study import verify_source  # noqa: PLC0415

    from figgiebench.runner.config import load_config  # noqa: PLC0415
    from figgiebench.runner.rotation import build_plan  # noqa: PLC0415

    cfg = load_config(directory / "config.yaml")
    manifest = json.loads((directory / "manifest.json").read_bytes())
    if (
        cfg.config_hash() != CONFIG_HASH
        or manifest["config_hash"] != CONFIG_HASH
        or manifest["table_sha256"] != JOURNAL_HASH
        or manifest["config"] != cfg.model_dump(mode="json")
        or manifest["git_dirty"]
        or any(manifest[k] != 3072 for k in ("planned_games", "completed_games", "scorable_games"))
        or manifest["void_games"]
    ):
        raise ValueError("Unexpected replication configuration or incomplete run")
    verify_source(manifest, "solver_study.py")
    verify_source(
        {**manifest, "git_sha": "cb8ca6eece9554030fee0b41eb328bede55cebc3"}, "solver_study.py"
    )
    plans = build_plan(
        populations=[(p.name, p.agents) for p in cfg.populations],
        deals=cfg.deals,
        seed_start=cfg.seed_start,
        rules=cfg.rules.to_engine(),
    )
    profits = np.empty((len(SEEDS), len(FIELDS), len(POLICIES), 4))
    for plan, row in zip(plans, read_rows(directory), strict=True):
        outcomes = row["outcomes"]
        if (
            (row["game"], row["population"], row["seed"], row["rotation"], row["goal"])
            != (
                plan.game_id,
                plan.population,
                plan.deal_seed,
                plan.rotation,
                plan.deal.goal_suit.value,
            )
            or set(outcomes) != set(plan.seating)
            or sum(p["profit"] for p in outcomes.values()) != 0
        ):
            raise ValueError(f"Unexpected table or settlement at {plan.game_id}")
        for seat, name in enumerate(plan.seating):
            p = outcomes[name]
            if (
                p["seat"] != seat
                or p["actions"] != 24
                or p["profit"] != p["cash_flow"] + p["cards"] + p["majority"] - cfg.rules.ante
            ):
                raise ValueError(
                    f"Seat, action count or cash accounting mismatch at {plan.game_id}"
                )
        field, policy = plan.population.split("__")
        profits[plan.deal_index, FIELDS.index(field), POLICIES.index(policy), plan.rotation] = (
            outcomes[policy]["profit"]
        )
    return profits.mean(axis=3)


def crossover(left: float, right: float) -> float | None:
    """Return an interior zero only when the endpoint effects have opposite signs."""
    return -left / (right - left) if left * right < 0 else None


def analyze(profits: Array) -> dict[str, Any]:
    if profits.shape != (len(SEEDS), len(FIELDS), len(POLICIES)) or not np.isfinite(profits).all():
        raise ValueError("Expected all 64 deals, four fields, and three finite policy means")
    draws = np.random.default_rng(623711).integers(0, len(SEEDS), (10000, len(SEEDS)))
    result: dict[str, Any] = {"policy_field_means": profits.mean(axis=0).T.tolist()}
    for baseline in (0, 1):
        delta = profits[:, :, 2] - profits[:, :, baseline]
        paired = delta.mean(axis=1)
        ci = np.percentile(paired[draws].mean(axis=1), [1.25, 98.75])
        result[POLICIES[baseline]] = {
            "mean": float(paired.mean()),
            "ci": ci.tolist(),
            "positive_deals": int((paired > 0).sum()),
            "field_means": delta.mean(axis=0).tolist(),
            "passes": bool(ci[0] > 0 if baseline == 0 else ci[0] > -5 and ci[1] < 5),
        }
    taker_gap = profits[:, :, 2] - profits[:, :, 0]
    endpoints = np.column_stack((taker_gap[:, :3].mean(axis=1), taker_gap[:, 3]))
    left, right = endpoints.mean(axis=0).tolist()
    bounds = np.percentile(endpoints[draws].mean(axis=1), [1.25, 98.75], axis=0)
    result["mixture"] = {
        "endpoints": [left, right],
        "bounds": bounds.tolist(),
        "crossing": crossover(left, right),
        "lower_crossing": crossover(*bounds[0]),
        "upper_crossing": crossover(*bounds[1]),
        "scenarios": {str(q): (1 - q) * left + q * right for q in (0.1, 0.25, 0.5)},
    }
    return result


def read_means(path: Path) -> Array:
    profits = np.full((len(SEEDS), len(FIELDS), len(POLICIES)), np.nan)
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["seed", "field", *POLICIES]:
            raise ValueError("Unexpected field-profit CSV header")
        for row in reader:
            i, j = SEEDS.index(int(row["seed"])), FIELDS.index(row["field"])
            values = [float(row[p]) for p in POLICIES]
            if None in row or np.isfinite(profits[i, j]).any() or not np.isfinite(values).all():
                raise ValueError("Unexpected or duplicate field-profit observation")
            profits[i, j] = values
    if not np.isfinite(profits).all():
        raise ValueError("Incomplete field-profit grid")
    return profits


def report(profits: Array, dest: Path) -> None:
    if hashlib.sha256(profits.astype("<f8").tobytes()).hexdigest() != FIELD_MEANS_HASH:
        raise ValueError("Input differs from the published RUN_0067 field means")
    dest.mkdir(exist_ok=True, parents=True)
    stage = dest / f".build-{uuid.uuid4().hex}"
    stage.mkdir()
    try:
        write_report(profits, stage)
        with zipfile.ZipFile(stage / "replication.zip", "w", zipfile.ZIP_DEFLATED) as kit:
            kit.write(Path(__file__), "solver_composition.py")
            for name in (
                "field-profits.csv",
                "composition.json",
                "composition.pdf",
                "composition.png",
            ):
                kit.write(stage / name, name)
            kit.writestr(
                "README.md",
                "# Fresh field-composition replication\n\n"
                "From this directory run `python solver_composition.py --csv "
                "field-profits.csv --output rebuilt` with Python 3.12+, NumPy and Matplotlib. "
                "The script checks the published field means before writing a report.\n",
            )
        for path in sorted(stage.iterdir(), key=lambda p: p.name == "index.html"):
            path.replace(dest / path.name)
    finally:
        shutil.rmtree(stage)


def write_report(profits: Array, dest: Path) -> None:
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    result = analyze(profits)
    with (dest / "field-profits.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("seed", "field", *POLICIES))
        for i, seed in enumerate(SEEDS):
            for j, field in enumerate(FIELDS):
                writer.writerow((seed, field, *profits[i, j]))
    (dest / "composition.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    curve = result["mixture"]
    fig, ax = plt.subplots(figsize=(7.5, 3.7), layout="constrained")
    ax.axhline(0, color="#454545", lw=1)
    ax.fill_between([0, 100], *curve["bounds"], color="#badbd9", label="Simultaneous 95% envelope")
    ax.plot([0, 100], curve["endpoints"], color="#006b68", label="Paired mean")
    ax.axvline(25, color="#777777", ls=":", label="Equal field weights")
    ax.set(
        xlabel="Games against the SharkLive / pickoff / seller lineup (%)",
        ylabel="Hybrid minus inventory taker (chips)",
        xlim=(0, 100),
    )
    ax.legend(frameon=False)
    fig.savefig(dest / "composition.pdf", metadata={"CreationDate": None})
    fig.savefig(dest / "composition.png", dpi=150)
    plt.close(fig)
    rows = []
    for i, label in enumerate(LABELS):
        cells = ""
        for value in result["policy_field_means"][i]:
            color = "#11645b" if value >= 0 else "#96391b"
            mix = min(48, 8 + abs(value) / 2)
            cells += (
                f'<td style="background:color-mix(in srgb,{color} {mix:.0f}%,transparent)">'
                f"{value:+.2f}</td>"
            )
        rows.append(f"<tr><th>{label}</th>{cells}</tr>")
    header = "".join(f"<th>{f.title()}</th>" for f in FIELDS)
    summary = "".join(
        f"<p>Hybrid versus {LABELS[i].lower()}: {r['mean']:+.2f} chips, "
        f"97.5% interval [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]. "
        f"{r['positive_deals']}/64 positive deal means.</p>"
        for i, key in enumerate(POLICIES[:2])
        if (r := result[key])
    )
    (dest / "index.html").write_text(
        "<!doctype html><html lang=en><meta charset=utf-8><title>Figgie field composition</title>"
        "<style>:root{color-scheme:light dark;font:16px system-ui}"
        "main{max-width:900px;margin:4rem auto}td,th{padding:.65rem;text-align:right}"
        "th:first-child{text-align:left}table{border-collapse:collapse}</style>"
        "<main><h1>How the opponent mix changes the winner</h1>"
        "<p>3,072 new games on 64 independent deals. "
        "Cells show mean net chips per game. Each field contains three fixed opponents.</p>"
        f"<table><tr><th>Policy</th>{header}</tr>{''.join(rows)}</table>{summary}"
        '<img src="composition.png" style="width:100%;max-width:750px" '
        'alt="Hybrid profit advantage over the inventory taker across opponent frequencies">'
        '<p><a href="composition.pdf">Mixture curve and simultaneous envelope</a> · '
        '<a href="field-profits.csv">Paired data</a> · '
        '<a href="composition.json">Estimates</a> · '
        '<a href="replication.zip">Standalone replication kit</a></p></main></html>',
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--tables", type=Path)
    inputs.add_argument("--csv", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report(read_means(args.csv) if args.csv else read_tables(args.tables), args.output)
