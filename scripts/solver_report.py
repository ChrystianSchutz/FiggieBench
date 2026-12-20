"""Build an offline HTML heatmap and machine-readable aggregate paired estimates."""

import argparse
import base64
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from html import escape
from pathlib import Path
from statistics import mean
from typing import Any, TypedDict

import numpy as np
from scripts.native_cap_control import render_cap_section
from scripts.shark_search import render_search_section
from scripts.solver_cli_report import render_cli_section
from scripts.solver_composition import read_tables as read_composition
from scripts.solver_composition import report as report_composition
from scripts.solver_effects import verified_figure
from scripts.solver_incidence import incidence
from scripts.solver_native_challenge import summarize as summarize_native
from scripts.solver_seating_sensitivity import render_seating_section, verified_summary
from scripts.solver_study import PHASES, read_rows, write_json

type Outcome = Mapping[str, Any]
type OutcomesBySeed = Mapping[int, Sequence[Outcome]]


class PolicySummary(TypedDict):
    games: int
    deals: int
    profit: float
    delta: float
    interval: list[float]
    confidence: float
    positive_seed_fraction: float
    profit_p10_table: float
    cash_flow: float
    cards: float
    majority: float
    maker_fills: float
    taker_fills: float
    rejections: int
    actions: int
    brier: float | None


class Effect(TypedDict):
    delta: float
    interval: list[float]


type Panel = dict[str, PolicySummary]


class PhaseSummary(TypedDict):
    tables: int
    actions: int
    config_hash: str
    source_sha256: str
    table_sha256: str
    panels: dict[str, Panel]
    factorial_effects: dict[str, Effect]


def interval(deltas: Sequence[float], confidence: float = 0.95) -> list[float]:
    values = np.asarray(deltas, dtype=float)
    rng = np.random.default_rng(74429)
    draws = rng.choice(values, size=(10000, len(values)), replace=True).mean(axis=1)
    tail = (1 - confidence) / 2
    return [float(v) for v in np.quantile(draws, [tail, 1 - tail])]


def seed_means(data: OutcomesBySeed) -> dict[int, float]:
    return {s: mean(row["profit"] for row in rows) for s, rows in data.items()}


def summarize(
    by_seed: OutcomesBySeed, control: Mapping[int, float], confidence: float
) -> PolicySummary:
    scores = seed_means(by_seed)
    if scores.keys() != control.keys():
        raise ValueError("Unpaired seed sets")
    deltas = [scores[s] - control[s] for s in sorted(scores)]
    rows = [r for block in by_seed.values() for r in block]
    beliefs = [row["brier"] for row in rows if row["brier"] is not None]
    return {
        "games": len(rows),
        "deals": len(scores),
        "profit": mean(scores.values()),
        "delta": mean(deltas),
        "interval": interval(deltas, confidence),
        "confidence": confidence,
        "positive_seed_fraction": mean(d > 0 for d in deltas),
        "profit_p10_table": float(np.percentile([row["profit"] for row in rows], 10)),
        "cash_flow": mean(row["cash_flow"] for row in rows),
        "cards": mean(row["cards"] for row in rows),
        "majority": mean(row["majority"] for row in rows),
        "maker_fills": mean(row["maker_fills"] for row in rows),
        "taker_fills": mean(row["taker_fills"] for row in rows),
        "rejections": sum(row["rejections"] for row in rows),
        "actions": sum(row["actions"] for row in rows),
        "brier": mean(beliefs) if beliefs else None,
    }


def analyze(root: Path, phase: str) -> PhaseSummary:
    directory = root / phase
    rows = read_rows(directory)
    manifest = json.loads((directory / "manifest.json").read_bytes())
    config = manifest["config"]
    expected = {p["name"]: p["agents"] for p in config["populations"]}
    checks = set()
    data: defaultdict[str, defaultdict[str, defaultdict[int, list[Outcome]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for row in rows:
        pop, seed, rotation = row["population"], row["seed"], row["rotation"]
        key = pop, seed, rotation
        if key in checks or set(row["outcomes"]) != set(expected[pop]):
            raise ValueError("Duplicate game or incorrect player set")
        checks.add(key)
        if pop == "direct":
            for policy, outcome in row["outcomes"].items():
                data[pop][policy][seed].append(outcome)
        else:
            field, policy = pop.split("__")
            focal = row["outcomes"][policy]
            data[field][policy][seed].append(focal)
            data["pooled"][policy][seed].append(focal)
    start = config["seed_start"]
    if checks != {
        (pop, s, r)
        for pop in expected
        for s in range(start, start + config["deals"])
        for r in range(4)
    }:
        raise ValueError("Incomplete seed or rotation grid")
    panels = {}
    for field, policies in data.items():
        comparator = {
            "mechanism": "private_card",
            "hybrid_confirm": "taker",
            "hybrid_screen": "taker",
        }.get(phase, "reference")
        control = seed_means(policies[comparator])
        confidence = 0.975 if phase in ("confirm", "hybrid_confirm") and field == "pooled" else 0.95
        panels[field] = {p: summarize(seeds, control, confidence) for p, seeds in policies.items()}
        if phase == "hybrid_confirm" and field == "pooled":
            champion = next(p for p in policies if p not in ("taker", "no_flow"))
            panels[field][f"{champion} vs no_flow"] = summarize(
                policies[champion], seed_means(policies["no_flow"]), confidence
            )
        if field == "direct":
            first, *others = expected["direct"]
            for second in others[:2] if phase == "external" else others[:1]:
                panels[field][f"{first} vs {second}"] = summarize(
                    policies[first], seed_means(policies[second]), 0.95
                )
    effects: dict[str, Effect] = {}
    if phase == "mechanism":
        scores = {name: seed_means(values) for name, values in data["pooled"].items()}
        weights = {
            "Public inventory and named counterparties": (0.5, -0.5, 0.5, -0.5),
            "Majority valuation": (0.5, 0.5, -0.5, -0.5),
            "Interaction": (1, -1, -1, 1),
        }
        arms = ("taker", "private_bonus", "public_card", "private_card")
        for name, coefs in weights.items():
            contrast = [
                sum(w * scores[a][s] for a, w in zip(arms, coefs, strict=True))
                for s in sorted(scores["taker"])
            ]
            effects[name] = {"delta": mean(contrast), "interval": interval(contrast)}
    return {
        "tables": len(rows),
        "actions": sum(o["actions"] for row in rows for o in row["outcomes"].values()),
        "config_hash": manifest["config_hash"],
        "source_sha256": manifest["provenance"]["source_sha256"],
        "table_sha256": manifest["table_sha256"],
        "panels": panels,
        "factorial_effects": effects,
    }


def cell(value: float | None, scale: float = 40, signed: bool = True) -> str:
    if value is None:
        return '<td class="missing">n/a</td>'
    if signed:
        hue = "74,175,140" if value >= 0 else "220,107,90"
        style = f' style="background:rgba({hue},{min(0.60, abs(value) / scale * 0.60):.2f})"'
    else:
        style = ""
    return f"<td{style}>{value:,.2f}</td>"


def table(panel: Panel) -> str:
    body = []
    for name, stats in sorted(panel.items(), key=lambda item: -item[1]["delta"]):
        lo, hi = stats["interval"]
        body.append(
            f"<tr><th>{escape(name)}</th><td>{stats['games']}</td>"
            + cell(stats["profit"])
            + cell(stats["delta"])
            + f"<td>[{lo:.2f}, {hi:.2f}]</td>"
            + cell(stats["profit_p10_table"])
            + cell(stats["cash_flow"])
            + "".join(
                cell(value, signed=False)
                for value in (
                    stats["cards"],
                    stats["majority"],
                    stats["maker_fills"],
                    stats["taker_fills"],
                    stats["brier"],
                )
            )
            + f"<td>{stats['rejections']}/{stats['actions']}</td></tr>"
        )
    headings = (
        "Policy",
        "Games",
        "Profit",
        "Paired Δ",
        "Δ interval",
        "10th pct. profit",
        "Cash flow",
        "Card payout",
        "Majority payout",
        "Maker fills",
        "Taker fills",
        "Final Brier ↓",
        "Rejects/actions",
    )
    return (
        '<div class="scroll"><table><thead><tr>'
        + "".join(f"<th>{h}</th>" for h in headings)
        + "</tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table></div>"
    )


def field_matrix(panels: Mapping[str, Panel]) -> str:
    fields = [k for k in panels if k not in ("pooled", "direct")]
    names = sorted(panels[fields[0]], key=lambda name: -panels["pooled"][name]["profit"])
    headings = "".join(f"<th>{escape(n.replace('_', ' ').title())}</th>" for n in fields)
    body = "".join(
        f"<tr><th>{escape(name)}</th>"
        + "".join(cell(panels[f][name]["profit"]) for f in fields)
        + "</tr>"
        for name in names
    )
    return (
        f'<div class="scroll"><table><thead><tr><th>Mean profit by field</th>{headings}'
        f"</tr></thead><tbody>{body}</tbody></table></div>"
    )


def native_section(directory: Path) -> str:
    stats = summarize_native(read_rows(directory))
    if stats != json.loads((directory / "summary.json").read_bytes()):
        raise ValueError("Native summary differs from the hashed table ledger")
    body = []
    for group in ("mean_profit", "paired_profit"):
        for label, v in stats[group].items():
            body.append(
                f"<tr><th>{escape(label.replace('_minus_', ' vs '))}</th>"
                + cell(v["mean"])
                + f"<td>[{v['low']:.2f}, {v['high']:.2f}]</td></tr>"
            )
    return (
        f"<h2>Native upstream engine</h2><p>{stats['games']} tables · {stats['deals']} deals · "
        "240 ticks · up to 20 operations per seat and tick. Intervals are pointwise 95% "
        "from whole, rotated deal clusters.</p><table><thead><tr><th>Policy or contrast</th>"
        "<th>Chips per game</th><th>Interval</th></tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table>"
    )


def render(
    report: Mapping[str, PhaseSummary],
    supplements: str = "",
    figure: str = "",
    other_games: int = 0,
) -> str:
    total = sum(p["tables"] for p in report.values())
    actions = sum(p["actions"] for p in report.values())
    page = [
        f"<h1>Figgie solver study</h1><p><strong>{total + other_games:,} completed games</strong>. "
        f"The core FiggieBench experiments cover {total:,} CPU games and {actions:,} decisions "
        "with four seat rotations per deal. Verification replays are excluded.</p>",
        "<p>Profit is measured in chips per game. Paired Δ compares the policy with "
        "the reference fundamentalist on the same deal. Direct tables also show a row "
        "for the two finalists' within-game contrast. Brier uses each player's last "
        "reported belief. Lower scores indicate better predictions.</p>",
    ]
    if figure:
        page.append(figure)
    for phase in (
        "confirm",
        "external",
        "stress",
        "hybrid_confirm",
        "mechanism",
        "screen",
        "hybrid_screen",
    ):
        if phase not in report:
            continue
        panels = report[phase]["panels"]
        page.append(
            f"<h2>{phase.replace('_', ' ').title()}</h2><p>{PHASES[phase][1]} independent "
            f"deal seeds · {report[phase]['tables']:,} games</p>"
        )
        page.append(
            "<p>Confirmation's pooled contrasts use 97.5% intervals for two "
            "primary comparisons. Other intervals are pointwise 95%. "
            "Bootstrap resampling keeps all rotations and fields of a seed together.</p>"
            if phase == "confirm"
            else ""
        )
        fields = [key for key in panels if key != "pooled"]
        if phase.startswith("hybrid_"):
            page.append(
                "<p>The comparator is the original inventory taker. A separately named "
                "row compares the selected hybrid with the no-flow market maker. "
                "The two hybrid confirmation contrasts use 97.5% intervals.</p>"
            )
        if phase == "mechanism":
            page.append(
                "<p>Matched taker policies. In this section the comparator uses only "
                "the private hand and per-card payout. Factorial effects average over "
                "both settings of the other factor.</p>"
            )
            for label, effect in report[phase]["factorial_effects"].items():
                lo, hi = effect["interval"]
                page.append(
                    f"<p>{escape(label)}: {effect['delta']:+.2f} chips [{lo:+.2f}, {hi:+.2f}]</p>"
                )
        page.append(field_matrix(panels))
        page.append("<h3>Pooled performance</h3>" + table(panels["pooled"]))
        for key in fields:
            page.append(
                f"<details><summary>{escape(key.replace('_', ' ').title())}</summary>"
                f"{table(panels[key])}</details>"
            )
    style = """
    :root {color-scheme:light dark;font-family:system-ui,sans-serif}
    body{max-width:1500px;margin:36px auto;padding:0 20px}p{max-width:90ch;line-height:1.5}
    table{border-collapse:collapse;font-size:.84rem;font-variant-numeric:tabular-nums;width:100%}
    th,td{padding:7px 9px;text-align:right;border-bottom:1px solid #8886;white-space:nowrap}
    th:first-child{text-align:left}.scroll{overflow:auto}h2{margin-top:40px}
    summary{padding:10px 0;cursor:pointer;font-weight:600}.missing{opacity:.6}
    """
    return (
        "<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport "
        "content='width=device-width, initial-scale=1'><title>Figgie solver study</title>"
        f"<style>{style}</style><main>{''.join(page)}{supplements}</main></html>"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--cli-root", type=Path, help="Add the subscription diagnostics.")
    parser.add_argument(
        "--composition-root", type=Path, help="Add the fresh opponent-mix replication."
    )
    args = parser.parse_args()
    report = {
        phase: analyze(args.root, phase)
        for phase in PHASES
        if phase in {"screen", "confirm", "stress"} or (args.root / phase).exists()
    }
    write_json(args.root / "summary.json", report)
    supplements = native_section(args.root / "native") if (args.root / "native").exists() else ""
    if (args.root / "shark-holdout").exists():
        supplements += render_search_section(args.root)
    if (args.root / "seating").exists():
        supplements += render_seating_section(verified_summary(args.root))
    if (args.root / "native-cap1").exists():
        supplements += render_cap_section(args.root)
    if args.cli_root:
        supplements += render_cli_section(args.cli_root)
    figure_file = args.root / "research" / "held-out-effects.png"
    figure = ""
    if figure_file.is_file() or (figure_file.parent / "replication-kit.zip").exists():
        encoded = base64.b64encode(verified_figure(figure_file.parent)).decode("ascii")
        figure = (
            '<figure style="margin:2rem 0"><img style="width:100%;max-width:1100px" '
            'alt="Held-out policy differences with paired bootstrap intervals and field-omission '
            f'estimates" src="data:image/png;base64,{encoded}"><figcaption>Primary contrasts '
            'and sensitivity to the opponent mix. <a href="research/held-out-effects.pdf">'
            'PDF figure</a> · <a href="research/replication-kit.zip">CSV and independent '
            "reanalysis code</a></figcaption></figure>"
        )
    if (args.root / "research" / "solver-paper.pdf").is_file():
        figure += '<p><a href="research/solver-paper.pdf">Read the research paper</a></p>'
    other_phases = [
        args.root / name
        for name in ("native", "shark-dev", "shark-holdout", "seating", "native-cap1")
    ]
    if args.cli_root:
        other_phases.extend(args.cli_root / name for name in ("smoke", "pilot", "long"))
    if args.composition_root:
        phase = args.composition_root / "composition"
        output = args.root / "research" / "composition"
        report_composition(read_composition(phase), output)
        incidence(phase, output)
        figure += (
            '<p><a href="research/composition/index.html">Fresh replication: '
            "3,072 games across four opponent fields</a> · "
            '<a href="research/composition/seat-incidence.csv">Opponent cash flow '
            "and settlement changes (CSV)</a></p>"
        )
        other_phases.append(phase)
    other_games = sum(
        json.loads(manifest.read_text(encoding="utf-8"))["completed_games"]
        for phase_dir in other_phases
        if (manifest := phase_dir / "manifest.json").is_file()
    )
    (args.root / "report.html").write_text(
        render(report, supplements, figure, other_games), encoding="utf-8"
    )
