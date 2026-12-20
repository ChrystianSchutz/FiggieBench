"""Report the preregistered matched-field contrasts for the two challenger policies."""

import argparse
import json
from collections.abc import Iterable, Mapping
from html import escape
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from figgiebench.runner.artifacts import load_game_records
from figgiebench.runner.rotation import rotate

BOTS = ("counterparty", "consensus", "hybrid", "maker")
FIELDS = {
    "retail": ("noise", "seller", "tilt"),
    "informed": ("fundamentalist", "bottom_feeder", "hoarder"),
}

type Report = dict[str, dict[str, Any]]
type Scores = dict[str, NDArray[np.float64]]
type Record = dict[str, Any]


def matched_profits(
    records: Iterable[Record], seeds: list[int], tables: Mapping[str, tuple[str, ...]]
) -> dict[tuple[str, int, int], dict[str, float]]:
    """Validate all planned seats before pairing profits across populations."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct deal seeds and at least one deal")
    missing = set(product(tables, seeds, range(4)))
    profits = {}
    deals: dict[int, Record] = {}
    for game in records:
        pop, _, rotation = key = (game["population"], game["seed"], game["rotation"])
        if key not in missing or game["status"] != "complete":
            raise ValueError(f"Unexpected, duplicate or incomplete table {key}")
        missing.remove(key)
        if deals.setdefault(game["seed"], game["deal"]) != game["deal"]:
            raise ValueError(f"Different cards for the same seed in {key}")
        rows = sorted(game["outcomes"], key=lambda row: row["seat"])
        if [row["seat"] for row in rows] != list(range(4)) or tuple(
            row["player_id"] for row in rows
        ) != rotate(tables[pop], rotation):
            raise ValueError(f"Seat mismatch in {key}")
        profits[key] = {row["player_id"]: row["net_profit"] for row in rows}
    if missing:
        raise ValueError(f"Missing {len(missing)} planned table(s)")
    return profits


def summarize(records: Iterable[Record], seeds: Iterable[int]) -> tuple[Report, Scores]:
    seeds = list(seeds)
    tables: dict[str, tuple[str, ...]] = {"direct": BOTS}
    tables.update(
        {f"{field}-{bot}": (bot, *others) for field, others in FIELDS.items() for bot in BOTS}
    )
    profits = matched_profits(records, seeds, tables)

    draw = np.random.default_rng(1128).integers(len(seeds), size=(10_000, len(seeds)))
    report: Report = {}
    paired: Scores = {}
    for bot in BOTS:
        fields = {}
        for field in (*FIELDS, "direct"):
            pop = "direct" if field == "direct" else f"{field}-{bot}"
            fields[field] = np.array(
                [np.mean([profits[pop, s, r][bot] for r in range(4)]) for s in seeds]
            )
        paired[bot] = (fields["retail"] + fields["informed"]) / 2
        report[bot] = {key: float(values.mean()) for key, values in fields.items()}
        report[bot]["matched"] = float(paired[bot].mean())
    for bot in ("counterparty", "consensus"):
        delta = paired[bot] - paired["hybrid"]
        report[bot]["delta"] = float(delta.mean())
        report[bot]["interval"] = np.quantile(delta[draw].mean(axis=1), [0.0125, 0.9875]).tolist()
    return report, paired


def number_cell(value: float) -> str:
    color = "24,158,118" if value >= 0 else "208,96,67"
    opacity = min(0.65, 0.08 + abs(value) / 70)
    return f'<td style="background:rgba({color},{opacity:.2f})">{value:+.2f}</td>'


def change_rows(old: Scores, new: Scores) -> str:
    rows = []
    for bot in new:
        delta = new[bot] - old[bot]
        cells = "".join(number_cell(float(x.mean())) for x in (old[bot], new[bot], delta))
        rows.append(f"<tr><th>{escape(bot.title())}</th>{cells}</tr>")
    return "".join(rows)


def change_table(title: str, description: str, old: Scores, new: Scores) -> str:
    return f"""<h2>{title}</h2><p>{description}</p><section><table>
    <tr><th>Policy</th><th>Original</th><th>Revised</th><th>Change</th></tr>
    {change_rows(old, new)}</table></section>"""


def render(report: Report, count: int, deals: int, revision: str, comparisons: str) -> str:
    rows = []
    for bot, metrics in report.items():
        cells = []
        for key in ("retail", "informed", "matched", "direct", "delta"):
            if key not in metrics:
                cells.append("<td>—</td>")
                continue
            cells.append(number_cell(metrics[key]))
        ci = metrics.get("interval")
        cells.append(f"<td>[{ci[0]:+.2f}, {ci[1]:+.2f}]</td>" if ci else "<td>—</td>")
        rows.append(f"<tr><th>{bot.title()}</th>{''.join(cells)}</tr>")
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Challenger field test</title>
<style>:root{{color-scheme:light dark}}
body{{font:16px system-ui;max-width:66rem;margin:5vh auto;padding:1rem}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
td,th{{padding:.7rem;text-align:right;border-bottom:1px solid #8886}}
th:first-child{{text-align:left}}section{{overflow:auto}}p{{max-width:70ch}}</style>
<h1>Challenger field test</h1>{comparisons}
<h2>CPU opponents</h2><p>{count:,} completed tables · {deals} deals · four seat rotations
· source {revision[:8]}</p><section><table><thead><tr><th>Policy</th><th>Retail</th>
<th>Informed</th><th>Field mean</th><th>Direct</th><th>Field mean vs hybrid</th>
<th>97.5% interval</th></tr></thead><tbody>{"".join(rows)}</tbody></table></section>
<p>Values are net chips per game. The two opponent fields carry equal weight.
Direct play puts all four policies at one table. Intervals resample whole deals
10,000 times with seed 1128.</p></html>"""


def field(directory: Path) -> tuple[Report, Scores, Record, range]:
    manifest = json.loads((directory / "manifest.json").read_bytes())
    config = manifest["config"]
    count = 36 * config["deals"]
    if (
        manifest["status"] != "completed"
        or manifest["scorable_games"] != count
        or manifest["void_games"]
    ):
        raise ValueError("The complete scorable grid is required")
    seeds = range(config["seed_start"], config["seed_start"] + config["deals"])
    report, paired = summarize(load_game_records(directory), seeds)
    return report, paired, manifest, seeds


def spar(directory: Path) -> tuple[Record, Scores]:
    manifest = json.loads((directory / "manifest.json").read_bytes())
    config = manifest["config"]
    players = tuple(config["populations"][0]["agents"])
    seeds = range(config["seed_start"], config["seed_start"] + config["deals"])
    expected = set(product(seeds, range(len(players))))
    values = {}
    if manifest["status"] != "completed" or manifest["scorable_games"] != len(expected):
        raise ValueError("A complete rotated sparring run is required")
    for game in load_game_records(directory):
        key = game["seed"], game["rotation"]
        if key not in expected or game["status"] != "complete":
            raise ValueError(f"Unexpected Astra game {key}")
        expected.remove(key)
        rows = sorted(game["outcomes"], key=lambda r: r["seat"])
        if [r["seat"] for r in rows] != list(range(len(players))) or tuple(
            r["player_id"] for r in rows
        ) != rotate(players, key[1]):
            raise ValueError(f"Astra seat mismatch in {key}")
        values[key] = {r["player_id"]: r["net_profit"] for r in rows}
    if expected:
        raise ValueError("Missing Astra game")
    return config, {
        p: np.array([np.mean([values[s, r][p] for r in range(len(players))]) for s in seeds])
        for p in players
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--astra", nargs=2, type=Path, metavar=("ORIGINAL", "REVISED"))
    args = parser.parse_args()
    directory = args.directory
    report, paired, manifest, seeds = field(directory)
    comparisons = ""
    if args.astra:
        (ca, a), (cb, b) = (spar(d) for d in args.astra)
        if ca != cb:
            raise ValueError("Astra configurations differ")
        comparisons += change_table(
            "At the table with GPT-6.2 Astra",
            f"{ca['deals']} fresh deals per version, all four rotations. Net chips per game. "
            "Astra plays the hands again for each version.",
            a,
            b,
        )
        print("Astra paired changes by deal:", {p: (b[p] - a[p]).tolist() for p in b})
        headers = "".join(f"<th>{escape(p.title())}</th>" for p in b)
        deal_rows = []
        for index in range(ca["deals"]):
            cells = "".join(number_cell(float(b[p][index] - a[p][index])) for p in b)
            deal_rows.append(f"<tr><th>{ca['seed_start'] + index}</th>{cells}</tr>")
        comparisons += (
            "<details><summary>See the change on each Astra deal</summary>"
            f"<section><table><tr><th>Deal seed</th>{headers}</tr>"
            f"{''.join(deal_rows)}</table></section></details>"
        )
    if args.control:
        _, old, control_manifest, _ = field(args.control)
        if control_manifest["config"] != manifest["config"]:
            raise ValueError("CPU configurations differ")
        comparisons += change_table(
            "Did the revisions improve profit?",
            f"Identical {len(seeds)} deals and opponents in both versions. Field mean in chips.",
            old,
            paired,
        )
        draw = np.random.default_rng(1128).integers(len(seeds), size=(10_000, len(seeds)))
        for bot in ("counterparty", "consensus"):
            diff = paired[bot] - old[bot]
            interval = np.quantile(diff[draw].mean(axis=1), [0.0125, 0.9875])
            comparisons += (
                f"<p>{bot.title()} change {diff.mean():+.2f} chips, "
                f"97.5% interval [{interval[0]:+.2f}, {interval[1]:+.2f}].</p>"
            )
            print(bot, "change", diff.mean(), "interval", interval.tolist())
    (directory / "challengers.html").write_text(
        render(report, manifest["scorable_games"], len(seeds), manifest["git_sha"], comparisons),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
