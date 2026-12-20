"""Paired per-deal comparison of the Reservation Maker against Hybrid in the same seat.

Each population named ``<field>-reservation`` must have a twin ``<field>-hybrid`` with
the same opponents. Per deal seed, the bot's net chips are averaged over the four seat
rotations; the field mean weights retail and informed equally. Intervals resample whole
deals 10,000 times (RNG seed 1128) at the prespecified 97.5% level.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scripts.challenger_report import FIELDS, matched_profits

from figgiebench.runner.artifacts import load_game_records

OPPONENTS = {**FIELDS, "direct": ("counterparty", "consensus", "maker")}
BOTS = ("reservation", "hybrid")
TABLES = {f"{field}-{bot}": (bot, *others) for field, others in OPPONENTS.items() for bot in BOTS}


def interval(delta: np.ndarray) -> list[float]:
    draw = np.random.default_rng(1128).integers(len(delta), size=(10_000, len(delta)))
    low, high = np.quantile(delta[draw].mean(axis=1), [0.0125, 0.9875])
    return [float(low), float(high)]


def report(run: Path) -> dict[str, dict[str, float]]:
    manifest = json.loads((run / "manifest.json").read_bytes())
    config = manifest["config"]
    count = len(TABLES) * 4 * config["deals"]
    if (
        manifest["status"] != "completed"
        or manifest["scorable_games"] != count
        or manifest["void_games"]
    ):
        raise ValueError("The complete scorable grid is required")
    seeds = list(range(config["seed_start"], config["seed_start"] + config["deals"]))
    profits = matched_profits(load_game_records(run), seeds, TABLES)
    out: dict[str, dict[str, float]] = {}
    series: dict[str, dict[str, np.ndarray]] = {}
    for field in OPPONENTS:
        series[field] = {
            bot: np.array(
                [np.mean([profits[f"{field}-{bot}", s, r][bot] for r in range(4)]) for s in seeds]
            )
            for bot in BOTS
        }
    series["field mean"] = {
        bot: (series["retail"][bot] + series["informed"][bot]) / 2 for bot in BOTS
    }
    for name, values in series.items():
        delta = values["reservation"] - values["hybrid"]
        low, high = interval(delta)
        out[name] = {
            "deals": len(delta),
            "reservation": float(values["reservation"].mean()),
            "hybrid": float(values["hybrid"].mean()),
            "delta": float(delta.mean()),
            "low": low,
            "high": high,
            "wins": int((delta > 0).sum()),
            "losses": int((delta < 0).sum()),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    result = report(args.run)
    print(
        f"{'table':<11} {'deals':>5} {'reservation':>11} {'hybrid':>8} {'delta':>7}"
        "  97.5% interval   W/L"
    )
    for name, row in result.items():
        print(
            f"{name:<11} {row['deals']:>5} {row['reservation']:>+11.2f} {row['hybrid']:>+8.2f} "
            f"{row['delta']:>+7.2f}  [{row['low']:+.2f}, {row['high']:+.2f}]  "
            f"{row['wins']}/{row['losses']}"
        )
    (args.run / "reservation_report.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
