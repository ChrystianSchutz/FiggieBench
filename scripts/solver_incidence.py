"""Exploratory accounting of who gains when a hybrid replaces a taker."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scripts.solver_composition import FIELDS, SEEDS, read_tables
from scripts.solver_study import read_rows

COMPONENTS = ("profit", "cash_flow", "cards", "majority")


def incidence(directory: Path, output: Path) -> None:
    """Reconcile every seat and payout component on matched deals and rotations."""
    read_tables(directory)
    arms: dict[tuple[str, int, int], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in read_rows(directory):
        field, policy = row["population"].split("__")
        if policy in ("taker", "online_static_prices"):
            arms[field, row["seed"], row["rotation"]][policy] = {
                "focal" if name == policy else name: values
                for name, values in row["outcomes"].items()
            }
    # Each field/seed/role gets one observation after averaging the four rotations.
    paired: dict[tuple[str, int, str], list[list[int]]] = defaultdict(list)
    for (field, seed, _), arm in arms.items():
        hybrid, taker = arm["online_static_prices"], arm["taker"]
        diffs = {role: [hybrid[role][k] - taker[role][k] for k in COMPONENTS] for role in hybrid}
        if any(sum(d) != 0 for d in zip(*diffs.values(), strict=True)):
            raise ValueError("A chip component is not conserved across the substituted tables")
        for role, diff in diffs.items():
            paired[field, seed, role].append(diff)
    output.mkdir(exist_ok=True, parents=True)
    draws = np.random.default_rng(623712).integers(0, len(SEEDS), (10000, len(SEEDS)))
    with (
        (output / "seat-incidence.csv").open("w", encoding="utf-8", newline="") as summary,
        (output / "seat-incidence-by-deal.csv").open("w", encoding="utf-8", newline="") as data,
    ):
        write, raw = csv.writer(summary), csv.writer(data)
        write.writerow(("field", "role", *COMPONENTS, "profit_low_95", "profit_high_95"))
        raw.writerow(("field", "role", "seed", *COMPONENTS))
        for field in FIELDS:
            for role in sorted({r for f, _, r in paired if f == field}):
                values = np.array([paired[field, s, role] for s in SEEDS], dtype=float)
                if values.shape != (64, 4, 4):
                    raise ValueError("Incomplete seat accounting grid")
                averages = values.mean(axis=1)
                low, high = np.percentile(averages[:, 0][draws].mean(axis=1), [2.5, 97.5])
                write.writerow((field, role, *averages.mean(axis=0), low, high))
                raw.writerows(
                    (field, role, seed, *v) for seed, v in zip(SEEDS, averages, strict=True)
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    incidence(args.directory, args.output)
