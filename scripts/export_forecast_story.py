"""Export verified aggregate results and one preselected probability trajectory for Astro."""

import argparse
import json
import math
from pathlib import Path
from typing import Any

from scripts.forecast_study import CLOCK, LINES, MODELS, SPLITS, digest, plays, score
from scripts.verify_solver_study import verify_source

ARCHIVES = {
    "fit": (640, "6e23548a0b84182a44b706cd578186f62a078a27ee9bbb42c96f5987cf7ee5b0"),
    "test": (384, "80f62dbfe3a57b83a9512860be3e8c9cc25fc3f4ccbb3f8d2b1ddfe983b0e5e0"),
    "play": (1024, "0f0420290d2855ad61b00e80af9250cab08ad23b85da4ecedfcbf5fc566d691a"),
}


def agrees(computed: Any, archived: Any) -> bool:
    """Allow rounding across BLAS implementations while preserving the JSON schema."""
    if type(computed) is not type(archived):
        return False
    if isinstance(computed, dict):
        return computed.keys() == archived.keys() and all(
            agrees(value, archived[key]) for key, value in computed.items()
        )
    if isinstance(computed, list):
        return len(computed) == len(archived) and all(
            agrees(left, right) for left, right in zip(computed, archived, strict=True)
        )
    if isinstance(computed, float):
        return math.isfinite(computed) and math.isclose(
            computed, archived, rel_tol=0, abs_tol=1e-13
        )
    return bool(computed == archived)


def export(root: Path) -> dict[str, Any]:
    results: dict[str, dict[str, Any]] = {}
    for phase, (count, pin) in ARCHIVES.items():
        folder = root / phase
        manifest = json.loads((folder / "manifest.json").read_bytes())
        journal = (folder / "tables.jsonl").read_bytes()
        summary = (folder / "summary.json").read_bytes()
        if (
            manifest["status"] != "completed"
            or manifest["git_dirty"]
            or manifest["git_sha"] != "73d7087e06d2bc7146f954b9813ccf3fb90c6e25"
            or manifest["void_games"]
            or any(
                manifest[key] != count
                for key in ("planned_games", "completed_games", "scorable_games")
            )
            or manifest["table_sha256"] != digest(journal)
            or digest(journal) != pin
            or digest(summary) != manifest["summary_sha256"]
        ):
            raise ValueError(f"Unexpected forecast evidence in {phase}")
        verify_source(manifest, "forecast_study.py")
        if (
            phase == "fit"
            and digest(summary)
            != "d2463be805f796305bf23872f5a0253106f1fb9f39a7cd87ac15a416e528087a"
        ):
            raise ValueError("Trained model differs from the frozen validation selection")
        if phase != "fit" and manifest["config"]["weights"] != results["fit"]:
            raise ValueError("Evaluation used different coefficients")
        results[phase] = json.loads(summary)
        rows = [json.loads(line) for line in journal.splitlines()]
        if phase == "test" and not agrees(score(rows, results["fit"]), results[phase]):
            raise ValueError("Forecasts disagree with archived weights and test rows")
        if phase == "play" and not agrees(plays(rows), results[phase]):
            raise ValueError("Trading results disagree with settlement rows")
    return {
        "horizons": [i // 1000 for i in CLOCK],
        "model_names": MODELS,
        "lineups": LINES,
        "deals": {label: n for label, (_, n) in SPLITS.items()},
        "test": results["test"],
        "play": results["play"],
        "ridges": {k: v["ridge"] for k, v in results["fit"].items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(export(args.root), indent=2) + "\n", encoding="utf-8")
