"""Reproducible reliability gates independent of profit and model ranking."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import orjson
import polars as pl

from figgiebench.runner.artifacts import load_call_records, load_game_records
from figgiebench.runner.config import QualitySpec


def check_quality(
    directory: str | Path, model_ids: list[str], settings: QualitySpec
) -> dict[str, Any]:
    """Check all recorded calls, including void games; never select on P&L."""
    path = Path(directory)
    manifest = orjson.loads((path / "manifest.json").read_bytes())
    decisions = pl.DataFrame(load_call_records(path), infer_schema_length=None)
    failures: list[str] = []
    if manifest.get("status") != "completed" or manifest.get("void_games", 0):
        failures.append("run did not complete all games without voids")
    if manifest.get("git_dirty") is not False:
        failures.append("run was not generated from a verified clean Git tree")
    models: dict[str, Any] = {}
    for model_id in model_ids:
        rows = (
            decisions.filter(
                (pl.col("player_id") == model_id) & pl.col("call_outcome").is_not_null()
            )
            if not decisions.is_empty()
            else decisions
        )
        count = rows.height
        usable = rows.filter(pl.col("call_outcome") == "ok").height if count else 0
        truncated = rows.filter(pl.col("call_outcome") == "truncated").height if count else 0
        rate = usable / count if count else 0.0
        latencies = (
            rows["wall_latency_ms"].drop_nulls().to_numpy() if count else np.array([], dtype=float)
        )
        latency = float(np.quantile(latencies, 0.95)) if len(latencies) else None
        unknown_cost = rows["cost_usd"].null_count() if count else 0
        models[model_id] = {
            "calls": count,
            "usable": usable,
            "valid_call_rate": rate,
            "truncated": truncated,
            "p95_latency_ms": latency,
            "unknown_cost_calls": unknown_cost,
            "known_cost_usd": float(rows["cost_usd"].sum() or 0.0) if count else 0.0,
        }
        if count < settings.min_calls_per_model or rate < settings.min_valid_call_rate:
            failures.append(f"{model_id}: insufficient calls or usable-call rate")
        if truncated or (latency is not None and latency > settings.max_p95_latency_ms):
            failures.append(f"{model_id}: truncation or excessive p95 latency")
        if settings.require_known_cost and unknown_cost:
            failures.append(f"{model_id}: calls with unknown billing")
    billing_path = path / "billing.json"
    if billing_path.exists():
        billing = orjson.loads(billing_path.read_bytes())
        if billing.get("unresolved_calls") or (
            settings.require_known_cost and billing.get("unpriced_calls")
        ):
            failures.append("unresolved calls remain in the durable journal")
    result = {
        "passed": not failures,
        "failures": failures,
        "models": models,
        "criteria": settings.model_dump(),
        "config_hash": manifest.get("config_hash"),
        "provenance": manifest.get("provenance"),
        "archived_void_games": len(list(load_game_records(path / "void-games.jsonl")))
        if (path / "void-games.jsonl").exists()
        else 0,
        "call_denominator": "all lifetime calls, including archived and unfinished games",
        "note": "A gate validates this sample; it cannot guarantee future API reliability.",
    }
    (path / "quality.json").write_bytes(orjson.dumps(result, option=orjson.OPT_INDENT_2))
    return result
