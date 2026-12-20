"""Render the subscription players' short, rotated games alongside the CPU study."""

import json
from collections import Counter
from html import escape
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

from figgiebench.runner.artifacts import load_call_records, load_game_records


def _profit_cell(value: float) -> str:
    color = "#37a87b" if value >= 0 else "#d56645"
    intensity = round(min(60, 8 + 1.2 * abs(value)))
    return (
        f'<td style="background:color-mix(in srgb, {color} {intensity}%, transparent)">'
        f"{value:+.3f}</td>"
    )


def _table(headings: list[str], rows: list[str]) -> str:
    head = "".join(f"<th>{escape(str(label))}</th>" for label in headings)
    body = "".join(f"<tr>{row}</tr>" for row in rows)
    return (
        f'<div class="scroll"><table><thead><tr>{head}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>"
    )


def _comparison(config: dict[str, Any], games: list[dict[str, Any]]) -> str:
    seeds = sorted({g["seed"] for g in games})
    rows = []
    for spec in config["agents"]:
        player = spec["id"]
        provider = spec["params"].get("provider", {})
        label = provider.get("model", player)
        if player == "solver":
            variant = "taker" if spec["params"].get("quote_weight") == 0 else "default"
            label = f"Inventory solver ({variant})"
        played = [
            (game["seed"], outcome)
            for game in games
            for outcome in game["outcomes"]
            if outcome["player_id"] == player
        ]
        scores = [mean(o["net_profit"] for s, o in played if s == seed) for seed in seeds]
        maker = sum(o["stats"]["trades_as_passive"] for _, o in played)
        taker = sum(o["stats"]["trades_as_aggressor"] for _, o in played)
        turns = [d for g in games for d in g["decisions"] if d["player_id"] == player]
        illegal = sum(d["accepted"] is False for d in turns)
        rows.append(
            f"<th>{escape(label)}</th>"
            + "".join(_profit_cell(score) for score in scores)
            + _profit_cell(mean(scores))
            + f"<td>{maker}</td><td>{taker}</td><td>{illegal}/{len(turns)}</td>"
        )
    return _table(
        [
            "Player",
            *[f"Seed {s}" for s in seeds],
            "Mean chips",
            "Maker fills",
            "Taker fills",
            "Rejected/actions",
        ],
        rows,
    )


def _health(config: dict[str, Any], calls: list[dict[str, Any]]) -> str:
    rows = []
    for spec in config["agents"]:
        if spec["type"] != "llm":
            continue
        model = escape(spec["params"]["provider"]["model"])
        recorded = [c for c in calls if c["player_id"] == spec["id"]]
        counts = Counter(c["call_outcome"] for c in recorded)
        latencies = [c["wall_latency_ms"] for c in recorded if c["wall_latency_ms"] is not None]
        p95 = f"{np.percentile(latencies, 95) / 1000:.2f} s" if latencies else "—"
        failures = ", ".join(
            f"{n} {escape(str(k))}" for k, n in sorted(counts.items()) if k != "ok"
        )
        badge = f"<strong>{failures}</strong>" if failures else "0"
        unpriced = sum(c["cost_usd"] is None for c in recorded)
        rows.append(
            f"<th>{model}</th><td>{counts['ok']}/{len(recorded)}</td><td>{badge}</td>"
            f"<td>{p95}</td><td>{unpriced}</td>"
        )
    return _table(["CLI player", "Usable/calls", "Failures", "p95 latency", "Unpriced calls"], rows)


def _full_rotations(config: dict[str, Any], games: list[dict[str, Any]]) -> bool:
    seeds = range(config["seed_start"], config["seed_start"] + config["deals"])
    seats = range(config["rules"]["num_players"])
    expected = {(seed, seat) for seed in seeds for seat in seats}
    observed = {(g["seed"], g["rotation"]) for g in games}
    return observed == expected and len(games) == len(expected)


def render_cli_section(root: Path) -> str:
    """Build the diagnostic section from the durable call journals and scored tables."""
    parts = [
        "<h2>Live subscription players</h2><p>One model invocation per position, medium "
        "reasoning, the assisted prompt and a shared public market. Each comparison covers "
        "two independent deals with four seat rotations. Values are net chips per game. "
        "The route check tests transport and legal actions.</p>"
    ]
    for phase, title in (
        ("smoke", "Route check"),
        ("pilot", "Four turns per seat"),
        ("long", "Twelve turns per seat"),
    ):
        path = root / phase
        manifest = path / "manifest.json"
        parts.append(f"<h3>{title}</h3>")
        if not manifest.is_file():
            parts.append("<p><strong>No run manifest</strong></p>")
            continue
        data = json.loads(manifest.read_bytes())
        config = data["config"]
        games = list(load_game_records(path)) if (path / "games.jsonl").exists() else []
        calls = load_call_records(path)
        status = escape(str(data["status"]))
        complete = [g for g in games if g["status"] == "complete"]
        source = "clean" if data.get("git_dirty") is False else "unverified or modified"
        parts.append(
            f"<p>{status.capitalize()} · {len(complete)}/{data['planned_games']} scored games "
            f"· {data.get('void_games', 0)} void. "
            f"Source tree {source}.</p>"
        )
        parts.append(_health(config, calls))
        if phase != "smoke" and status == "completed":
            if _full_rotations(config, complete) and not data.get("void_games", 0):
                parts.append(_comparison(config, complete))
            else:
                parts.append("<p><strong>Incomplete rotation coverage</strong></p>")
    return "".join(parts)
