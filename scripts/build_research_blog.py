"""Build a self-contained field report from two complete, clean paired diagnostics.

This script exports only curated aggregates and token/latency telemetry. Requests,
raw answers, key/account metadata and local paths stay in the ignored run directories.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from collections import Counter
from html import escape
from pathlib import Path
from typing import Any

import numpy as np
import orjson
import polars as pl

from figgiebench.agents.llm.prompts import PROMPT_VERSION
from figgiebench.engine.cards import ALL_DECK_CONFIGURATIONS, Suit
from figgiebench.evaluation.analysis import analyze_run
from figgiebench.evaluation.bootstrap import bootstrap_mean
from figgiebench.runner.artifacts import load_game_records
from figgiebench.runner.provenance import implementation_provenance

ROOT = Path(__file__).resolve().parents[1]
SUITS = list(Suit)
PALETTE = {"rules": "#145fd1", "assisted": "#087e82"}


def decision_cost_evidence(data: dict[str, Any], history: Path | None) -> dict[str, Any]:
    """Amortize all recorded charges, including failed calls, over explicit units."""
    rows = []

    def add(label: str, cohort: str, calls: int, usable: int, cost: float, **extra: Any):
        rows.append(
            {
                "label": label,
                "cohort": cohort,
                "calls": calls,
                "usable": usable,
                "recorded_charge_usd": cost,
                "usd_per_call": cost / calls,
                "usd_per_usable": cost / usable if usable else None,
                "usd_per_12_calls": 12 * cost / calls,
                "usd_per_100_seat_games_12_calls": 1200 * cost / calls,
                "usd_per_12_usable_equivalent": 12 * cost / usable if usable else None,
                **extra,
            }
        )

    for key, condition_data in data["conditions"].items():
        settings = condition_data["frozen_config"]["agents"][0]["params"]
        add(
            f"Luna / {key}",
            "clean Luna diagnostic",
            condition_data["calls"],
            condition_data["outcomes"].get("ok", 0),
            condition_data["cost"],
            source=condition_data["artifact_sha256"],
            mean_reasoning_tokens=float(
                np.mean([call["reasoning"] for call in condition_data["call_data"]])
            ),
            calls_per_recorded_seat_game=condition_data["calls"] / condition_data["games"],
            mean_usd_per_recorded_seat_game=condition_data["cost"] / condition_data["games"],
            requested_model=settings["provider"]["model"],
            route_only=settings["provider"].get("extra_body", {}).get("provider", {}).get("only"),
            reasoning=settings["provider"].get("extra_body", {}).get("reasoning"),
            max_output_tokens=settings["max_output_tokens"],
            track=settings["track"],
        )
    if history is not None:
        studies = [
            (
                "openrouter-official-40",
                "historical routed pilot",
                {
                    "deepseek-v4-flash": "DeepSeek V4 / Together",
                    "glm-5.3-flash": "GLM 5.3 / Z.ai",
                    "mercury-2.5": "Mercury 2.5",
                    "muse-spark-1.3-contributor": "Muse Spark Contributor",
                },
            ),
            (
                "openrouter-muse-strategies-192",
                "historical failed protocol",
                {
                    "deepseek-v4-flash-latest": "DeepSeek / old alias",
                    "glm-flash-latest": "GLM / old alias",
                    "qwen3.7-flash": "Qwen 3.7",
                    "muse-rules-only": "Muse / old rules track",
                },
            ),
        ]
        for study, cohort, players in studies:
            directory = history / study
            manifest = orjson.loads((directory / "manifest.json").read_bytes())
            decisions = pl.read_parquet(directory / "decisions.parquet")
            sources = {
                name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                for name in ("manifest.json", "decisions.parquet")
            }
            for player, label in players.items():
                agent = next(
                    agent for agent in manifest["config"]["agents"] if agent["id"] == player
                )
                settings = agent["params"]
                calls = decisions.filter(
                    (pl.col("player_id") == player) & pl.col("call_outcome").is_not_null()
                )
                if calls.is_empty() or calls["cost_usd"].null_count():
                    raise ValueError(f"{study}/{player}: cannot publish a partial mean charge")
                count = calls.height
                usable = calls.filter(pl.col("call_outcome") == "ok").height
                cost = float(calls["cost_usd"].sum())
                games = calls["game_id"].n_unique()
                add(
                    label,
                    cohort,
                    count,
                    usable,
                    cost,
                    source=sources,
                    generation_commit=manifest["git_sha"],
                    generation_dirty=manifest.get("git_dirty"),
                    study=study,
                    source_player_id=player,
                    mean_reasoning_tokens=float(calls["reasoning_tokens"].mean()),
                    calls_per_recorded_seat_game=count / games,
                    mean_usd_per_recorded_seat_game=cost / games,
                    outcomes=dict(Counter(calls["call_outcome"].to_list())),
                    requested_model=settings["provider"]["model"],
                    route_only=settings["provider"]
                    .get("extra_body", {})
                    .get("provider", {})
                    .get("only"),
                    reasoning=settings["provider"].get("extra_body", {}).get("reasoning"),
                    max_output_tokens=settings["max_output_tokens"],
                    track=settings["track"],
                )
    return {
        "standard_seat_game_calls": 12,
        "preflight_included": False,
        "rows": rows,
        "interpretation": "Recorded charges, not a causal comparison or reconciled legacy ledger.",
    }


def decision_cost_markdown(data: dict[str, Any]) -> str:
    """Keep attempted-call, usable-answer and game denominators distinct."""
    evidence = data.get("decision_costs")
    if evidence is None:
        return "Recorded per-decision cost evidence is not included in this dataset."
    rows = []
    for row in evidence["rows"]:
        usable_cost = row["usd_per_usable"]
        usable_text = f"${usable_cost:.6f}" if usable_cost is not None else "undefined"
        rows.append(
            f"| {row['label']} ({row['cohort']}) | {row['calls']} | "
            f"{100 * row['usable'] / row['calls']:.1f}% | ${row['usd_per_call']:.6f} | "
            f"{usable_text} | ${row['usd_per_12_calls']:.6f} | "
            f"${row['usd_per_100_seat_games_12_calls']:.3f} |"
        )
    return "\n".join(
        [
            "| Model / recorded study | Calls | Usable | USD/call | USD/usable answer | "
            "USD/12-call seat-game | USD/100 such games |",
            "|---|---:|---:|---:|---:|---:|---:|",
            *rows,
        ]
    )


def decision_cost_html(data: dict[str, Any]) -> str:
    """Render the cost table on the server so it also works without JavaScript."""
    evidence = data.get("decision_costs")
    if evidence is None:
        return "<p>Per-decision cost evidence is not included in this dataset.</p>"
    rows = []
    for row in evidence["rows"]:
        usable_cost = row["usd_per_usable"]
        usable_text = f"${usable_cost:.6f}" if usable_cost is not None else "undefined"
        rows.append(
            f"<tr><th scope='row'>{escape(row['label'])}<br>"
            f"<span class='small'>{escape(row['cohort'])}</span></th>"
            f"<td>{100 * row['usable'] / row['calls']:.1f}%<br>"
            f"<span class='small'>{row['usable']}/{row['calls']}</span></td>"
            f"<td>${row['usd_per_call']:.6f}</td><td>{usable_text}</td>"
            f"<td>${row['usd_per_12_calls']:.6f}</td>"
            f"<td>${row['usd_per_100_seat_games_12_calls']:.3f}</td></tr>"
        )
    return (
        "<table><caption class='small'>USD; preflight excluded. "
        "Usable means parsed, not profitable. "
        "100 games extrapolates the recorded mean.</caption>"
        "<thead><tr><th scope='col'>Model / study</th><th scope='col'>Usable / all calls</th>"
        "<th scope='col'>Per call</th><th scope='col'>Per usable answer</th>"
        "<th scope='col'>Per 12-call seat-game</th><th scope='col'>Per 100 games</th></tr>"
        "</thead><tbody>" + "".join(rows) + "</tbody></table>"
    )


def cost_failure_note(data: dict[str, Any]) -> str:
    """Derive the cost-of-failure prose from the same exported denominators."""
    legacy = {
        row["label"]: row
        for row in data.get("decision_costs", {}).get("rows", [])
        if row["cohort"] == "historical failed protocol"
    }
    labels = ["GLM / old alias", "DeepSeek / old alias", "Qwen 3.7"]
    if not all(label in legacy for label in labels):
        return "Legacy failure-cost denominators are not included in this dataset."
    glm = legacy[labels[0]]
    multipliers = "; ".join(
        f"{label.split(' /')[0]} {legacy[label]['calls'] / legacy[label]['usable']:.2f}x"
        for label in labels
    )
    return (
        f"In the historical failed protocol, GLM's ${glm['recorded_charge_usd']:.6f} "
        f"paid for {glm['calls']:,} calls but only {glm['usable']} usable answers. "
        f"All-spend-per-usable-answer / mean-call-charge multipliers: {multipliers}. "
        "These are different historical configurations from the later routed pilot. "
        "They diagnose the cost of failure; they do not isolate reasoning's causal effect."
    )


def condition(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read only completed runs; preserve all call outcomes in reliability counts."""
    manifest = orjson.loads((path / "manifest.json").read_bytes())
    if manifest.get("git_dirty") is not False or manifest.get("status") != "completed":
        raise ValueError(f"{path.name}: blog requires a complete clean experiment")
    records = list(load_game_records(path))
    if any(row.get("status") != "complete" for row in records):
        raise ValueError("do not silently drop void games from a publication")
    games = pl.read_parquet(path / "games.parquet")
    decisions = pl.read_parquet(path / "decisions.parquet")
    calls = decisions.filter((pl.col("player_id") == "luna") & pl.col("call_outcome").is_not_null())
    if calls["cost_usd"].null_count():
        raise ValueError("unknown costs require reconciliation before blogging")
    analysis = analyze_run(path)
    summary = analysis.agents["luna"]
    luna_games = games.filter(pl.col("player_id") == "luna")
    populations: dict[str, Any] = {}
    for pop in sorted(games["population"].unique().to_list()):
        agents: dict[str, Any] = {}
        for who in sorted(games["player_id"].unique().to_list()):
            rows = games.filter((pl.col("population") == pop) & (pl.col("player_id") == who))
            if rows.is_empty():
                continue
            means = rows.group_by("seed").agg(pl.col("net_profit").mean()).sort("seed")
            values = means["net_profit"].to_list()
            interval = bootstrap_mean(values)
            agents[who] = {
                "mean": interval.point,
                "ci": [interval.low, interval.high],
                "deals": values,
                "seeds": means["seed"].to_list(),
                "trading": rows["trading_pnl"].mean(),
                "card": rows["card_payout"].mean(),
                "majority": rows["majority_share"].mean(),
            }
        populations[pop] = {"agents": agents}
    billing = orjson.loads((path / "billing.json").read_bytes())
    preflight = orjson.loads((path / "preflight" / "billing.json").read_bytes())
    gate = orjson.loads((path / "quality.json").read_bytes())
    preliminary_gate = orjson.loads((path / "preflight" / "quality.json").read_bytes())
    if billing["calls"] != calls.height or billing["unresolved_calls"]:
        raise ValueError("call journal and final decisions do not reconcile")
    call_data = [
        {
            "output": row["output_tokens"],
            "input": row["input_tokens"],
            "cached": row["cached_input_tokens"],
            "reasoning": row["reasoning_tokens"],
            "latency": row["wall_latency_ms"],
            "cost": row["cost_usd"],
            "outcome": row["call_outcome"],
            "attempts": row["attempts"],
        }
        for row in calls.iter_rows(named=True)
    ]
    return {
        "commit": manifest["git_sha"],
        "config_hash": manifest["config_hash"],
        "frozen_config": manifest["config"],
        "artifact_sha256": {
            name: hashlib.sha256((path / name).read_bytes()).hexdigest()
            for name in ("manifest.json", "games.jsonl", "calls.jsonl", "billing.json")
        },
        "source_sha256": manifest["provenance"]["source_sha256"],
        "games": len(records),
        "independent_deals": analysis.independent_deals,
        "calls": calls.height,
        "valid": summary.valid_call_rate,
        "illegal_action_rate": summary.illegal_action_rate,
        "settlement": {
            "trading": luna_games["trading_pnl"].mean(),
            "card": luna_games["card_payout"].mean(),
            "majority": luna_games["majority_share"].mean(),
            "profit": luna_games["net_profit"].mean(),
        },
        "brier": summary.calibration.brier,
        "predictions": summary.calibration.predictions,
        "p95": float(np.quantile(calls["wall_latency_ms"].to_numpy(), 0.95)),
        "mean_input": calls["input_tokens"].mean(),
        "mean_output": calls["output_tokens"].mean(),
        "cost": billing["total_cost_usd"],
        "preflight_cost": preflight["total_cost_usd"],
        "preflight_calls": preflight["calls"],
        "preflight_games": manifest["config"]["preflight"]["deals"] * 8,
        "preflight_passed": preliminary_gate["passed"],
        "final_passed": gate["passed"],
        "gate_failures": gate["failures"],
        "outcomes": dict(Counter(calls["call_outcome"].to_list())),
        "populations": populations,
        "pricing": summary.pricing,
        "call_data": call_data,
    }, records


def collect(rules: Path, assisted: Path) -> dict[str, Any]:
    """Pair populations and seeds before averaging treatment differences."""
    r, records = condition(rules)
    a, _ = condition(assisted)
    if r["source_sha256"] != a["source_sha256"] or r["commit"] != a["commit"]:
        raise ValueError("conditions must use the same clean implementation")
    if r["independent_deals"] != 10 or a["independent_deals"] != 10:
        raise ValueError("this draft template is for the registered ten-deal diagnostic")
    differences: dict[int, list[float]] = {}
    for pop in ["naive", "informed"]:
        left, right = (
            r["populations"][pop]["agents"]["luna"],
            a["populations"][pop]["agents"]["luna"],
        )
        if left["seeds"] != right["seeds"]:
            raise ValueError("treatment conditions do not share deal seeds")
        for seed, before, after in zip(left["seeds"], left["deals"], right["deals"], strict=True):
            differences.setdefault(seed, []).append(after - before)
    values = [float(np.mean(differences[seed])) for seed in sorted(differences)]
    interval = bootstrap_mean(values)
    selected = sorted(records, key=lambda row: row["game_id"])[0]
    trades = [event for event in selected["events"] if event["event_type"] == "trade"]
    goal = [s.value for s in SUITS].index(selected["goal_suit"])
    delta = interval.point
    opening = (
        f"In this ten-deal diagnostic, assisted Luna earned {delta:+.2f} more "
        f"net chips per game than rules-only Luna. The matched 95% interval is "
        f"[{interval.low:+.2f}, {interval.high:+.2f}]. This is an exploratory intervention "
        "in one model, including an operational replication, not a ranking or an isolated "
        "test of arithmetic alone."
    )
    return {
        "schema_version": 1,
        "date": "2026-10-03",
        "commit": r["commit"],
        "analysis_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "analysis_provenance": implementation_provenance(),
        "prompt_version": PROMPT_VERSION,
        "conditions": {"rules": r, "assisted": a},
        "paired": {"mean": delta, "ci": [interval.low, interval.high], "deals": values},
        "opening": opening,
        "total_cost": sum(q["cost"] + q["preflight_cost"] for q in [r, a]),
        "total_games": sum(q["games"] + q["preflight_games"] for q in [r, a]),
        "gate_summary": "Both preflights and both final quality gates passed."
        if all(q["preflight_passed"] and q["final_passed"] for q in [r, a])
        else "At least one quality gate failed; inspect the exported gate evidence.",
        "decks": [
            {"counts": [deck.counts[suit] for suit in SUITS], "goal": SUITS.index(deck.goal_suit)}
            for deck in ALL_DECK_CONFIGURATIONS
        ],
        "replay": {
            "id": selected["game_id"],
            "population": selected["population"],
            "seed": selected["seed"],
            "goal": goal,
            "luna_profit": next(
                o["net_profit"] for o in selected["outcomes"] if o["player_id"] == "luna"
            ),
            "selection_rule": "first complete rules-only game in sorted game-ID order",
            "trades": [
                {
                    "time": event["sim_time_ms"],
                    "price": event["price"],
                    "suit": [s.value for s in SUITS].index(event["suit"]),
                }
                for event in trades
            ],
        },
    }


def campaign_evidence(prior: Path, smoke: Path) -> dict[str, Any]:
    """Disclose failed experiments using their recorded bills, without account metadata."""
    manifest = orjson.loads((prior / "manifest.json").read_bytes())
    billing = orjson.loads((prior / "billing.json").read_bytes())
    preliminary = orjson.loads((prior / "preflight" / "billing.json").read_bytes())
    records = list(load_game_records(prior))
    if manifest["status"] == "completed" or billing["unpriced_calls"] != 2:
        raise ValueError("the retained failed attempt must match the disclosed evidence")
    latest = orjson.loads((smoke / "manifest.json").read_bytes())
    latest_billing = orjson.loads((smoke / "billing.json").read_bytes())
    latest_gate = orjson.loads((smoke / "quality.json").read_bytes())
    earlier = smoke.parent / "luna-hardened-smoke"
    earlier_billing = orjson.loads((earlier / "billing.json").read_bytes())
    if latest["status"] != "completed" or latest["git_dirty"] is not False:
        raise ValueError("latest integration test did not complete on clean code")
    return {
        "prior_rules": {
            "status": manifest["status"],
            "completed_games": sum(row["status"] == "complete" for row in records),
            "void_games": sum(row["status"] != "complete" for row in records),
            "recorded_games": len(records),
            "planned_games": 80,
            "calls": billing["calls"],
            "preflight_calls": preliminary["calls"],
            "known_cost": billing["known_cost_usd"] + preliminary["known_cost_usd"],
            "unknown_cost_calls": billing["unpriced_calls"],
            "stop_reason": "uncertain transport billing; no paid resume without receipts",
        },
        "hardened_smoke": {
            "commit": latest["git_sha"],
            "games": latest["scorable_games"],
            "calls": latest_billing["calls"],
            "cost": latest_billing["total_cost_usd"],
            "passed": latest_gate["passed"],
            "valid": latest_gate["models"]["luna"]["valid_call_rate"],
        },
        "earlier_integration": {
            "calls": earlier_billing["calls"],
            "cost": earlier_billing["total_cost_usd"],
            "note": "Earlier 144-call adapter/accounting check at commit 66fb1d3.",
        },
        "note": "Recorded experiment charges; individual unresolved bills remain unknown.",
    }


def export_figures(data: dict[str, Any], assets: Path) -> None:  # noqa: PLR0915
    """Export publication-ready static fallbacks with standard plotting tools."""
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "results" / "_quality-20261003" / "mpl"))
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#aab5bf",
            "axes.labelcolor": "#425365",
            "text.color": "#182c40",
            "xtick.color": "#64717c",
            "ytick.color": "#64717c",
            "savefig.facecolor": "#f2f1ed",
            "figure.facecolor": "#f2f1ed",
            "axes.facecolor": "#f2f1ed",
        }
    )
    assets.mkdir(parents=True, exist_ok=True)

    def save(name: str, fig: Any) -> None:
        vector = assets / f"{name}.svg"
        fig.savefig(vector, bbox_inches="tight")
        vector_text = "\n".join(
            line.rstrip() for line in vector.read_text(encoding="utf-8").splitlines()
        )
        vector.write_text(vector_text + "\n", encoding="utf-8")
        fig.savefig(assets / f"{name}.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.barh(
        ["Independent deals", "Population blocks", "Games"],
        [2, 10, 40],
        color=["#087e82", "#e9b967", "#145fd1"],
    )
    ax.set_xlabel("Historical pilot count: these are not interchangeable sample sizes")
    save("sample", fig)

    from figgiebench.engine.cards import SuitCounts  # noqa: PLC0415
    from figgiebench.inference.posterior import goal_probabilities  # noqa: PLC0415

    p = goal_probabilities(SuitCounts(1, 6, 2, 1))
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.bar(
        [s.value.title() for s in SUITS],
        [p[s] for s in SUITS],
        color=["#145fd1", "#087e82", "#d36148", "#e9b967"],
    )
    ax.set_ylabel("P(paying suit | private hand)")
    ax.set_title("One spade, six clubs, two hearts, one diamond · exact hand posterior")
    save("posterior", fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharex=True)
    for ax, pop in zip(axes, ["naive", "informed"], strict=True):
        for index, (who, cond) in enumerate(
            [(w, c) for w in ["luna", "fundamentalist"] for c in PALETTE]
        ):
            q = data["conditions"][cond]["populations"][pop]["agents"][who]
            ax.plot(q["ci"], [index, index], color=PALETTE[cond], lw=3)
            ax.scatter(
                q["deals"], np.full(len(q["deals"]), index), color=PALETTE[cond], s=14, alpha=0.3
            )
            ax.scatter(q["mean"], index, color=PALETTE[cond], s=65)
        ax.set_yticks(
            range(4), ["Luna / rules", "Luna / assisted", "Anchor / rules", "Anchor / assisted"]
        )
        ax.invert_yaxis()
        ax.axvline(0, color="#9baab7", lw=1)
        ax.set_title(pop.title() + " opponents")
        ax.set_xlabel("Net chips/game · 95% deal-cluster CI · 10 deals")
    fig.tight_layout()
    save("profit", fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    values = data["paired"]["deals"]
    ax.bar(range(1, 11), values, color=["#087e82" if v >= 0 else "#d36148" for v in values])
    ax.axhline(0, color="#64717c", lw=1)
    ax.set(
        xlabel="Matched independent deal",
        ylabel="Assisted - rules net chips/game",
        title=data["opening"].split(". This")[0],
    )
    ax.set_title(
        f"Exploratory paired effect: {data['paired']['mean']:+.2f}; "
        f"95% CI {data['paired']['ci'][0]:+.2f} to {data['paired']['ci'][1]:+.2f}"
    )
    save("paired", fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, pop in zip(axes, ["naive", "informed"], strict=True):
        rows = [
            data["conditions"][c]["populations"][pop]["agents"][w]
            for w in ["luna", "fundamentalist"]
            for c in PALETTE
        ]
        for i, q in enumerate(rows):
            positive = negative = 0
            for name, color in [
                ("trading", "#d36148"),
                ("card", "#145fd1"),
                ("majority", "#087e82"),
            ]:
                value = q[name]
                ax.bar(
                    i,
                    value,
                    bottom=positive if value >= 0 else negative,
                    color=color,
                    label=name if i == 0 else None,
                )
                if value >= 0:
                    positive += value
                else:
                    negative += value
            ax.bar(
                i,
                -50,
                bottom=negative,
                color="#8b98a4",
                alpha=0.55,
                label="ante" if i == 0 else None,
            )
        ax.set_xticks(
            range(4), ["Luna\nrules", "Luna\nassisted", "Anchor\nrules", "Anchor\nassisted"]
        )
        ax.set_title(pop.title())
        ax.set_ylabel("Chips/game · positive and negative components")
        ax.legend(fontsize=9, frameon=False)
    fig.tight_layout()
    save("decomposition", fig)

    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(
        list(PALETTE),
        [data["conditions"][c]["brier"] for c in PALETTE],
        color=list(PALETTE.values()),
    )
    ax.axhline(0.75, color="#64717c", ls="--", label="Uniform belief: 0.75")
    ax.set_ylabel("Goal Brier · lower is better")
    ax.legend(frameon=False)
    save("belief", fig)

    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.barh(
        ["Historical Qwen (different pilot)", "Luna rules", "Luna assisted"],
        [0.9132, data["conditions"]["rules"]["valid"], data["conditions"]["assisted"]["valid"]],
        color=["#8b98a4", *PALETTE.values()],
    )
    ax.axvline(0.95, color="#64717c", ls="--", label="95% gate")
    ax.set(xlim=(0.8, 1.01), xlabel="Usable / all calls")
    ax.legend(frameon=False)
    save("reliability", fig)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    for c, color in PALETTE.items():
        rows = data["conditions"][c]["call_data"]
        ax.scatter(
            [r["output"] for r in rows],
            [r["latency"] / 1000 for r in rows],
            s=10,
            alpha=0.35,
            color=color,
            label=c,
        )
    ax.set(xlabel="Billed output tokens/call, including reasoning", ylabel="Wall latency · seconds")
    ax.legend(frameon=False)
    save("calls", fig)

    if "decision_costs" in data:
        evidence = data["decision_costs"]["rows"]
        selected_costs = [
            row for row in evidence if row["cohort"] == "historical failed protocol"
        ] or evidence[:2]
        positions = np.arange(len(selected_costs))
        fig, ax = plt.subplots(figsize=(10, 4.2))
        ax.barh(
            positions - 0.17,
            [row["usd_per_call"] for row in selected_costs],
            height=0.32,
            color="#145fd1",
            label="All spend / recorded calls",
        )
        ax.barh(
            positions + 0.17,
            [row["usd_per_usable"] or 0 for row in selected_costs],
            height=0.32,
            color="#d36148",
            label="All spend / usable answers",
        )
        ax.set_yticks(positions, [row["label"] for row in selected_costs])
        ax.invert_yaxis()
        ax.set(
            xlabel="USD per decision unit; failed charges remain in both numerators",
            title="A cheap call can buy an expensive usable answer",
        )
        ax.legend(loc="lower right", fontsize=9)
        fig.text(
            0.12,
            -0.02,
            "Historical unverified provenance. Different settings; not a causal intervention.",
            fontsize=9,
        )
        save("decision-cost", fig)

    if "campaign" in data:
        prior = data["campaign"]["prior_rules"]
        fig, ax = plt.subplots(figsize=(10, 3.2))
        ax.barh([0], [prior["completed_games"]], color="#145fd1", label="Complete games")
        ax.barh(
            [0],
            [prior["void_games"]],
            left=[prior["completed_games"]],
            color="#d36148",
            label="Voided after interruption",
        )
        ax.barh([0], [1], left=[79], color="#dde2e5", label="Not started")
        ax.set(xlim=(0, 80), yticks=[], xlabel="Original rules-only attempt: planned games")
        ax.set_title("77 complete / 2 void / 1 not started — failed attempt retained")
        ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, -0.65), ncol=3)
        save("operations", fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    for i, suit in enumerate(SUITS):
        trades = [t for t in data["replay"]["trades"] if t["suit"] == i]
        ax.plot(
            [t["time"] / 1000 for t in trades],
            [t["price"] for t in trades],
            ".-",
            label=suit.value + (" (pays)" if i == data["replay"]["goal"] else ""),
            alpha=0.8,
        )
    ax.set(
        xlabel="Logical time · seconds",
        ylabel="Printed price · chips",
        title="Mechanically selected game: " + data["replay"]["id"],
    )
    ax.legend(frameon=False)
    save("replay", fig)

    fig, ax = plt.subplots(figsize=(10, 3.8))
    rates = [("Sol", 2, 10), ("Opus", 4, 20), ("Gemini", 2, 12)]
    costs = [9744 * (2500 * i + 1000 * o) / 1e6 for _, i, o in rates]
    ax.barh([r[0] for r in rates], costs, color=["#145fd1", "#087e82", "#d36148"])
    ax.set(
        xlabel="Scenario USD · 2,500 input / 1,000 output tokens per call",
        title=f"Production scenario incl. preflight: ${sum(costs):.2f} before headroom",
    )
    save("budget", fig)

    fig = plt.figure(figsize=(12, 6.75), facecolor="#132638")
    fig.text(0.07, 0.88, "FIGGIEBENCH / FIELD NOTES", fontsize=15, color="#e9b967", weight="bold")
    fig.text(
        0.07,
        0.54,
        "Knowing the price\nis only half the trade.",
        fontsize=42,
        color="white",
        family="DejaVu Serif",
        linespacing=1.2,
    )
    fig.text(
        0.07,
        0.23,
        "One model. Hidden decks. Paired decisions.\nA ten-deal diagnostic, not a model ranking.",
        fontsize=19,
        color="#b9cbd9",
        linespacing=1.5,
    )
    fig.text(0.07, 0.08, "Chrystian Schutz · October 2026", fontsize=13, color="#b9cbd9")
    fig.savefig(assets / "og-card.png", dpi=100, facecolor="#132638")
    plt.close(fig)


def write_markdown(data: dict[str, Any], directory: Path) -> None:
    """Provide an editorial draft with chart values and figure references."""
    r, a = data["conditions"]["rules"], data["conditions"]["assisted"]
    rows = []
    for pop in ["naive", "informed"]:
        for c in ["rules", "assisted"]:
            q = data["conditions"][c]["populations"][pop]["agents"]["luna"]
            rows.append(
                f"| {pop} | {c} | {q['mean']:+.2f} | [{q['ci'][0]:+.2f}, {q['ci'][1]:+.2f}] | 10 |"
            )
    text = f"""---
title: "Knowing the price is only half the trade."
excerpt: "Private information, execution and the cost of counting an AI market correctly."
publishDate: "2026-10-03"
author: "Chrystian Schutz"
category: "AI & Software"
tags: ["llm-evaluation", "figgie", "markets", "research"]
image: "assets/og-card.png"
imageAlt: "Knowing the price is only half the trade: FiggieBench field notes"
draft: true
---

# Knowing the price is only half the trade.

*{data["opening"]}*

The [standalone interactive edition](figgiebench.html) contains
{12 if "decision_costs" in data else 11} visualizations,
editable private-hand inference and a production budget calculator. This draft is
an exploratory field report, ready for editorial development rather than publication
as a ranking. All measured numbers below are generated from the named run artifacts.

## Forty games can be two observations

The September pilot said 40 games. It reused two deal seeds across five opponent
populations and four seat rotations. These are useful controls, but they are not
forty independent decks. Treating the ten population blocks as independent hid
correlation shared through the cards.

![Historical games, blocks and independent deals](assets/sample.png)

The new bootstrap resamples entire deal-seed clusters. Pairwise matching happens
within population first. One seed cannot estimate an interval; two seeds remain
exploratory after the correction. The dirty historical tree and missing raw responses
cannot be repaired retroactively. I preserve them as diagnostics.

## What does a hand actually tell you?

Figgie has a 40-card deck with suit counts 12, 10, 10 and 8 in an unknown arrangement.
The other suit of the 12-card suit's colour pays. Seeing six clubs can therefore be
evidence for spades. There are only twelve legal decks, so the exact private-hand
posterior is practical to compute rather than guess.

![Exact posterior: one spade, six clubs, two hearts, one diamond](assets/posterior.png)

The interactive edition lets the reader edit that hand. Trading reveals selected
cards, not a uniform sample: conditioning on strategic flow using the same likelihood
is an approximation. The majority bonus also makes values inventory-dependent.

## Same cards, different help

I tested `openai/gpt-6-luna` through OpenRouter's OpenAI family. Rules-only Luna
receives the rules; assisted Luna receives strategy guidance and computed values.
Both use medium reasoning, JSON-schema output, no semantic repair retries, and
identical final deals in two opponent populations with all four seat rotations.

This changes a package of help. Without a strategy-only control, the difference
cannot be assigned to arithmetic alone. The samples are ten independent final deals,
40 population/rotation blocks across both conditions and 160 final games. A separate
preflight for each condition adds 48 games on disjoint seeds.

| Opponents | Luna condition | Mean net chips/game | 95% deal CI | Independent deals |
|---|---|---:|---|---:|
{chr(10).join(rows)}

![Profit by condition and opponent population](assets/profit.png)

Naive table: Luna, fundamentalist, seller, noise. Informed table: Luna,
fundamentalist, spread, bottom-feeder. Compare within a table; pooling different
opponents is not a model ranking. A marginal interval is not a test of a difference.

![Matched assisted-minus-rules differences by independent deal](assets/paired.png)

Assisted minus rules, averaged across rotations and both populations:
**{data["paired"]["mean"]:+.2f} chips/game**, with an exploratory 95% interval
**[{data["paired"]["ci"][0]:+.2f}, {data["paired"]["ci"][1]:+.2f}]**.
Paired cards do not eliminate model generation noise. This exploratory contrast is
not adjusted for other hypotheses in the article. It deserves a larger fixed study.

## A good trade can look like a bad trade

Each goal card pays ten chips; the remaining pot is a 100- or 120-chip majority
bonus. Overpaying for a card can be rational when it changes the chance of winning
that bonus. Selling valuable inventory can improve market cash flow while harming
settlement. So I report cash flow, card payout, majority share and the 50-chip ante.

![Decomposition of profit into cash flow and settlement](assets/decomposition.png)

The quote/trade edge metrics use a hand-only marginal-value reference, not an oracle.
In assisted Luna's {a["games"]} games, market cash flow averaged
**{a["settlement"]["trading"]:+.2f}** chips, card payout
**{a["settlement"]["card"]:.2f}**, and majority share
**{a["settlement"]["majority"]:.2f}**. After the **50**-chip ante, net profit was
**{a["settlement"]["profit"]:+.2f}**. Negative cash flow here buys inventory;
it is not a realized trading loss.
The next research question is whether a model knows a price, accepts the right
liquidity and manages the majority position. One net-profit column cannot answer it.

## Believing, answering, acting

Rules-only Brier: **{r["brier"]:.4f}** across {r["predictions"]} predictions;
assisted: **{a["brier"]:.4f}** across {a["predictions"]}. Uniform four-suit belief is
0.75. Predictions within a deal are dependent and these bars have no intervals.

![Goal-suit belief Brier scores](assets/belief.png)

Rules-only usable calls: **{100 * r["valid"]:.2f}%** of {r["calls"]}; assisted:
**{100 * a["valid"]:.2f}%** of {a["calls"]}. Historical Qwen's 91.32% belongs to a
different dirty pilot, so it is a reliability lesson rather than a matched comparison.
Illegal-action rates: {100 * r["illegal_action_rate"]:.2f}% / {100 * a["illegal_action_rate"]:.2f}%.

![All-call reliability with the 95% gate](assets/reliability.png)

Both conditions retain every raw request/response before parsing, with provider IDs,
token usage and billed cost. Uncertain admissions block paid resume until billing is
reconciled. A passed gate validates a sample, not future availability.

## What did a decision cost?

Final rules cost **${r["cost"]:.6f}**, assisted **${a["cost"]:.6f}**. Preflights cost
${r["preflight_cost"]:.6f} and ${a["preflight_cost"]:.6f}. The total measured API spend
for these two selected, complete conditions is **${data["total_cost"]:.6f}**,
separate from simulated chips. The campaign accounting below also retains the failed
attempt and the final integration test.
P95 wall latency: {r["p95"] / 1000:.2f}s / {a["p95"] / 1000:.2f}s.

![Every final call's output tokens and wall latency](assets/calls.png)

### Price the answer, not just the token

For the 48-decision market used in the complete Luna study and routed historical
pilot, one model seat makes **12 calls per game**. Three LLM seats therefore require
36 paid calls in that game. The engine, deterministic bots and chip settlement
add no model bill. Four rotations make four games, not one independent deal.

{decision_cost_markdown(data)}

**Per call** is all recorded spend divided by all calls, including failures.
**Per usable answer** is that same spend divided by usable answers; it includes
money spent on failures, rather than averaging only the successful calls.
Usable means a parsed response, not a profitable trade or an accepted market action.
**Per game** above is a standardized 12-call **single-model seat**. The old
failed protocol had eight calls per seat-game, so its game column is a 12-call
equivalent, not the price actually observed for its shorter games. One hundred
games are 25 independent deals with four rotations, not 100 independent deals.
Preflight is excluded, and legacy recorded charges are not reconciled provider-ledger totals.
The 100-game column extrapolates the observed mean; it is not a measured 100-game invoice.
Qwen 3.8 from the later routed pilot has four calls with unknown charges and is
excluded from these complete-cost means; its reliability failures remain reported.

![Call versus usable-answer cost in the historical failed protocol](assets/decision-cost.png)

{cost_failure_note(data)}

The hypothesis is that **a lower token price can produce a higher cost per useful
decision** when it buys much longer reasoning or many failed answers. These data
do not establish that cheap models cost more than Sol or Opus in this game: those
frontier runs have not been collected. Together's old DeepSeek route reported zero
reasoning tokens; do not transfer its charge to V4.1 or another route.
Hiding reasoning does not remove its charge, and a small output cap can consume
the entire allowance before the final JSON is written. See
[OpenRouter reasoning and billing](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens).

Medium reasoning is an explicit experimental choice. Reported reasoning tokens are
telemetry, not an internal transcript. Real thinking time does not advance this
market's logical clock; a simulated latency intervention would be a separate study.

## The failure that a successful sample can hide

The original rules-only attempt stopped at 79 of 80 recorded games: **77 complete,
two void, one not started**. Two transport timeouts had no recoverable per-call bill.
The durable journal preserved 942 admissions and blocked paid resume. Known charges,
including its preflight: **${data["campaign"]["prior_rules"]["known_cost"]:.6f}**.

![The incomplete attempt is retained in campaign accounting](assets/operations.png)

I repeated the whole rules-only condition from the same clean source and final seeds.
Concurrency changed from two to eight; logical market timing and model settings stayed
fixed. This is an operational replication after interruption, not selection on profit.
It is not a prespecified second replicate, and I do not average selected completed
blocks from the first attempt into the treatment contrast.
The conditions also ran at different wall times and concurrency. Their observed cost
and latency differences can reflect load, routing and caching; they cannot be assigned
to assistance alone. Reported output/reasoning counts are still useful diagnostics.

The final adapter/accounting integration test used clean commit
`{data["campaign"]["hardened_smoke"]["commit"]}`, separate seeds, 12 games and 144 calls.
Its quality gate passed: **{data["campaign"]["hardened_smoke"]["valid"] * 100:.2f}%** usable.
Confirmed recorded campaign charges: **${data["campaign"]["known_total_cost"]:.6f}**.
The two unresolved individual timeout charges remain unknown; they are not
invented or redistributed among the calls.

## Watch one recorded market

The replay is the first complete rules-only game in sorted game-ID order:
`{data["replay"]["id"]}`. I selected it mechanically, before interpreting its P&L.
The paying suit is revealed to the reader, not to the agent. The interactive slider
reveals successive prints; executable replay verifies the full final balances.

![Trade tape from a mechanically selected game](assets/replay.png)

## What would a real study cost?

The October 4 planning ceiling is **$50**. The initial study is now a multi-model
comparison with shared deals against fixed bots, not the 200-deal frontier scenario
below. Candidate additions and sample size depend on preflight cost and usability;
see [the current cost plan](../cost-plan.md). The following calculator is retained
as an illustrative larger-study scenario, not the allocation to spend now.

The prepared expensive profile uses GPT-6 Sol, Claude Opus 5.5 and Gemini 3.1 Pro
Preview through OpenRouter with a common Bayesian anchor. It proposes 200 deals,
800 final games and 28,800 final calls, plus a 432-call preflight. No expensive calls
were made for this draft. Roughly 50 deals with the final lineup should first estimate
variance, token usage and cost; 200 is a candidate sample, not automatic sufficiency.

![Illustrative high-end production cost scenario](assets/budget.png)

At 2,500 input and 1,000 output tokens/call, standard checked rates imply **$604.13**
including preflight, before headroom. At 2,500 input / 3,000 output, **$1,422.62**.
These are scenarios, not forecasts: expensive models can use very different reasoning
budgets. The interactive calculator exposes the assumptions. Route premiums,
retries and long-context overrides require live checks and an explicit allowance.

## Connections worth testing

[The Price of Thought](https://arxiv.org/abs/2609.30705), submitted in September 2026,
reports no reliable portfolio-return gain from greater reasoning effort across its
tested families. Its stock-market task differs from Figgie; the useful next question
here is a separately controlled reasoning-effort intervention with cost included.

[From Knowing to Doing](https://arxiv.org/abs/2605.28359) controls historical-market
memory and decomposes returns. Generated hidden decks avoid that specific historical
price leakage; they do not prevent models knowing the game's rules or prior strategies.

[DiSilvio, Luo and Ozerov](https://arxiv.org/abs/2110.00879) studied Figgie agents in
2021, including fundamentalists, bottom-feeders and chartist feedback loops. That
provides controls and hypotheses; it does not validate this implementation or ranking.

## Evidence and limits

Clean commit `{data["commit"]}`, prompt {data["prompt_version"]}.
Analysis used commit `{data["analysis_commit"]}`; the exported data also records source
and dependency fingerprints separately from the implementation that generated the games.
{data["gate_summary"]} Each final condition has ten deal seeds, not eighty independent
games. Chips are not dollars; this is not a real investment task. Baseline flow
inference and indivisible tie-chip allocation are documented approximations/deviations.

Sources: [official Figgie rules](https://www.figgie.com/how-to-play),
[OpenRouter structured outputs](https://openrouter.ai/docs/guides/features/structured-outputs),
the papers linked above. Chart data: [data.json](data.json).
Study overview: [RESEARCH.md](../../RESEARCH.md).

The interesting question is which information changed which decisions, against which
opponents, and how confidently we know it. The final study has to earn its headline.
"""
    (directory / "figgiebench.md").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rules", type=Path, nargs="?")
    parser.add_argument("assisted", type=Path, nargs="?")
    parser.add_argument(
        "--from-data", type=Path, help="Render checked-in curated data; no raw logs/API."
    )
    private = ROOT / "results" / "_quality-20261003"
    parser.add_argument("--prior-rules", type=Path, default=private / "luna-rules")
    parser.add_argument("--smoke", type=Path, default=private / "luna-deadline-smoke")
    parser.add_argument("--ledger", type=Path, help="Deprecated compatibility option; unused.")
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / "blog")
    parser.add_argument(
        "--cost-history",
        type=Path,
        help="Add audited legacy decision-cost aggregates from a local results root; no API calls.",
    )
    args = parser.parse_args()
    if args.from_data is not None:
        data = json.loads(args.from_data.read_text(encoding="utf-8"))
    else:
        if args.rules is None or args.assisted is None:
            parser.error("provide both run directories, or --from-data")
        data = collect(args.rules, args.assisted)
        data["campaign"] = campaign_evidence(args.prior_rules, args.smoke)
        data["campaign"]["known_total_cost"] = (
            data["total_cost"]
            + data["campaign"]["prior_rules"]["known_cost"]
            + data["campaign"]["hardened_smoke"]["cost"]
            + data["campaign"]["earlier_integration"]["cost"]
        )
    if args.cost_history is not None or "decision_costs" not in data:
        history = args.cost_history
        if args.from_data is None and history is None:
            history = ROOT / "results"
        data["decision_costs"] = decision_cost_evidence(data, history)
    data["report_generator_sha256"] = hashlib.sha256(
        Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()
    data["report_template_sha256"] = hashlib.sha256(
        (ROOT / "docs" / "blog" / "template.html").read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "data.json").write_text(encoded + "\n", encoding="utf-8")
    html = (ROOT / "docs" / "blog" / "template.html").read_text(encoding="utf-8")
    html = html.replace("__DATA__", encoded.replace("</", "<\\/"))
    html = html.replace("__OPENING__", data["opening"])
    html = html.replace("__DECISION_COSTS__", decision_cost_html(data))
    html = html.replace("__COST_FINDING__", escape(cost_failure_note(data)))
    settlement = data["conditions"]["assisted"]["settlement"]
    html = html.replace(
        "__SETTLEMENT__",
        f"Across assisted Luna's {data['conditions']['assisted']['games']} games: "
        f"<strong>{settlement['trading']:+.2f}</strong> chips in market cash flow, "
        f"<strong>{settlement['card']:.2f}</strong> from goal cards, and "
        f"<strong>{settlement['majority']:.2f}</strong> in majority settlement. "
        f"Subtract the 50-chip ante: <strong>{settlement['profit']:+.2f}</strong> net. "
        "The cash outflow bought inventory; it is not a realized trading loss.",
    )
    for element, name in [
        ("sample", "sample"),
        ("posterior", "posterior"),
        ("profit", "profit"),
        ("paired", "paired"),
        ("decomp", "decomposition"),
        ("belief", "belief"),
        ("reliability", "reliability"),
        ("calls", "calls"),
        ("costunits", "decision-cost"),
        ("operations", "operations"),
        ("replay", "replay"),
        ("budget", "budget"),
    ]:
        html = html.replace(
            f'<div class="chart" id="{element}-chart"></div>',
            f'<div class="chart" id="{element}-chart"><img src="assets/{name}.png" '
            f'alt="{name.title()} chart; interactive version requires JavaScript" '
            'style="width:100%;height:auto"></div>',
        )
    (args.output / "figgiebench.html").write_text(html, encoding="utf-8")
    export_figures(data, args.output / "assets")
    write_markdown(data, args.output)
    print(f"Built {args.output}: 12 figures, static SVG/PNG, Markdown and curated data.")


if __name__ == "__main__":
    main()
