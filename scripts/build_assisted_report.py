"""Curate closed phases into a public report without exporting private responses."""

import argparse
import hashlib
import html
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import orjson
from matplotlib.figure import Figure

from figgiebench.runner.artifacts import load_call_records, load_game_records, record_status
from figgiebench.runner.config import BenchmarkConfig, load_config
from figgiebench.runner.tournament import BenchmarkRunner

LABELS = {
    "luna": "GPT-6 Luna",
    "sol": "GPT-6 Sol (Flex)",
    "mercury": "Mercury 2.5",
    "muse": "Muse Spark Contributor",
    "deepseek": "DeepSeek V4.1 Flash",
    "glm": "GLM 5.3 Flash",
    "mimo": "MiMo V2.6 Flash",
    "jev": "Jev 1.13",
    "solar": "Solar Decide",
    "mercury_decide": "Mercury Decide (free)",
    "pplx": "Pplx Decider 27B",
    "fundamentalist": "Bayesian bot",
    "spread": "Spread bot",
    "pickoff": "Pickoff bot",
}


def report_config(final: Path) -> BenchmarkConfig:
    """Keep an existing report tied to the experiment's captured configuration."""
    frozen_manifest = final / "manifest.json"
    if frozen_manifest.exists():
        frozen = orjson.loads(frozen_manifest.read_bytes())
        config = BenchmarkConfig.model_validate(frozen["config"])
        if config.config_hash() != frozen["config_hash"]:
            raise ValueError("Final manifest configuration hash does not match its frozen settings")
        return config
    return load_config("configs/production/cheap-league-assisted.yaml")


def collect(root: Path, final: Path, history: Sequence[Path] = ()) -> dict[str, Any]:
    config = report_config(final)
    experiments = []
    seen = set()
    for campaign in (*history, root):
        manifests = [*campaign.glob("*/manifest.json"), *campaign.glob("*/preflight/manifest.json")]
        for path in sorted(manifests):
            if path.resolve() in seen:
                continue
            seen.add(path.resolve())
            manifest = orjson.loads(path.read_bytes())
            if manifest["status"] == "running":
                continue
            specs = {a["id"]: a for a in manifest["config"]["agents"] if a["type"] == "llm"}
            if not specs:
                continue
            records = load_call_records(path.parent)
            is_final = path.parent.resolve() == final.resolve()
            completed_seats = Counter(
                outcome["player_id"]
                for game in load_game_records(path.parent)
                if record_status(game)[0] is None
                for outcome in game["outcomes"]
            )
            models = []
            for agent, spec in specs.items():
                calls = [r for r in records if r["player_id"] == agent]
                if not calls:
                    continue
                known = sum(r["cost_usd"] or 0 for r in calls)
                unknown = sum(r["cost_usd"] is None for r in calls)
                usable = sum(r["call_outcome"] == "ok" for r in calls)
                provider = spec["params"]["provider"]
                games = completed_seats[agent]
                per_game = (
                    known / games
                    if is_final and games and not unknown
                    else known / len(calls) * 12
                    if not is_final and not unknown
                    else None
                )
                models.append(
                    {
                        "agent_id": agent,
                        "label": LABELS.get(agent, agent),
                        "model": provider["model"],
                        "route": provider.get("extra_body", {}).get("provider", {}).get("only", []),
                        "protocol": provider["type"],
                        "track": spec["params"].get("track"),
                        "action_menu": spec["params"].get("action_menu"),
                        "calls": len(calls),
                        "usable": usable,
                        "known_cost_usd": known,
                        "unknown_cost_calls": unknown,
                        "usd_per_call": known / len(calls) if not unknown else None,
                        "usd_per_usable": known / usable if usable and not unknown else None,
                        "completed_seat_games": games,
                        "usd_per_game": per_game,
                        "usd_per_12_calls": known / len(calls) * 12 if not unknown else None,
                        "game_cost_basis": "all phase charges / completed seat games"
                        if is_final
                        else "12-call equivalent",
                        "mean_output_tokens": float(np.mean([r["output_tokens"] for r in calls])),
                        "mean_reasoning_tokens": float(
                            np.mean([r["reasoning_tokens"] for r in calls])
                        ),
                        "p95_seconds": float(
                            np.quantile(
                                [
                                    r["wall_latency_ms"] / 1000
                                    for r in calls
                                    if r["wall_latency_ms"] is not None
                                ],
                                0.95,
                            )
                        )
                        if any(r["wall_latency_ms"] is not None for r in calls)
                        else None,
                        "outcomes": dict(Counter(r["call_outcome"] for r in calls)),
                    }
                )
            experiments.append(
                {
                    "name": manifest["config"]["name"],
                    "id": path.parent.parent.name + "/" + path.parent.name,
                    "is_final": is_final,
                    "status": manifest["status"],
                    "source_commit": manifest["git_sha"],
                    "git_dirty": manifest["git_dirty"],
                    "config_hash": manifest["config_hash"],
                    "journal_sha256": hashlib.sha256(
                        (path.parent / "calls.jsonl").read_bytes()
                    ).hexdigest(),
                    "completed_games": manifest["completed_games"],
                    "void_games": manifest.get("void_games", 0),
                    "call_reservation_usd": manifest["budget"]["limits"]["max_call_cost_usd"],
                    "models": models,
                }
            )
    plans = BenchmarkRunner(config).plan()
    names = [a.id for a in config.agents if a.type == "llm"]
    coverage = [
        [len({p.deal_seed for p in plans if {left, right} <= set(p.seating)}) for right in names]
        for left in names
    ]
    final_manifest = final / "manifest.json"
    quality_path = final / "quality.json"
    quality = orjson.loads(quality_path.read_bytes()) if quality_path.exists() else None
    admitted = bool(
        quality
        and quality["passed"]
        and final_manifest.exists()
        and orjson.loads(final_manifest.read_bytes())["status"] == "completed"
    )
    data = {
        "names": names,
        "coverage": coverage,
        "coverage_is_planned": not admitted,
        "experiments": experiments,
        "quality_passed": admitted,
        "quality": quality,
        "known_call_cost_usd": sum(m["known_cost_usd"] for e in experiments for m in e["models"]),
        "unknown_cost_calls": sum(
            m["unknown_cost_calls"] for e in experiments for m in e["models"]
        ),
        "unknown_cost_reserved_usd": sum(
            m["unknown_cost_calls"] * e["call_reservation_usd"]
            for e in experiments
            for m in e["models"]
        ),
        "design": {
            "models": len(names),
            "independent_deals": config.deals,
            "table_games": config.total_games,
            "seat_games_per_model": config.deals * 4,
            "final_calls": sum(sum(a in names for a in p.seating) * 12 for p in plans),
        },
        "source_config_hash": config.config_hash(),
        "partitions": [
            {"name": p.name, "models": p.agents, "deal_indices": p.deal_indices}
            for p in config.populations
        ],
        "allowance_usd": 10,
        "primary_metric": "seat-rotated mean chip profit; Elo-scale ratings secondary",
    }
    for file, name in [("summary.json", "summary"), ("ratings.json", "ratings")]:
        path = final / file
        data[name] = orjson.loads(path.read_bytes()) if admitted and path.exists() else None
    projection = final / "cost-projection.json"
    data["cost_projection"] = orjson.loads(projection.read_bytes()) if projection.exists() else None
    audit_path = final / "replay-audit.json"
    data["audit"] = None
    if admitted and audit_path.exists():
        audit = orjson.loads(audit_path.read_bytes())
        for file, key in [
            ("manifest.json", "manifest_sha256"),
            ("games.jsonl", "games_sha256"),
            ("calls.jsonl", "journal_sha256"),
        ]:
            if audit[key] != hashlib.sha256((final / file).read_bytes()).hexdigest():
                raise ValueError(f"Replay audit is stale: {file}")
        if audit["passed"] is not True or audit["replayed_games"] != config.total_games:
            raise ValueError("Replay audit does not cover the full registered final schedule")
        data["audit"] = {
            key: audit[key]
            for key in (
                "replayed_games",
                "zero_sum_games",
                "independent_deals",
                "completed_seat_games",
                "manifest_sha256",
                "games_sha256",
                "journal_sha256",
            )
        }
    return data


def save_figure(fig: Figure, assets: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(assets / f"{name}.svg")
    fig.savefig(assets / f"{name}.png", dpi=180)
    plt.close(fig)
    path = assets / f"{name}.svg"
    path.write_text(
        "\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()) + "\n",
        encoding="utf-8",
    )


def figures(data: dict[str, Any], assets: Path) -> None:  # noqa: PLR0915 - shared plot styling
    plt.rcParams.update(
        {
            "figure.facecolor": "#0d1628",
            "axes.facecolor": "#0d1628",
            "text.color": "#f1f5fa",
            "axes.labelcolor": "#c3d2e7",
            "xtick.color": "#c3d2e7",
            "ytick.color": "#c3d2e7",
            "axes.edgecolor": "#34415a",
            "font.size": 10,
        }
    )
    names = data["names"]
    labels = [LABELS[n] for n in names]
    fig, ax = plt.subplots(figsize=(10, 7))
    matrix = np.array(data["coverage"])
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(names)), labels, rotation=32, ha="right")
    ax.set_yticks(range(len(names)), labels)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                color="white" if i == j else "#14243b",
            )
    ax.set_title(
        ("Completed" if data["quality_passed"] else "Planned") + " shared independent deal seeds",
        pad=16,
    )
    save_figure(fig, assets, "assisted-coverage")
    final_models = [m for e in data["experiments"] if e["is_final"] for m in e["models"]]
    sampled = final_models or [
        m
        for e in data["experiments"]
        for m in e["models"]
        if m["calls"] >= 12 and m["usd_per_game"] is not None
    ]
    fig, ax = plt.subplots(figsize=(10, max(4, len(sampled) * 0.34)))
    sampled = [m for m in sampled if m["usd_per_game"] is not None]
    values = [m["usd_per_game"] for m in sampled]
    ax.barh(range(len(sampled)), values, color="#82baff")
    ax.set_yticks(range(len(sampled)), [f"{m['label']} · n={m['calls']}" for m in sampled])
    ax.invert_yaxis()
    for i, value in enumerate(values):
        ax.text(value, i, f"  ${value:.5f}", va="center")
    ax.set_xlim(0, max(values, default=0.01) * 1.3)
    ax.set_xlabel(
        "USD per completed model seat-game, including any failed attempts"
        if final_models
        else "USD per standardized 12-call model game (diagnostic equivalent)"
    )
    ax.set_title(
        "Measured final game costs" if final_models else "Diagnostic 12-call cost equivalents"
    )
    save_figure(fig, assets, "assisted-cost")
    if not data["summary"]:
        return
    rows = sorted(
        data["summary"]["agents"], key=lambda r: r["paired_profit"]["point"], reverse=True
    )
    labels = [LABELS[r["agent_id"]] for r in rows]
    means = np.array([r["paired_profit"]["point"] for r in rows])
    low = np.array([r["paired_profit"]["low"] for r in rows])
    high = np.array([r["paired_profit"]["high"] for r in rows])
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(len(rows)), means, color=["#6ee7b7" if v >= 0 else "#fb8e80" for v in means])
    ax.hlines(range(len(rows)), low, high, color="#e9effa", linewidth=2)
    ax.scatter(means, range(len(rows)), color="#e9effa", s=15)
    ax.set_yticks(range(len(rows)), labels)
    ax.invert_yaxis()
    ax.axvline(0, color="#c3d2e7", linewidth=0.8)
    ax.set_xlabel("Seat-rotated mean chip profit · 95% deal-cluster interval")
    ax.set_title("Profit is the primary outcome — uncertainty is part of the result")
    save_figure(fig, assets, "assisted-profit")
    if data["ratings"]:
        rows = data["ratings"]["ratings"]
        points = np.array([r["rating"] for r in rows])
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hlines(
            range(len(rows)),
            [r["low"] for r in rows],
            [r["high"] for r in rows],
            color="#82baff",
            linewidth=2,
        )
        ax.scatter(points, range(len(rows)), color="#82baff", s=40)
        ax.set_yticks(range(len(rows)), [LABELS[r["agent_id"]] for r in rows])
        ax.invert_yaxis()
        ax.axvline(1000, color="#c3d2e7", linestyle="--", linewidth=0.8)
        ax.set_xlabel("Elo scale · Bayesian bot anchored at 1,000")
        ax.set_title("Secondary Bradley-Terry ratings · 95% deal-cluster intervals")
        save_figure(fig, assets, "assisted-ratings")
        names = [r["agent_id"] for r in rows]
        matrix = np.full((len(names), len(names)), np.nan)
        np.fill_diagonal(matrix, 0.5)
        for pair in data["ratings"]["coverage"]:
            if pair["score_rate"] is None:
                continue
            i, j = names.index(pair["left"]), names.index(pair["right"])
            matrix[i, j] = pair["score_rate"]
            matrix[j, i] = 1 - pair["score_rate"]
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.imshow(matrix, cmap="RdYlGn", vmin=0, vmax=1)
        ax.set_xticks(range(len(names)), [LABELS[n] for n in names], rotation=32, ha="right")
        ax.set_yticks(range(len(names)), [LABELS[n] for n in names])
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(
                    j,
                    i,
                    "-" if i == j else "n/a" if np.isnan(matrix[i, j]) else f"{matrix[i, j]:.0%}",
                    ha="center",
                    va="center",
                    color="#14243b",
                )
        ax.set_title("Direct profit-order score: row beats column (ties count half)", pad=16)
        save_figure(fig, assets, "assisted-pairs")
    fig, ax = plt.subplots(figsize=(10, 6))
    output = [max(0, m["mean_output_tokens"] - m["mean_reasoning_tokens"]) for m in final_models]
    thinking = [m["mean_reasoning_tokens"] for m in final_models]
    ax.barh(range(len(final_models)), output, color="#82baff", label="Other output")
    ax.barh(
        range(len(final_models)), thinking, left=output, color="#bba3ff", label="Reported reasoning"
    )
    ax.set_yticks(range(len(final_models)), [m["label"] for m in final_models])
    ax.invert_yaxis()
    ax.set_xlabel("Mean reported tokens per call; providers may omit reasoning detail")
    ax.set_title("A cheap token rate can still buy a long thought process")
    ax.legend()
    save_figure(fig, assets, "assisted-thinking")


def money(value: float | None) -> str:
    return "unknown" if value is None else f"${value:.6f}"


def majority_figure(assets: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    positions = np.arange(4)
    ax.bar(positions - 0.17, [80, 80, 20, 20], width=0.34, color="#82baff", label="Before")
    ax.bar(positions + 0.17, [140, 20, 20, 20], width=0.34, color="#6ee7b7", label="After")
    ax.set_xticks(positions, ["A: buyer", "B: seller", "C", "D"])
    ax.set_ylabel("Settlement payout: goal cards plus majority bonus (chips)")
    ax.set_title("Illustration: one goal card moves 60 chips, not just 10")
    ax.legend()
    save_figure(fig, assets, "assisted-majority-example")


def behavior_figures(data: dict[str, Any], assets: Path) -> None:
    if not data["summary"]:
        return
    rows = data["summary"]["agents"]
    positions = np.arange(len(rows))
    labels = [LABELS[r["agent_id"]] for r in rows]
    for name, title, metrics in [
        (
            "assisted-inventory",
            "Inventory at settlement: useful cards and stranded cards",
            [
                ("inventory", "goal_card_share", "Share of the entire goal suit", "#6ee7b7"),
                ("inventory", "dead_inventory", "Mean non-goal cards held", "#fb8e80"),
            ],
        ),
        (
            "assisted-execution",
            "How each agent enters the market",
            [
                ("execution", "quotes_posted", "Mean quotes posted per game", "#82baff"),
                ("execution", "aggressor_share", "Share of own trades initiated", "#bba3ff"),
            ],
        ),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
        for ax, (section, key, caption, color) in zip(axes, metrics, strict=True):
            ax.barh(positions, [r[section][key] for r in rows], color=color)
            ax.set_xlabel(caption)
            ax.set_yticks(positions, labels)
        axes[0].invert_yaxis()
        fig.suptitle(title)
        save_figure(fig, assets, name)
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.hlines(
        positions,
        [r["profit_quantiles"]["p05"] for r in rows],
        [r["profit_quantiles"]["p95"] for r in rows],
        color="#34415a",
        linewidth=5,
        label="Observed 5th-95th percentile",
    )
    ax.hlines(
        positions,
        [r["profit_quantiles"]["p25"] for r in rows],
        [r["profit_quantiles"]["p75"] for r in rows],
        color="#82baff",
        linewidth=8,
        label="Observed 25th-75th percentile",
    )
    ax.scatter([r["median_profit"] for r in rows], positions, color="#6ee7b7", label="Median")
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.axvline(0, color="#c3d2e7", linewidth=0.8)
    ax.set_xlabel("Per-game chip profit; descriptive quantiles, not confidence intervals")
    ax.set_title("A mean result can hide a very uneven game")
    ax.legend(loc="lower right", fontsize=8)
    save_figure(fig, assets, "assisted-distribution")


def mechanism_figures(data: dict[str, Any], assets: Path) -> None:  # noqa: PLR0915 - separate plots
    if not data["summary"]:
        return
    rows = data["summary"]["agents"]
    positions = np.arange(len(rows))
    labels = [LABELS[r["agent_id"]] for r in rows]
    fig, ax = plt.subplots(figsize=(11, 6))
    for offset, (key, caption, color) in enumerate(
        [
            ("trading_pnl", "Market cash flow", "#82baff"),
            ("card_payout", "Card settlement", "#6ee7b7"),
            ("majority_share", "Majority bonus", "#bba3ff"),
        ]
    ):
        ax.barh(
            positions + (offset - 1) * 0.24,
            [r["decomposition"][key] for r in rows],
            height=0.24,
            label=caption,
            color=color,
        )
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.axvline(0, color="#c3d2e7", linewidth=0.8)
    ax.set_xlabel("Mean chips per seat-game; total profit also subtracts the 50-chip ante")
    ax.set_title("Where the profit comes from")
    ax.legend()
    save_figure(fig, assets, "assisted-settlement")
    beliefs = [r for r in rows if r["beliefs"]["brier"] is not None]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(len(beliefs)), [r["beliefs"]["brier"] for r in beliefs], color="#bba3ff")
    ax.set_yticks(
        range(len(beliefs)),
        [f"{LABELS[r['agent_id']]} (n={r['beliefs']['predictions']})" for r in beliefs],
    )
    ax.invert_yaxis()
    ax.axvline(0.75, color="#c3d2e7", linestyle="--", label="Uniform four-suit prediction")
    ax.set_xlabel("Multiclass Brier score; lower is better; repeated predictions are dependent")
    ax.set_title("Stated beliefs and trading profits answer different questions")
    ax.legend()
    save_figure(fig, assets, "assisted-beliefs")
    prices = {
        m["agent_id"]: m["usd_per_game"]
        for e in data["experiments"]
        if e["is_final"]
        for m in e["models"]
    }
    fig, ax = plt.subplots(figsize=(11, 6))
    for row in rows:
        if row["agent_id"] not in prices:
            continue
        price = prices[row["agent_id"]]
        interval = row["paired_profit"]
        ax.vlines(price, interval["low"], interval["high"], color="#82baff", alpha=0.7)
        ax.scatter(price, interval["point"], color="#6ee7b7", s=50)
        ax.annotate(
            LABELS[row["agent_id"]],
            (price, interval["point"]),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=9,
            bbox={"facecolor": "#0d1628", "edgecolor": "none", "pad": 2, "alpha": 0.9},
        )
    ax.set_xscale("symlog", linthresh=0.00001)
    ax.set_xticks([0.002, 0.004, 0.008, 0.016], ["$0.002", "$0.004", "$0.008", "$0.016"])
    ax.axhline(0, color="#c3d2e7", linewidth=0.8)
    ax.set_xlabel("Measured USD per model seat-game; symmetric log scale")
    ax.set_ylabel("Mean chip profit with 95% deal-cluster interval")
    ax.set_title("What a dollar buys in this specific market")
    save_figure(fig, assets, "assisted-value")
    final_cost = sum(
        m["known_cost_usd"] for e in data["experiments"] if e["is_final"] for m in e["models"]
    )
    fig, ax = plt.subplots(figsize=(11, 4))
    amounts = [
        data["known_call_cost_usd"] - final_cost,
        final_cost,
        data["unknown_cost_reserved_usd"],
    ]
    bars = ax.barh(range(3), amounts, color=["#bba3ff", "#6ee7b7", "#e9b967"])
    bars[2].set_hatch("///")
    ax.set_yticks(
        range(3),
        [
            "Known qualifications and failed attempts",
            "Known final league",
            "Unknown-charge reserve",
        ],
    )
    ax.invert_yaxis()
    for index, amount in enumerate(amounts):
        ax.text(amount, index, f"  ${amount:.4f}", va="center")
    ax.set_xlim(0, max(amounts, default=0.01) * 1.28)
    ax.set_xlabel("USD across retained first-stage phases; reserve is not a confirmed charge")
    ax.set_title("The experiment's bill includes the work before the experiment")
    save_figure(fig, assets, "assisted-bill")


def figure(name: str, caption: str) -> str:
    return (
        f'<figure class="panel"><a href="assets/{name}.svg">'
        f'<img src="assets/{name}.svg" alt="{html.escape(caption)}" loading="lazy"></a>'
        f"<figcaption>{html.escape(caption)} "
        f'<a href="assets/{name}.png">Export PNG</a></figcaption></figure>'
    )


def league_findings(data: dict[str, Any]) -> dict[str, str]:
    """Describe the admitted sample without turning point estimates into winners."""
    if not data["quality_passed"] or not data["summary"]:
        return {}
    rows = {r["agent_id"]: r for r in data["summary"]["agents"]}
    bills = {
        m["agent_id"]: m
        for experiment in data["experiments"]
        if experiment["is_final"]
        for m in experiment["models"]
    }
    if not {"muse", "deepseek", "luna", "jev"} <= rows.keys() & bills.keys():
        return {}
    muse, deep, jev = (rows[name] for name in ("muse", "deepseek", "jev"))
    deep_bill, luna_bill = bills["deepseek"], bills["luna"]
    direct = next(
        (
            pair
            for pair in data["summary"]["pairwise"]
            if {pair["left"], pair["right"]} == {"muse", "deepseek"}
        ),
        None,
    )
    direct_note = (
        "Their direct profit-difference interval spans zero, so this sample "
        "does not resolve a winner between them. "
        if direct is not None and direct["low"] <= 0 <= direct["high"]
        else "Read their direct comparison together with its deal-cluster uncertainty. "
    )
    findings = {
        "profit": (
            f"Muse averaged {muse['paired_profit']['point']:+.2f} chips per game; "
            f"DeepSeek averaged {deep['paired_profit']['point']:+.2f}. "
            f"{direct_note}Mean profit and the secondary "
            "Elo scale can order them differently because winning more often and "
            "winning more chips are different objectives."
        ),
        "inventory": (
            f"Jev held {jev['inventory']['goal_card_share']:.1%} of goal cards at "
            f"settlement, versus Muse's {muse['inventory']['goal_card_share']:.1%}, "
            f"yet averaged {jev['paired_profit']['point']:+.2f} chips. "
            f"Its accounting was {jev['decomposition']['trading_pnl']:+.2f} market "
            f"cash flow + {jev['decomposition']['card_payout']:.2f} card payout + "
            f"{jev['decomposition']['majority_share']:.2f} majority bonus, less the "
            "50-chip stake. Accumulating valuable inventory does not by itself "
            "make a profitable policy; the interval still leaves Jev's mean uncertain."
        ),
        "cost": (
            f"DeepSeek cost {deep_bill['usd_per_game'] / luna_bill['usd_per_game']:.2f} "
            "times as much per game as Luna. It reported an average "
            f"{deep_bill['mean_reasoning_tokens']:.0f} reasoning tokens per call, "
            f"against Luna's {luna_bill['mean_reasoning_tokens']:.0f}; total output "
            f"was {deep_bill['mean_output_tokens']:.0f} versus "
            f"{luna_bill['mean_output_tokens']:.0f}. Output volume helps explain "
            "why a cheaper output-token rate need not mean a cheaper game; input "
            "rates and caching also affect the bill. This is observed accounting, "
            "not an experiment isolating the effect of reasoning."
        ),
    }
    if data["ratings"]:
        pairs = {(p["left"], p["right"]): p for p in data["ratings"]["coverage"]}
        edges = [
            pair
            for key in (("luna", "muse"), ("jev", "muse"), ("jev", "luna"))
            if (pair := pairs.get(key)) is not None
        ]
        if len(edges) == 3 and all(p["games"] == 16 and p["deal_seeds"] == 4 for p in edges):
            scores = [edges[0]["score_rate"], 1 - edges[1]["score_rate"], edges[2]["score_rate"]]
            if all(score == 9 / 16 for score in scores):
                findings["pairs"] = (
                    "The direct point scores form a small cycle: Luna over Muse, "
                    "Muse over Jev, and Jev over Luna, each 9/16. Each edge has only "
                    "four independent seeds and different other opponents; this "
                    "is a reason to inspect the match graph, not proof of persistent "
                    "nontransitivity. A single Elo number cannot preserve every "
                    "observed head-to-head ordering."
                )
    return findings


def markdown(data: dict[str, Any], status: str) -> str:
    design = data["design"]
    findings = league_findings(data)
    md = f"# {design['models']} agents, a ten-dollar question\n\nStatus: **{status}**.\n\n"
    md += (
        "Can affordable models make good market decisions, and can we compare them "
        "without mistaking a cheap token rate for a cheap game? Figgie gives each "
        "player a private hand, a public market and a settlement that makes only one "
        "suit valuable. Buying the right cards matters; so does the price paid.\n\n"
        "[Interactive report](assisted-league.html) | [Curated evidence](assisted-data.json) "
        "| [Frozen study design](../assisted-league.md)\n\n"
        f"Known retained charges: **{money(data['known_call_cost_usd'])}**; "
        f"{data['unknown_cost_calls']} unresolved calls reserved at "
        f"{money(data['unknown_cost_reserved_usd'])}. This includes qualifications and "
        "failed attempts, counted once; the first-stage allowance is $10.\n\n"
        "## What plays, and what is being compared?\n\n"
        "Luna, Muse Contributor, DeepSeek V4.1 Flash and GLM 5.3 Flash generate JSON "
        "actions with reasoning enabled. Jev 1.13 and Solar Decide choose through the "
        "native Decisions API from at most 26 legal options. All receive the same "
        "calculator, based on their initial hand and public observations. Hidden "
        "opponent cards never enter it; the menu offers legal moves, not a recommended "
        "action. These are comparisons of models with their scaffolds and frozen "
        "provider routes, including quantization.\n\n"
        "## A ten-chip card can change settlement by sixty\n\n"
        "The most common suit has 12 cards and is worth nothing at settlement. "
        "Its same-color partner is the goal suit. Each goal card pays 10 chips, "
        "but the player with the most also receives the remaining pot. In a "
        "ten-card goal suit, holdings 3/3/2/2 split the 100-chip bonus between "
        "A and B. Moving one goal card from B to A makes the holdings 4/2/2/2: "
        "A gains 10 card chips and 50 bonus chips. This is conditional settlement "
        "arithmetic, not an observed match or a recommended trade price; real "
        "players cannot see all hidden holdings.\n\n"
        "![Illustrative majority-bonus transfer]"
        "(assets/assisted-majority-example.png)\n\n"
        "Mercury chat failed upstream probes; Mercury Decide passed qualification "
        "but free quota blocked launch. MiMo's attempted league stopped on a "
        "thinking-only response despite its full published output allowance. Its "
        "14881 reported output tokens did not exhaust the configured 131072 limit. "
        "Failures remain diagnostic and billed; Solar's replacement was registered "
        "before examining profits and required fresh qualification.\n\n"
        "## Buy comparisons, not duplicate evidence\n\n"
        f"The schedule has {design['independent_deals']} independent final deals, "
        f"{design['table_games']} tables and {design['seat_games_per_model']} "
        "seat games per model. Every complementary three/three split is played with "
        "the same Bayesian bot at both tables. Four rotations give every model every "
        "starting hand; they add no independent deals. Model pairs share four seeds "
        "and 16 games; each model faces the bot on ten seeds.\n\n"
        "![Independent seed coverage](assets/assisted-coverage.png)\n\n"
    )
    final_models = [m for e in data["experiments"] if e["is_final"] for m in e["models"]]
    if data["summary"]:
        md += (
            "## Profit first; rating second\n\n"
            "Mean chip profit is primary. Confidence intervals resample whole deal "
            "seeds across both tables, retaining their dependence. Ten deals support "
            "an exploratory comparison; overlapping intervals and opponent effects "
            "prevent a precise universal leaderboard.\n\n"
            "| Agent | Mean chips | 95% deal interval | Games |\n|---|---:|---:|---:|\n"
        )
        for row in data["summary"]["agents"]:
            interval = row["paired_profit"]
            md += (
                f"| {LABELS[row['agent_id']]} | {interval['point']:+.2f} | "
                f"[{interval['low']:+.2f}, {interval['high']:+.2f}] | {row['games']} |\n"
            )
        md += "\n![Primary profit and uncertainty](assets/assisted-profit.png)\n\n"
        if findings:
            md += findings["profit"] + "\n\n" + findings["inventory"] + "\n\n"
        md += (
            "Trading cash flow alone can mislead: spending on inventory reduces cash, "
            "then settlement and a majority bonus can restore value. Stated beliefs, "
            "inventory, liquidity provision and per-game profit spread describe "
            "different parts of a policy; none alone proves the mechanism.\n\n"
        )
        for name, caption in [
            ("settlement", "Cash flow, card settlement and majority bonus"),
            ("beliefs", "Descriptive belief scores, not independent observations"),
            ("inventory", "Useful and stranded inventory"),
            ("execution", "Quoting and taking existing quotes"),
            ("distribution", "Observed profit quantiles, not confidence intervals"),
        ]:
            md += f"![{caption}](assets/assisted-{name}.png)\n\n"
        if data["ratings"]:
            md += (
                "Elo-scaled Bradley-Terry ratings summarize within-game profit "
                "ordering, with the Bayesian bot anchored at 1000. Direct pair "
                "scores remain visible because opponents can change the ordering; "
                "[Alpha-Rank](https://arxiv.org/abs/1903.01373) studies nontransitive "
                "games. This fitted rating is specific to the observed schedule.\n\n"
                "![Secondary Elo intervals](assets/assisted-ratings.png)\n\n"
                "![Direct pair profit-order scores](assets/assisted-pairs.png)\n\n"
            )
            if findings.get("pairs"):
                md += findings["pairs"] + "\n\n"
    md += (
        "## The bill for a decision; the bill for a game\n\n"
        "A model seat-game contains 12 decisions; a table's bill is the sum of its "
        "model seats, and bots cost no inference. Final game prices divide all "
        "final-phase charges, including failed and replayed attempts, by completed "
        "seat games. Qualification bills are separate; earlier diagnostic prices "
        "are standardized 12-call equivalents. Unknown charges never become zero.\n\n"
    )
    if final_models:
        md += (
            "| Model | USD / call | USD / usable answer | USD / completed game | "
            "USD / 100 games at this mean |\n|---|---:|---:|---:|---:|\n"
        )
        for row in final_models:
            hundred = row["usd_per_game"] * 100 if row["usd_per_game"] is not None else None
            md += (
                f"| {row['label']} | {money(row['usd_per_call'])} | "
                f"{money(row['usd_per_usable'])} | {money(row['usd_per_game'])} | "
                f"{money(hundred)} |\n"
            )
        md += "\n"
        if data["quality_passed"]:
            final_cost = sum(m["known_cost_usd"] for m in final_models)
            md += (
                f"The admitted final league cost **{money(final_cost)}** in total, "
                f"or **{money(final_cost / design['table_games'])} per whole table** "
                "(three model seats). Earlier qualifications and failed attempts "
                f"cost **{money(data['known_call_cost_usd'] - final_cost)}** known, "
                "with unknown-charge reserves listed separately. This preparation "
                "overhead is part of the first-stage invoice, not each model's "
                "final-game price.\n\n"
                "![Known final versus preparation costs and separate reserve]"
                "(assets/assisted-bill.png)\n\n"
            )
    md += (
        "![Measured game prices](assets/assisted-cost.png)\n\n"
        "A lower output-token price can still buy a more expensive decision if the "
        "model produces many more reasoning tokens. Reported zero reasoning tokens "
        "does not prove no internal computation; excluding reasoning text does not "
        "remove its charge. Earlier versions, providers and efforts are separate "
        "treatments, not forecasts for this run or for Sol.\n\n"
    )
    if data["summary"]:
        if findings:
            md += findings["cost"] + "\n\n"
        md += (
            "![Reported output and reasoning tokens](assets/assisted-thinking.png)\n\n"
            "![Measured cost versus profit with uncertainty](assets/assisted-value.png)\n\n"
        )
    if final_models:
        md += (
            f"Stability: {sum(m['usable'] for m in final_models)}/"
            f"{sum(m['calls'] for m in final_models)} final calls were usable, with "
            f"a largest model p95 of {max(m['p95_seconds'] for m in final_models):.1f}s. "
            "Earlier failed probes remain in costs and outside the final ranking.\n\n"
        )
    md += (
        "## The next expensive move is a bridge\n\n"
        "The preregistered Sol bridge uses ten fresh deals and full rotation against "
        "Luna, Muse and the bot: 40 final Sol games, with a disjoint preflight first. "
        "That pilot must measure real cost and quality before any expensive batch. "
        "Sol has not been called and has no measured price or rating here; the "
        "campaign ceiling remains $50. Publish this as an exploratory research alpha "
        "after release CI and a privacy review; a stronger ranking needs independent "
        "extension and a precision justification.\n"
    )
    return md


def report(data: dict[str, Any], output: Path) -> None:  # noqa: PLR0915 - independent sections
    output.mkdir(parents=True, exist_ok=True)
    assets = output / "assets"
    assets.mkdir(exist_ok=True)
    figures(data, assets)
    mechanism_figures(data, assets)
    behavior_figures(data, assets)
    majority_figure(assets)
    text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    (output / "assisted-data.json").write_text(text + "\n", encoding="utf-8")
    design = data["design"]
    status = (
        "Completed exploratory league"
        if data["quality_passed"]
        else "Qualification and preflight diagnostics"
    )
    findings = league_findings(data)
    final_models = [m for e in data["experiments"] if e["is_final"] for m in e["models"]]
    qualification = [
        e for e in data["experiments"] if e["name"] == "typed-decision-qualification-menu-v2"
    ]
    qualification_rows = "".join(
        "<tr>"
        + "".join(
            f"<td>{html.escape(str(v))}</td>"
            for v in (
                m["label"],
                f"{m['usable']}/{m['calls']}",
                money(m["usd_per_call"]),
                money(m["usd_per_game"]),
                f"{m['p95_seconds']:.2f}s",
            )
        )
        + "</tr>"
        for e in qualification
        for m in e["models"]
    )
    cost_rows = "".join(
        "<tr>"
        + "".join(
            f"<td>{html.escape(str(v))}</td>"
            for v in (
                m["label"],
                ", ".join(m["route"]),
                "Final league" if e["is_final"] else e["name"],
                f"{m['usable']}/{m['calls']}",
                money(m["usd_per_call"]),
                money(m["usd_per_usable"]),
                money(m["usd_per_game"]),
            )
        )
        + "</tr>"
        for e in data["experiments"]
        for m in e["models"]
    )
    primary = ""
    if data["summary"]:
        rows = sorted(
            data["summary"]["agents"], key=lambda r: r["paired_profit"]["point"], reverse=True
        )
        cells = "".join(
            "<tr>"
            + "".join(
                f"<td>{html.escape(str(v))}</td>"
                for v in (
                    LABELS[r["agent_id"]],
                    f"{r['paired_profit']['point']:+.2f}",
                    f"[{r['paired_profit']['low']:+.2f}, {r['paired_profit']['high']:+.2f}]",
                    r["games"],
                    f"{r['first_place_rate']:.1%}",
                )
            )
            + "</tr>"
            for r in rows
        )
        primary = "<h2>Profit first. Rating second.</h2>" + figure(
            "assisted-profit",
            "Mean chip profit and 95% intervals resampled by whole deal seeds, across both tables.",
        )
        primary += (
            '<div class="table-wrap"><table><thead><tr><th>Agent</th><th>Mean chips</th>'
            "<th>95% deal interval</th><th>Games</th><th>First place</th></tr></thead>"
            f"<tbody>{cells}</tbody></table></div>"
        )
        if findings:
            primary += f"<p>{html.escape(findings['profit'])}</p>"
        primary += "<h2>Trading cash flow is only one part of the game</h2>"
        if findings:
            primary += f"<p>{html.escape(findings['inventory'])}</p>"
        primary += figure(
            "assisted-settlement",
            "Cash flow, card payout and majority bonus; "
            "cash spent acquiring inventory is not itself realized trading loss.",
        )
        primary += figure(
            "assisted-beliefs",
            "Descriptive checkpoint belief scores; "
            "the uniform reference is 0.75, not an optimal trading policy.",
        )
        primary += figure(
            "assisted-value",
            "Measured cost against primary profit, "
            "with whole-deal uncertainty; no fictitious profit-per-dollar for free calls.",
        )
        primary += "<h2>The shape of a trading policy</h2>"
        primary += figure(
            "assisted-inventory",
            "Settlement inventory is descriptive: holding more goal cards can earn a "
            "bonus, but its acquisition price also matters.",
        )
        primary += figure(
            "assisted-execution",
            "Quotes supply liquidity; aggressor trades take existing quotes. "
            "Activity counts alone do not establish profitability.",
        )
        primary += figure(
            "assisted-distribution",
            "Observed per-game profit quantiles include hand and opponent variation; "
            "they are not uncertainty intervals for the model's mean.",
        )
        if data["ratings"]:
            primary += figure(
                "assisted-ratings", "Secondary Elo scale; free Bayesian bot anchored at 1,000."
            )
            primary += figure(
                "assisted-pairs",
                "Direct pair score depends on the other players at the table. "
                "Four independent deal seeds per model pair; ten against the bot.",
            )
            if findings.get("pairs"):
                primary += f"<p>{html.escape(findings['pairs'])}</p>"
        primary += (
            f"<p>{data['design']['independent_deals']} independent deals give an "
            "exploratory comparison. Overlapping "
            "intervals and opponent effects prevent a precise universal leaderboard.</p>"
        )
    else:
        primary = (
            '<p class="notice">No admitted final ranking is available. A failed preflight '
            "is excluded from ratings; an unplayed Sol has no measured score.</p>"
        )
    if data.get("audit"):
        primary += (
            f"<p>All {data['audit']['replayed_games']} final games were replayed "
            "from stored actions: final cash and cards matched, every settlement "
            "was zero-sum, and the complete schedule matched its frozen plan.</p>"
        )
    stability = ""
    if final_models:
        usable = sum(m["usable"] for m in final_models)
        calls = sum(m["calls"] for m in final_models)
        slowest = max(m["p95_seconds"] for m in final_models)
        stability = (
            f"<p>Stability: {usable}/{calls} final calls were usable; "
            f"the largest model p95 was {slowest:.1f}s. Earlier failed Mercury 2.5 "
            "probes remain in costs and are excluded from the final ranking.</p>"
        )
    else:
        stability = (
            "<p>Stability: all four native decision models returned 96/96 usable answers "
            "after correcting the menu and rounding integration. Mercury 2.5 still timed "
            "out with streaming and JSON-object modes and was removed before final games.</p>"
        )
    thinking = (
        figure(
            "assisted-thinking",
            "Reasoning telemetry can omit internal work; excluding reasoning text "
            "does not remove its charge.",
        )
        if data["summary"]
        else ""
    )
    projection = data["cost_projection"]
    projection_note = (
        f"Measured preflight forecast: {money(projection['expected_final_cost_usd'])} final, "
        f"{money(projection['guarded_total_cost_usd'])} including all qualifications "
        "and a 1.5 safety factor."
        if projection
        else "Final-cost projection awaits an admitted preflight."
    )
    actual_cost_note = ""
    if data["quality_passed"] and final_models:
        final_cost = sum(m["known_cost_usd"] for m in final_models)
        actual_cost_note = (
            f"<p>The admitted league cost <strong>{money(final_cost)}</strong> in "
            f"total: <strong>{money(final_cost / design['table_games'])} per whole "
            "table</strong>, containing three model seats. Preparation and failed "
            f"attempts cost <strong>{money(data['known_call_cost_usd'] - final_cost)}"
            "</strong> known; those are separate from the model game prices below.</p>"
        ) + figure(
            "assisted-bill",
            "Known preparation and final bills; the hatched older unknown-charge "
            "reserve is a spending safeguard, not a confirmed provider invoice.",
        )
    styles = (
        Path("docs/blog/template.html")
        .read_text(encoding="utf-8")
        .split("<style>", 1)[1]
        .split("</style>", 1)[0]
    )
    document = Path("docs/blog/assisted-template.html").read_text(encoding="utf-8")
    fields = {
        "styles": f"{styles}",
        "status": f"{status}",
        "sample_state": "completed" if data["quality_passed"] else "planned",
        "models": f"{design['models']}",
        "seat_games_per_model": f"{design['seat_games_per_model']}",
        "independent_deals": f"{design['independent_deals']}",
        "model_word": {6: "Six", 7: "Seven"}.get(design["models"], str(design["models"])),
        "known_total": f"{money(data['known_call_cost_usd'])}",
        "unknown_cost_calls": f"{data['unknown_cost_calls']}",
        "unknown_reserved": f"{money(data['unknown_cost_reserved_usd'])}",
        "projection_note": f"{projection_note}",
        "qualification_rows": f"{qualification_rows}",
        "stability": f"{stability}",
        "assisted_coverage": figure(
            "assisted-coverage", "Shared independent deal seeds; rotations add no independence."
        ),
        "primary": f"{primary}",
        "assisted_cost": figure(
            "assisted-cost",
            "Final costs include all phase charges divided by completed model games; "
            "diagnostic costs are 12-call equivalents. Zero means a verified charge.",
        ),
        "actual_cost_note": actual_cost_note,
        "cost_rows": f"{cost_rows}",
        "thinking": f"{thinking}",
        "cost_findings": f"<p>{html.escape(findings['cost'])}</p>" if findings else "",
        "evidence_json": f"{text.replace('<', '\\u003c')}",
    }
    for name, value in fields.items():
        document = document.replace("{{" + name + "}}", value)
    (output / "assisted-league.html").write_text(document, encoding="utf-8")
    (output / "assisted-league.md").write_text(markdown(data, status), encoding="utf-8")
    print("Exported", output, status, "known USD", data["known_call_cost_usd"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("final", type=Path)
    parser.add_argument("--history", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, default=Path("docs/blog"))
    args = parser.parse_args()
    report(collect(args.campaign, args.final, args.history), args.output)
