"""Render an audited Sol bridge without promoting qualification into a ranking."""

import argparse
import html
import json
from pathlib import Path

from scripts.build_assisted_report import LABELS, collect, figure, figures


def build(root: Path, final: Path, output: Path) -> None:
    data = collect(root, final)
    if not data["quality_passed"] or not data["audit"] or not data["summary"]:
        raise ValueError("Public bridge results require completed quality and full replay audit")
    if set(data["names"]) != {"sol", "luna", "muse"}:
        raise ValueError("This report requires the registered Sol/Luna/Muse bridge")
    if not data["ratings"]:
        raise ValueError("Compute checked bridge ratings before exporting")
    output.mkdir(parents=True, exist_ok=True)
    assets = output / "assets"
    assets.mkdir(exist_ok=True)
    figures(data, assets)
    encoded = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    (output / "data.json").write_text(encoded + "\n", encoding="utf-8")
    bills = [m for e in data["experiments"] if e["is_final"] for m in e["models"]]
    stage = data["known_call_cost_usd"]
    final_bill = sum(m["known_cost_usd"] for m in bills)
    profit_rows = sorted(
        data["summary"]["agents"], key=lambda row: row["paired_profit"]["point"], reverse=True
    )
    profit = "".join(
        f"<tr><td>{html.escape(LABELS[row['agent_id']])}</td>"
        f"<td>{row['paired_profit']['point']:+.2f}</td>"
        f"<td>[{row['paired_profit']['low']:+.2f}, {row['paired_profit']['high']:+.2f}]</td>"
        f"<td>{row['games']}</td></tr>"
        for row in profit_rows
    )
    costs = "".join(
        f"<tr><td>{html.escape(m['label'])}</td><td>${m['usd_per_call']:.6f}</td>"
        f"<td>${m['usd_per_game']:.6f}</td><td>${m['usd_per_game'] * 100:.4f}</td></tr>"
        for m in bills
    )
    sol = next(m for m in bills if m["agent_id"] == "sol")
    comparisons = [p for p in data["summary"]["pairwise"] if "sol" in (p["left"], p["right"])]
    direct = "".join(
        f"<li>{html.escape(LABELS[p['left']])} minus {html.escape(LABELS[p['right']])}: "
        f"{p['point']:+.2f} chips/game, 95% deal interval "
        f"[{p['low']:+.2f}, {p['high']:+.2f}].</li>"
        for p in comparisons
    )
    rating_count = len(data["ratings"]["ratings"])
    joint = len(data["ratings"].get("config_hashes", [])) > 1
    rating_note = (
        f"The connected fit contains {rating_count} agents across both final phases, "
        f"with {data['ratings']['independent_deals']} independent deal seeds. "
        "Luna, Muse and the bot retain identical treatments and connect the phases. "
        if joint
        else "These ratings describe this bridge alone. "
    )
    design = data["design"]
    usable = sum(m["usable"] for m in bills)
    calls = sum(m["calls"] for m in bills)
    style = Path("docs/blog/template.html").read_text(encoding="utf-8").split("<style>")[1]
    style = style.split("</style>")[0]
    sections = {
        "styles": str(style),
        "table_games": str(design["table_games"]),
        "independent_deals": str(design["independent_deals"]),
        "stage_cost": format(stage, ".4f"),
        "seat_games": str(design["seat_games_per_model"]),
        "profit_plot": str(
            figure(
                "assisted-profit",
                "Primary outcome: mean chip profit in the new bridge, "
                "with 95% whole-deal bootstrap intervals.",
            )
        ),
        "profit_rows": str(profit),
        "direct_comparisons": str(direct),
        "final_cost": format(final_bill, ".6f"),
        "qualification_cost": format(stage - final_bill, ".6f"),
        "cost_rows": str(costs),
        "cost_plot": str(
            figure(
                "assisted-cost",
                "Final charges per completed model game; includes failed and replayed "
                "final attempts. Qualifications are accounted separately.",
            )
        ),
        "reasoning_tokens": format(sol["mean_reasoning_tokens"], ".0f"),
        "thinking_plot": str(
            figure(
                "assisted-thinking",
                "Reported reasoning and other output tokens per final decision; "
                "not a causal test of reasoning effort.",
            )
        ),
        "rating_note": str(rating_note),
        "ratings_plot": str(
            figure(
                "assisted-ratings",
                "Secondary Bradley-Terry ratings, anchored to the bot at 1000. "
                "Whole-deal bootstrap intervals retain uncertainty.",
            )
        ),
        "pairs_plot": str(
            figure(
                "assisted-pairs",
                "Observed profit-order scores only; n/a means no direct games. "
                "Ties count half, and repeated rotations remain dependent.",
            )
        ),
        "usable": str(usable),
        "calls": str(calls),
        "replayed_games": str(data["audit"]["replayed_games"]),
    }
    article = Path("docs/blog/sol-bridge-template.html").read_text(encoding="utf-8")
    for name, value in sections.items():
        article = article.replace("{{" + name + "}}", value)
    (output / "index.html").write_text(article + "\n", encoding="utf-8")
    markdown = "# Does Sol earn its larger bill?\n\n"
    markdown += (
        f"Completed {design['table_games']} tables / {design['independent_deals']} "
        f"independent deals. Stage cost ${stage:.6f}, including smoke and "
        "qualification, inside $10.\n\n"
    )
    markdown += "| Model | USD/answer | USD/model game | USD/100 games |\n|---|---:|---:|---:|\n"
    for m in bills:
        markdown += (
            f"| {m['label']} | ${m['usd_per_call']:.6f} | ${m['usd_per_game']:.6f} "
            f"| ${m['usd_per_game'] * 100:.4f} |\n"
        )
    markdown += (
        "\nProfit is primary; the connected Elo scale is secondary. Sol has direct "
        "games against Luna, Muse and the bot; its comparisons with other cheap "
        "models are indirect.\n\n"
        "Read [the visual article](index.html) for profit intervals, thinking "
        "volume and the observed comparison graph. "
        "[OpenRouter tiers](https://openrouter.ai/docs/guides/features/service-tiers) "
        "describe the Flex cost/capacity tradeoff.\n"
    )
    (output / "article.md").write_text(markdown, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("final", type=Path)
    parser.add_argument("--output", type=Path, default=Path("docs/blog/sol-bridge"))
    args = parser.parse_args()
    build(args.root, args.final, args.output)
