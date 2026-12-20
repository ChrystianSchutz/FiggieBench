"""Rendering an analysis as a readable report.

The report leads with the caveats, not the ranking. A leaderboard without its interval,
its opponent population and its sample size is the thing this benchmark exists to
avoid producing.
"""

from __future__ import annotations

from typing import Any

from figgiebench import BENCHMARK_VERSION
from figgiebench.evaluation.analysis import Analysis

__all__ = ["render_report"]


def render_report(analysis: Analysis, manifest: dict[str, Any] | None = None) -> str:
    """Render a Markdown report for one run."""
    manifest = manifest or {}
    lines: list[str] = []
    name = manifest.get("config", {}).get("name", "unnamed run")

    lines.append(f"# FiggieBench results: {name}")
    lines.append("")
    lines.append(
        f"Benchmark version `{manifest.get('benchmark_version', BENCHMARK_VERSION)}` | "
        f"config `{_short(manifest.get('config_hash'))}` | "
        f"commit `{_short(manifest.get('git_sha'))}`"
    )
    lines.append("")
    lines.append(
        f"{analysis.games} games across {analysis.blocks} rotation blocks and "
        f"{analysis.independent_deals} independent deals and "
        f"{len(analysis.populations)} opponent population(s): "
        f"{', '.join(analysis.populations) or 'n/a'}."
    )
    lines.append("")

    if analysis.warnings:
        lines.append("## Read this first")
        lines.append("")
        lines.extend(f"- {warning}" for warning in analysis.warnings)
        lines.append("")

    lines.extend(_leaderboard_section(analysis))
    lines.extend(_decomposition_section(analysis))
    lines.extend(_beliefs_section(analysis))
    lines.extend(_pricing_section(analysis))
    lines.extend(_pairwise_section(analysis))
    lines.extend(_robustness_section(analysis))
    lines.extend(_market_section(analysis))
    lines.extend(_methodology_section(analysis, manifest))
    return "\n".join(lines).rstrip() + "\n"


def _leaderboard_section(analysis: Analysis) -> list[str]:
    level = int(analysis.confidence_level * 100)
    lines = [
        "## Leaderboard",
        "",
        f"Paired profit per game with a {level}% deal-cluster bootstrap interval. "
        "All population blocks sharing a deal seed are resampled together. "
        "One independent deal cannot estimate an interval (reported as nan).",
        "",
        "| Agent | Kind | Games | Deals | Pops | Paired P&L | CI | Valid/all | Valid/responses | "
        "Goal Brier | Illegal % | $/game |",
        "|---|---|---:|---:|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for summary in analysis.ranking():
        interval = summary.paired_profit
        lines.append(
            f"| {summary.agent_id} | {summary.agent_kind} | {summary.games} | "
            f"{interval.blocks} | "
            f"{len(summary.populations)} | "
            f"{interval.point:+.2f} | [{interval.low:+.2f}, {interval.high:+.2f}] | "
            f"{_percent(summary.valid_call_rate)} | "
            f"{_percent(summary.valid_response_rate)} | "
            f"{_number(summary.calibration.brier)} | "
            f"{100 * summary.illegal_action_rate:.2f} | "
            f"{_cost_per_game(summary)} |"
        )
    lines.append("")
    return lines


def _decomposition_section(analysis: Analysis) -> list[str]:
    lines = [
        "## Where the money came from",
        "",
        "Trading P&L is cash won or lost in the market; the rest is settlement. An agent "
        "living on trading P&L is making markets, one living on the majority share is "
        "betting on the goal suit.",
        "",
        "| Agent | Trading P&L | Card payout | Majority share | Majority win rate |",
        "|---|---:|---:|---:|---:|",
    ]
    for summary in analysis.ranking():
        lines.append(
            f"| {summary.agent_id} | {summary.trading_pnl:+.2f} | {summary.card_payout:.2f} | "
            f"{summary.majority_share:.2f} | {100 * summary.majority_win_rate:.1f}% |"
        )
    lines.append("")
    return lines


def _beliefs_section(analysis: Analysis) -> list[str]:
    scored = [s for s in analysis.ranking() if s.calibration.predictions]
    if not scored:
        return []
    lines = [
        "## Belief quality",
        "",
        "A uniform belief scores 0.75 Brier and 1.386 log loss. Belief regret is the "
        "agent's log loss minus that of the exact posterior computable from its own hand: "
        "positive means it did worse than the arithmetic available to it.",
        "",
        "| Agent | Predictions | Brier | Log loss | Accuracy | ECE | Regret | Time to 75% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for summary in scored:
        report = summary.calibration
        lines.append(
            f"| {summary.agent_id} | {report.predictions} | {_number(report.brier)} | "
            f"{_number(report.log_loss)} | {_percent(report.accuracy)} | "
            f"{_number(report.ece)} | {_number(report.belief_regret)} | "
            f"{_percent(report.time_to_confidence)} |"
        )
    lines.append("")
    return lines


def _pairwise_section(analysis: Analysis) -> list[str]:
    if not analysis.pairwise:
        return []
    lines = [
        "## Pairwise differences",
        "",
        "Paired difference in profit per game over shared rotation blocks, with "
        "Holm-adjusted p-values. Rankings in a zero-sum game need not be transitive, so "
        "the full matrix is published rather than a single score.",
        "",
        "| A | B | A - B | CI | Deals | p (Holm) |",
        "|---|---|---:|---|---:|---:|",
    ]
    for (left, right), interval in sorted(
        analysis.pairwise.items(), key=lambda item: -abs(item[1].point)
    ):
        adjusted = analysis.pairwise_adjusted_p.get((left, right))
        lines.append(
            f"| {left} | {right} | {interval.point:+.2f} | "
            f"[{interval.low:+.2f}, {interval.high:+.2f}] | {interval.blocks} | "
            f"{'n/a' if adjusted is None else f'{adjusted:.4f}'} |"
        )
    lines.append("")
    return lines


def _pricing_section(analysis: Analysis) -> list[str]:
    lines = [
        "## Prices against the private-hand reference",
        "",
        "Positive edge means a bid below, or an ask above, the agent's hand-only marginal "
        "value. It is a diagnostic reference, not an oracle for optimal trading.",
        "",
        "| Agent | Quotes | Mean quote edge | Aggressor trades | Mean trade edge |",
        "|---|---:|---:|---:|---:|",
    ]
    for summary in analysis.ranking():
        metrics = summary.pricing
        lines.append(
            f"| {summary.agent_id} | {metrics.get('quotes_scored', 0)} | "
            f"{_number(metrics.get('mean_quote_edge_chips'))} | "
            f"{metrics.get('trades_scored', 0)} | "
            f"{_number(metrics.get('mean_trade_edge_chips'))} |"
        )
    return [*lines, ""]


def _robustness_section(analysis: Analysis) -> list[str]:
    populations = analysis.populations
    if len(populations) < 2:
        return []
    lines = [
        "## Robustness across opponent populations",
        "",
        "Mean profit per game by population. A ranking that reorders between columns is "
        "a ranking of matchups, not of agents.",
        "",
        "| Agent | " + " | ".join(populations) + " | Worst |",
        "|---" * (len(populations) + 2) + "|",
    ]
    for summary in analysis.ranking():
        cells = [
            f"{summary.by_population[population]:+.2f}"
            if population in summary.by_population
            else "-"
            for population in populations
        ]
        worst = (
            f"{summary.worst_population[1]:+.2f} ({summary.worst_population[0]})"
            if summary.worst_population
            else "-"
        )
        lines.append(f"| {summary.agent_id} | " + " | ".join(cells) + f" | {worst} |")
    lines.append("")
    return lines


def _market_section(analysis: Analysis) -> list[str]:
    market = analysis.market
    return [
        "## Market quality",
        "",
        f"- Trades per game: **{market.trades_per_game:.1f}**",
        f"- Mean printed price: **{_number(market.mean_trade_price)}**",
        f"- Goal-suit price premium, first half: **{_number(market.goal_premium_early)}**",
        f"- Goal-suit price premium, second half: **{_number(market.goal_premium_late)}**",
        "  (a larger late premium is price discovery: the market learning the latent state)",
        f"- Within-suit price volatility: **{_number(market.price_volatility)}**",
        f"- Time-weighted mean spread: **{_number(market.mean_spread)}**",
        f"- Fraction of time two-sided: **{_percent(market.two_sided_fraction)}**",
        f"- Prints above 10x the card payout: **{market.extreme_prints}**",
        "",
    ]


def _methodology_section(analysis: Analysis, manifest: dict[str, Any]) -> list[str]:
    budget = manifest.get("budget", {})
    lines = [
        "## Reproducing this",
        "",
        "```bash",
        "uv sync",
        f"uv run figgiebench run {manifest.get('config', {}).get('name', 'CONFIG')}.yaml",
        "uv run figgiebench analyze RUN_DIR",
        "```",
        "",
        f"- Config hash: `{manifest.get('config_hash', 'n/a')}`",
        f"- Commit: `{manifest.get('git_sha', 'n/a')}`"
        + (" (uncommitted changes present)" if manifest.get("git_dirty") else ""),
        f"- Run status: {manifest.get('status', 'n/a')}",
        f"- Scored games: {analysis.games}"
        + (
            f" ({analysis.excluded.get('void_games', 0)} void and "
            f"{analysis.excluded.get('incomplete_block_games', 0)} in incomplete blocks "
            "excluded)"
            if analysis.excluded.get("void_games") or analysis.excluded.get("incomplete_blocks")
            else ""
        ),
        f"- Planned games: {manifest.get('planned_games', 'n/a')}, "
        f"completed: {manifest.get('completed_games', analysis.games)}",
        f"- Spend: ${budget.get('spent_usd', 0)} over {budget.get('calls', 0)} model calls"
        + (
            f" ({budget['unpriced_calls']} unpriced subscription calls)"
            if budget.get("unpriced_calls")
            else ""
        ),
    ]
    if budget.get("stop_reason"):
        lines.append(f"- **Run stopped early:** {budget['stop_reason']}")
    lines.append("")
    lines.append(
        "Every game in `games.jsonl` replays exactly from its recorded actions: "
        "`uv run figgiebench replay RUN_DIR --game-id GAME`."
    )
    lines.append("")
    return lines


def _short(value: Any, length: int = 12) -> str:  # noqa: ANN401 - manifest values vary
    if not value:
        return "n/a"
    return str(value)[:length]


def _number(value: float | None, digits: int = 3) -> str:
    if value is None or value != value:  # noqa: PLR0124 - NaN check
        return "-"
    return f"{value:.{digits}f}"


def _percent(value: float | None) -> str:
    if value is None or value != value:  # noqa: PLR0124 - NaN check
        return "-"
    return f"{100 * value:.1f}%"


def _cost_per_game(summary: Any) -> str:  # noqa: ANN401 - AgentSummary, avoids a cycle
    if summary.cost_usd is None or not summary.games:
        return "-"
    return f"{summary.cost_usd / summary.games:.5f}"
