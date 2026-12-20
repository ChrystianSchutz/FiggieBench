"""Turning a run directory into results.

The leaderboard statistic is a *paired* profit: for each rotation block, average an
agent's profit over the seats it held, then bootstrap over blocks. That is what seat
rotation was for, and it is the only number here that supports a claim like "model A
beats model B", because it holds the cards fixed.

Everything else exists to stop that one number from being over-read: belief
calibration separates inference from execution, the illegal-action rate separates skill
from an inability to follow the rules, cost per game separates a good agent from an
expensive one, and the per-population breakdown shows whether the ranking survives a
change of opponents.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import orjson
import polars as pl

from figgiebench.engine.cards import Suit
from figgiebench.evaluation.bootstrap import (
    Interval,
    block_means,
    bootstrap_mean,
    holm_adjust,
    paired_bootstrap,
)
from figgiebench.evaluation.calibration import CalibrationReport, score_beliefs
from figgiebench.telemetry.usage import CallOutcome

__all__ = ["AgentSummary", "Analysis", "MarketQuality", "analyze_frames", "analyze_run"]

_SUIT_ORDER = [suit.value for suit in Suit]
_PROVIDER_FAILURES = {
    CallOutcome.TIMEOUT.value,
    CallOutcome.RATE_LIMITED.value,
    CallOutcome.PROVIDER_ERROR.value,
    CallOutcome.ACCOUNT_LIMITED.value,
    CallOutcome.UNAVAILABLE_MODEL.value,
}


@dataclass(slots=True)
class MarketQuality:
    """Properties of the market itself, not of any one agent.

    Attributes:
        trades_per_game: Mean prints per round.
        mean_trade_price: Mean printed price across all suits.
        goal_premium_early: Mean price of goal-suit prints minus non-goal prints in the
            first half of the round.
        goal_premium_late: The same in the second half. A market that discovers the
            latent state shows a larger late premium; one that never does shows neither.
        price_volatility: Mean within-game, within-suit standard deviation of prints.
        mean_spread: Time-weighted mean bid-ask spread over the moments a two-sided
            market existed.
        two_sided_fraction: Fraction of simulated time with a live two-sided market in
            at least one suit.
        extreme_prints: Prints above ten times the per-card payout, a marker of the
            reflexive feedback loops the chartist baseline provokes.
    """

    trades_per_game: float = 0.0
    mean_trade_price: float = float("nan")
    goal_premium_early: float = float("nan")
    goal_premium_late: float = float("nan")
    price_volatility: float = float("nan")
    mean_spread: float = float("nan")
    two_sided_fraction: float = 0.0
    extreme_prints: int = 0

    def as_dict(self) -> dict[str, Any]:
        """JSON-friendly rendering."""
        return {
            "trades_per_game": _round(self.trades_per_game),
            "mean_trade_price": _round(self.mean_trade_price),
            "goal_premium_early": _round(self.goal_premium_early),
            "goal_premium_late": _round(self.goal_premium_late),
            "price_volatility": _round(self.price_volatility),
            "mean_spread": _round(self.mean_spread),
            "two_sided_fraction": _round(self.two_sided_fraction),
            "extreme_prints": self.extreme_prints,
        }


@dataclass(slots=True)
class AgentSummary:
    """Everything the leaderboard knows about one agent."""

    agent_id: str
    agent_kind: str
    games: int
    populations: list[str]

    paired_profit: Interval
    mean_profit: float
    median_profit: float
    profit_sd: float
    profit_quantiles: dict[str, float]

    first_place_rate: float
    mean_rank: float

    trading_pnl: float
    card_payout: float
    majority_share: float
    majority_win_rate: float

    actions: int
    illegal_action_rate: float
    rejection_breakdown: dict[str, int]
    quotes_posted: float
    aggressor_share: float

    inventory_turnover: float
    dead_inventory: float
    goal_card_share: float
    spend_per_terminal_dollar: float

    calibration: CalibrationReport

    model_calls: int
    model_failures: int
    provider_failures: int
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    mean_latency_ms: float
    profit_per_dollar: float | None

    worst_population: tuple[str, float] | None = None
    by_population: dict[str, float] = field(default_factory=dict)
    pricing: dict[str, Any] = field(default_factory=dict)

    @property
    def valid_call_rate(self) -> float | None:
        """Share of model calls that produced a usable decision."""
        if not self.model_calls:
            return None
        return (self.model_calls - self.model_failures) / self.model_calls

    @property
    def valid_response_rate(self) -> float | None:
        """Usable share after excluding calls that never produced a model response."""
        responses = self.model_calls - self.provider_failures
        if not responses:
            return None
        return (self.model_calls - self.model_failures) / responses

    def as_dict(self) -> dict[str, Any]:
        """JSON-friendly rendering."""
        return {
            "agent_id": self.agent_id,
            "agent_kind": self.agent_kind,
            "games": self.games,
            "populations": self.populations,
            "paired_profit": self.paired_profit.as_dict(),
            "mean_profit": _round(self.mean_profit),
            "median_profit": _round(self.median_profit),
            "profit_sd": _round(self.profit_sd),
            "profit_quantiles": {k: _round(v) for k, v in self.profit_quantiles.items()},
            "first_place_rate": _round(self.first_place_rate),
            "mean_rank": _round(self.mean_rank),
            "decomposition": {
                "trading_pnl": _round(self.trading_pnl),
                "card_payout": _round(self.card_payout),
                "majority_share": _round(self.majority_share),
                "majority_win_rate": _round(self.majority_win_rate),
            },
            "execution": {
                "actions": self.actions,
                "illegal_action_rate": _round(self.illegal_action_rate),
                "rejections": self.rejection_breakdown,
                "quotes_posted": _round(self.quotes_posted),
                "aggressor_share": _round(self.aggressor_share),
            },
            "inventory": {
                "turnover": _round(self.inventory_turnover),
                "dead_inventory": _round(self.dead_inventory),
                "goal_card_share": _round(self.goal_card_share),
                "spend_per_terminal_dollar": _round(self.spend_per_terminal_dollar),
            },
            "beliefs": self.calibration.as_dict(),
            "pricing": self.pricing,
            "cost": {
                "model_calls": self.model_calls,
                "model_failures": self.model_failures,
                "provider_failures": self.provider_failures,
                "valid_call_rate": _round(self.valid_call_rate),
                "valid_response_rate": _round(self.valid_response_rate),
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "cost_usd": _round(self.cost_usd, 6),
                "mean_latency_ms": _round(self.mean_latency_ms),
                "profit_per_dollar": _round(self.profit_per_dollar),
            },
            "robustness": {
                "by_population": {k: _round(v) for k, v in self.by_population.items()},
                "worst_population": (
                    None
                    if self.worst_population is None
                    else {
                        "population": self.worst_population[0],
                        "mean_profit": _round(self.worst_population[1]),
                    }
                ),
            },
        }


@dataclass(slots=True)
class Analysis:
    """The result of analysing a run."""

    agents: dict[str, AgentSummary]
    pairwise: dict[tuple[str, str], Interval]
    pairwise_adjusted_p: dict[tuple[str, str], float]
    market: MarketQuality
    games: int
    blocks: int
    populations: list[str]
    confidence_level: float
    warnings: list[str] = field(default_factory=list)
    excluded: dict[str, Any] = field(default_factory=dict)
    independent_deals: int = 0
    resampling_unit: str = "deal_seed"

    def ranking(self) -> list[AgentSummary]:
        """Agents ordered by paired profit, best first."""
        return sorted(self.agents.values(), key=lambda a: -a.paired_profit.point)

    def as_dict(self) -> dict[str, Any]:
        """JSON-friendly rendering, written as ``summary.json``."""
        return {
            "games": self.games,
            "blocks": self.blocks,
            "independent_deals": self.independent_deals,
            "resampling_unit": self.resampling_unit,
            "populations": self.populations,
            "confidence_level": self.confidence_level,
            "warnings": self.warnings,
            "excluded": self.excluded,
            "market": self.market.as_dict(),
            "agents": [summary.as_dict() for summary in self.ranking()],
            "pairwise": [
                {
                    "left": left,
                    "right": right,
                    **interval.as_dict(),
                    "p_holm": _round(self.pairwise_adjusted_p.get((left, right)), 5),
                }
                for (left, right), interval in sorted(self.pairwise.items())
            ],
        }

    def leaderboard_frame(self) -> pl.DataFrame:
        """The primary table, written as ``leaderboard.csv``."""
        rows = []
        for summary in self.ranking():
            rows.append(
                {
                    "agent": summary.agent_id,
                    "kind": summary.agent_kind,
                    "games": summary.games,
                    "independent_deals": summary.paired_profit.blocks,
                    "populations": ";".join(summary.populations),
                    "paired_pnl": round(summary.paired_profit.point, 2),
                    "ci_low": round(summary.paired_profit.low, 2),
                    "ci_high": round(summary.paired_profit.high, 2),
                    "median_pnl": round(summary.median_profit, 2),
                    "first_place_rate": round(summary.first_place_rate, 4),
                    "goal_brier": _round(summary.calibration.brier),
                    "goal_accuracy": _round(summary.calibration.accuracy),
                    "belief_regret": _round(summary.calibration.belief_regret),
                    "illegal_pct": round(100 * summary.illegal_action_rate, 3),
                    "usd_per_game": _round(
                        None
                        if summary.cost_usd is None or summary.games == 0
                        else summary.cost_usd / summary.games,
                        6,
                    ),
                    "latency_ms": _round(summary.mean_latency_ms),
                    "valid_call_pct": _round(
                        None if summary.valid_call_rate is None else 100 * summary.valid_call_rate,
                        2,
                    ),
                    "valid_response_pct": _round(
                        None
                        if summary.valid_response_rate is None
                        else 100 * summary.valid_response_rate,
                        2,
                    ),
                    "worst_population_pnl": _round(
                        None if summary.worst_population is None else summary.worst_population[1]
                    ),
                }
            )
        return pl.DataFrame(rows)


# --------------------------------------------------------------------- entry


def analyze_run(
    directory: str | Path,
    *,
    bootstrap_samples: int = 10_000,
    confidence_level: float = 0.95,
    seed: int = 0,
) -> Analysis:
    """Analyse a run directory written by :func:`figgiebench.runner.artifacts.write_run`.

    Raises:
        FileNotFoundError: If the directory has no ``games.parquet``.
    """
    path = Path(directory)
    games_path = path / "games.parquet"
    if not games_path.exists():
        msg = f"{path} does not look like a run directory: no games.parquet"
        raise FileNotFoundError(msg)
    decisions_path = path / "decisions.parquet"
    events_path = path / "events.parquet"
    games_per_block: int | None = None
    manifest_path = path / "manifest.json"
    if manifest_path.exists():
        config = orjson.loads(manifest_path.read_bytes()).get("config") or {}
        if config:
            rotation = config.get("seat_rotation", True)
            games_per_block = int(config.get("rules", {}).get("num_players", 4)) if rotation else 1
    return analyze_frames(
        pl.read_parquet(games_path),
        pl.read_parquet(decisions_path) if decisions_path.exists() else pl.DataFrame(),
        pl.read_parquet(events_path) if events_path.exists() else pl.DataFrame(),
        bootstrap_samples=bootstrap_samples,
        confidence_level=confidence_level,
        seed=seed,
        games_per_block=games_per_block,
    )


def analyze_frames(
    games: pl.DataFrame,
    decisions: pl.DataFrame,
    events: pl.DataFrame,
    *,
    bootstrap_samples: int = 10_000,
    confidence_level: float = 0.95,
    seed: int = 0,
    games_per_block: int | None = None,
) -> Analysis:
    """Analyse pre-loaded result tables.

    Only scorable games enter any statistic: void games are dropped, and so is every
    rotation block that is missing one of its seatings, because a paired comparison
    over a partial block no longer holds the cards fixed.

    Args:
        games: One row per seat per game.
        decisions: One row per decision.
        events: One row per market event.
        bootstrap_samples: Bootstrap replicates.
        confidence_level: Interval level.
        seed: Bootstrap seed.
        games_per_block: Games a complete rotation block holds; inferred from the
            largest block present when not given.

    Raises:
        ValueError: If there is no scorable game left to analyse.
    """
    if games.is_empty():
        msg = "no games to analyse"
        raise ValueError(msg)

    games, decisions, events, excluded = _scorable(games, decisions, events, games_per_block)
    if games.is_empty():
        msg = (
            "no scorable games to analyse: every game was void or sat in an incomplete "
            f"rotation block ({excluded})"
        )
        raise ValueError(msg)

    games = _with_ranks(games)
    warnings = _exclusion_warnings(excluded)
    agent_ids = sorted(games["player_id"].unique().to_list())
    block_profit: dict[str, dict[str, float]] = {}
    summaries: dict[str, AgentSummary] = {}
    clusters = _deal_clusters(games)

    for index, agent_id in enumerate(agent_ids):
        rows = games.filter(pl.col("player_id") == agent_id)
        blocks = block_means(rows["net_profit"].to_list(), rows["block_id"].to_list())
        block_profit[agent_id] = blocks
        summaries[agent_id] = _summarise(
            agent_id=agent_id,
            rows=rows,
            blocks=blocks,
            decisions=decisions,
            bootstrap_samples=bootstrap_samples,
            confidence_level=confidence_level,
            seed=seed + index,
            clusters=clusters,
        )

    pairwise: dict[tuple[str, str], Interval] = {}
    for left in agent_ids:
        for right in agent_ids:
            if left >= right:
                continue
            shared = set(block_profit[left]) & set(block_profit[right])
            if not shared:
                continue
            pairwise[left, right] = paired_bootstrap(
                block_profit[left],
                block_profit[right],
                samples=bootstrap_samples,
                level=confidence_level,
                seed=seed,
                clusters=clusters,
            )

    raw_p = {
        f"{left}|{right}": interval.p_value
        for (left, right), interval in pairwise.items()
        if interval.p_value is not None
    }
    adjusted = holm_adjust(raw_p)
    pairwise_adjusted = {
        (key.split("|")[0], key.split("|")[1]): value for key, value in adjusted.items()
    }

    blocks_total = len({b for blocks in block_profit.values() for b in blocks})
    independent_deals = len(set(clusters.values()))
    warnings.extend(_seed_reuse_warnings(games, blocks_total))
    if independent_deals < 20:
        warnings.append(
            f"only {independent_deals} independent deals ({blocks_total} rotation blocks): "
            "treat every interval as exploratory, "
            "not as a model-performance claim (see docs/methodology.md)"
        )
    if games["population"].n_unique() < 2:
        warnings.append("single opponent population: rankings here say nothing about robustness")
    population_sets = {frozenset(summary.populations) for summary in summaries.values()}
    if len(population_sets) > 1:
        warnings.append(
            "agents did not all face the same opponent populations, so the pooled "
            "paired P&L column is not a like-for-like ranking; read the per-population "
            "table and the pairwise differences instead"
        )
    unreliable = [
        f"{summary.agent_id} ({100 * summary.valid_call_rate:.1f}%)"
        for summary in summaries.values()
        if summary.valid_call_rate is not None and summary.valid_call_rate < 0.95
    ]
    if unreliable:
        warnings.append(
            "low valid-response rate makes P&L partly a schema/completion result rather "
            "than a strategy result: " + ", ".join(sorted(unreliable))
        )
    provider_failures = [
        f"{summary.agent_id} ({summary.provider_failures}/{summary.model_calls})"
        for summary in summaries.values()
        if summary.provider_failures
    ]
    if provider_failures:
        warnings.append(
            "provider/account failures make overall valid-call rates lower than model "
            "response validity: " + ", ".join(sorted(provider_failures))
        )

    return Analysis(
        agents=summaries,
        pairwise=pairwise,
        pairwise_adjusted_p=pairwise_adjusted,
        market=market_quality(games, events),
        games=games["game_id"].n_unique(),
        blocks=blocks_total,
        populations=sorted(games["population"].unique().to_list()),
        confidence_level=confidence_level,
        warnings=warnings,
        excluded=excluded,
        independent_deals=independent_deals,
        resampling_unit="deal_seed" if "seed" in games.columns else "rotation_block_legacy",
    )


# ---------------------------------------------------------------- internals


def _scorable(
    games: pl.DataFrame,
    decisions: pl.DataFrame,
    events: pl.DataFrame,
    games_per_block: int | None,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, dict[str, Any]]:
    """Drop void games and incomplete rotation blocks from all three tables."""
    excluded: dict[str, Any] = {
        "void_games": 0,
        "void_kinds": {},
        "incomplete_blocks": 0,
        "incomplete_block_games": 0,
    }
    all_blocks = games.select("block_id", "game_id").unique().group_by("block_id").len()
    expected = games_per_block or int(_as_int(all_blocks["len"].max()))

    if "status" in games.columns:
        void = games.filter(pl.col("status") != "complete").select("game_id", "void_kind").unique()
        if not void.is_empty():
            excluded["void_games"] = void.height
            excluded["void_kinds"] = {
                str(kind): int(count)
                for kind, count in void.group_by("void_kind").len().sort("void_kind").iter_rows()
            }
        games = games.filter(pl.col("status") == "complete")

    if not games.is_empty():
        sizes = games.select("block_id", "game_id").unique().group_by("block_id").len()
        partial = sizes.filter(pl.col("len") < expected)["block_id"].to_list()
        if partial:
            dropped = games.filter(pl.col("block_id").is_in(partial))
            excluded["incomplete_blocks"] = len(partial)
            excluded["incomplete_block_games"] = dropped["game_id"].n_unique()
            games = games.filter(~pl.col("block_id").is_in(partial))

    kept = games["game_id"].unique().to_list()
    if not decisions.is_empty():
        decisions = decisions.filter(pl.col("game_id").is_in(kept))
    if not events.is_empty():
        events = events.filter(pl.col("game_id").is_in(kept))
    return games, decisions, events, excluded


def _seed_reuse_warnings(games: pl.DataFrame, blocks: int) -> list[str]:
    """Explain why rotation blocks are not independent sample counts."""
    if "seed" not in games.columns:
        return []
    reused = (
        games.select("seed", "population").unique().group_by("seed").len().filter(pl.col("len") > 1)
    )
    if reused.is_empty():
        return []
    return [
        f"deal seeds are reused across populations ({games['seed'].n_unique()} unique "
        f"seeds for {blocks} rotation blocks): bootstrap resamples whole deal-seed "
        "clusters across populations; rotation blocks are not independent deals"
    ]


def _deal_clusters(games: pl.DataFrame) -> dict[str, str]:
    """Map each complete rotation block to its shared deal seed."""
    if "seed" not in games.columns:
        return {str(block): str(block) for block in games["block_id"].unique().to_list()}
    pairs = games.select("block_id", "seed").unique().sort("block_id")
    if pairs["block_id"].n_unique() != pairs.height or pairs["seed"].null_count():
        msg = "each rotation block must have exactly one non-null deal seed"
        raise ValueError(msg)
    return {str(block): str(seed) for block, seed in pairs.iter_rows()}


def _exclusion_warnings(excluded: Mapping[str, Any]) -> list[str]:
    """Say what was left out of the statistics, and why."""
    warnings: list[str] = []
    if excluded["void_games"]:
        kinds = ", ".join(f"{kind}: {count}" for kind, count in excluded["void_kinds"].items())
        warnings.append(
            f"{excluded['void_games']} void game(s) excluded from every statistic ({kinds}); "
            "in those games a seat could not play, so their P&L means nothing"
        )
    if excluded["incomplete_blocks"]:
        warnings.append(
            f"{excluded['incomplete_blocks']} incomplete rotation block(s) excluded, "
            f"dropping {excluded['incomplete_block_games']} otherwise complete game(s): "
            "pairing needs every seating of a deal"
        )
    return warnings


def _with_ranks(games: pl.DataFrame) -> pl.DataFrame:
    """Add a within-game profit rank, 1 being the best."""
    return games.with_columns(
        pl.col("net_profit").rank(method="min", descending=True).over("game_id").alias("rank")
    )


def _summarise(
    *,
    agent_id: str,
    rows: pl.DataFrame,
    blocks: Mapping[str, float],
    decisions: pl.DataFrame,
    bootstrap_samples: int,
    confidence_level: float,
    seed: int,
    clusters: Mapping[str, str],
) -> AgentSummary:
    profits = np.asarray(rows["net_profit"].to_list(), dtype=np.float64)
    games_played = rows.height
    by_population = {
        str(population): _as_float(group["net_profit"].mean())
        for population, group in _group(rows, "population")
    }
    worst = min(by_population.items(), key=lambda item: item[1]) if by_population else None

    agent_decisions = (
        decisions.filter(pl.col("player_id") == agent_id) if not decisions.is_empty() else decisions
    )
    calibration = _calibration_for(agent_decisions)

    model_calls = _as_int(rows["model_calls"].sum())
    cost_values = rows["cost_usd"].drop_nulls()
    cost = (
        _as_float(cost_values.sum()) if model_calls and cost_values.len() == rows.height else None
    )
    total_profit = float(profits.sum())

    terminal_value = _as_float(rows["card_payout"].sum()) + _as_float(rows["majority_share"].sum())
    spend = _as_float(rows["cash_spent"].sum())

    return AgentSummary(
        agent_id=agent_id,
        agent_kind=str(rows["agent_kind"][0]),
        games=games_played,
        populations=sorted({str(p) for p in rows["population"].to_list()}),
        paired_profit=bootstrap_mean(
            blocks,
            samples=bootstrap_samples,
            level=confidence_level,
            seed=seed,
            clusters=clusters,
        ),
        mean_profit=float(profits.mean()),
        median_profit=float(np.median(profits)),
        profit_sd=float(profits.std(ddof=1)) if profits.size > 1 else 0.0,
        profit_quantiles={
            "p05": float(np.quantile(profits, 0.05)),
            "p25": float(np.quantile(profits, 0.25)),
            "p75": float(np.quantile(profits, 0.75)),
            "p95": float(np.quantile(profits, 0.95)),
        },
        first_place_rate=_as_float((rows["rank"] == 1).mean()),
        mean_rank=_as_float(rows["rank"].mean()),
        trading_pnl=_as_float(rows["trading_pnl"].mean()),
        card_payout=_as_float(rows["card_payout"].mean()),
        majority_share=_as_float(rows["majority_share"].mean()),
        majority_win_rate=_as_float(rows["won_majority"].mean()),
        actions=_as_int(rows["actions"].sum()),
        illegal_action_rate=_ratio(
            _as_int(rows["rejections"].sum()), _as_int(rows["actions"].sum())
        ),
        rejection_breakdown=_rejection_breakdown(agent_decisions),
        quotes_posted=_as_float(rows["quotes_posted"].mean()),
        aggressor_share=_ratio(
            _as_int(rows["trades_as_aggressor"].sum()),
            _as_int(rows["trades_as_aggressor"].sum()) + _as_int(rows["trades_as_passive"].sum()),
        ),
        inventory_turnover=_ratio(
            sum(
                _as_int(rows[f"bought_{s}"].sum()) + _as_int(rows[f"sold_{s}"].sum())
                for s in _SUIT_ORDER
            ),
            10 * games_played,
        ),
        dead_inventory=_dead_inventory(rows),
        goal_card_share=_goal_card_share(rows),
        spend_per_terminal_dollar=_ratio(spend, terminal_value),
        calibration=calibration,
        model_calls=model_calls,
        model_failures=_as_int(rows["model_failures"].sum()),
        provider_failures=_provider_failure_count(agent_decisions),
        input_tokens=_as_int(rows["input_tokens"].sum()),
        output_tokens=_as_int(rows["output_tokens"].sum()),
        cost_usd=cost,
        mean_latency_ms=_ratio(_as_float(rows["latency_ms"].sum()), model_calls),
        profit_per_dollar=(total_profit / cost if cost else None),
        worst_population=worst,
        by_population=by_population,
        pricing=_pricing_metrics(agent_decisions),
    )


def _pricing_metrics(decisions: pl.DataFrame) -> dict[str, Any]:
    """Quote/trade edge against the recorded hand-only valuation, in chips."""
    quote_edges: list[float] = []
    trade_edges: list[float] = []
    if not decisions.is_empty():
        for row in decisions.iter_rows(named=True):
            kind = row.get("action_type")
            reference = row.get(
                "reference_ev_buy" if kind in {"bid", "buy"} else "reference_ev_sell"
            )
            if reference is None:
                continue
            direction = 1 if kind in {"bid", "buy"} else -1
            if kind in {"bid", "offer"} and row.get("action_price") is not None:
                quote_edges.append(direction * (float(reference) - row["action_price"]))
            if (
                kind in {"buy", "sell"}
                and row.get("accepted")
                and row.get("trade_price") is not None
            ):
                trade_edges.append(direction * (float(reference) - row["trade_price"]))
    return {
        "reference": "hand-only Bayesian marginal valuation; not an oracle",
        "quotes_scored": len(quote_edges),
        "trades_scored": len(trade_edges),
        "mean_quote_edge_chips": _round(float(np.mean(quote_edges))) if quote_edges else None,
        "mean_trade_edge_chips": _round(float(np.mean(trade_edges))) if trade_edges else None,
        "negative_trade_edge_rate": _round(sum(edge < 0 for edge in trade_edges) / len(trade_edges))
        if trade_edges
        else None,
    }


def _group(frame: pl.DataFrame, column: str) -> list[tuple[Any, pl.DataFrame]]:
    """Group a frame by one column, returning ``(key, subframe)`` pairs."""
    return [(key[0], group) for key, group in frame.group_by(column, maintain_order=True)]


def _calibration_for(decisions: pl.DataFrame) -> CalibrationReport:
    """Score whichever decisions carried a stated belief."""
    if decisions.is_empty() or "belief_spades" not in decisions.columns:
        return CalibrationReport()
    stated = decisions.filter(pl.col("belief_spades").is_not_null())
    if stated.is_empty():
        return CalibrationReport()

    probabilities = np.column_stack(
        [np.asarray(stated[f"belief_{suit}"].to_list(), dtype=np.float64) for suit in _SUIT_ORDER]
    )
    truth = np.asarray(
        [_SUIT_ORDER.index(str(value)) for value in stated["goal_suit"].to_list()], dtype=np.int64
    )
    reference = (
        np.asarray(stated["reference_true_goal"].to_list(), dtype=np.float64)
        if "reference_true_goal" in stated.columns
        else None
    )
    return score_beliefs(
        probabilities.tolist(),
        truth.tolist(),
        reference_true_probability=None if reference is None else reference.tolist(),
        elapsed_fraction=stated["elapsed_fraction"].to_list(),
        game_ids=[str(value) for value in stated["game_id"].to_list()],
    )


def _rejection_breakdown(decisions: pl.DataFrame) -> dict[str, int]:
    """Count rejections by reason."""
    if decisions.is_empty() or "rejection" not in decisions.columns:
        return {}
    rejected = decisions.filter(pl.col("rejection").is_not_null())
    if rejected.is_empty():
        return {}
    counts = rejected.group_by("rejection").len()
    return {str(row[0]): int(row[1]) for row in counts.iter_rows()}


def _provider_failure_count(decisions: pl.DataFrame) -> int:
    """Count calls that failed before returning a model completion."""
    if decisions.is_empty() or "call_outcome" not in decisions.columns:
        return 0
    return decisions.filter(pl.col("call_outcome").is_in(_PROVIDER_FAILURES)).height


def _dead_inventory(rows: pl.DataFrame) -> float:
    """Mean number of non-goal cards still held at settlement."""
    total = 0.0
    for row in rows.iter_rows(named=True):
        goal = str(row["goal_suit"])
        total += sum(int(row[f"final_{suit}"]) for suit in _SUIT_ORDER if suit != goal)
    return total / rows.height if rows.height else 0.0


def _goal_card_share(rows: pl.DataFrame) -> float:
    """Mean share of the goal suit the agent finished holding."""
    shares = [
        int(row["goal_cards"]) / int(row["goal_size"]) if row["goal_size"] else 0.0
        for row in rows.iter_rows(named=True)
    ]
    return float(np.mean(shares)) if shares else 0.0


def market_quality(games: pl.DataFrame, events: pl.DataFrame) -> MarketQuality:
    """Compute market-level statistics from the event log."""
    game_count = games["game_id"].n_unique()
    quality = MarketQuality()
    if events.is_empty() or game_count == 0:
        return quality

    goal_by_game = {
        str(row["game_id"]): str(row["goal_suit"])
        for row in games.select("game_id", "goal_suit").unique().iter_rows(named=True)
    }
    duration = _median_duration(games, events)

    trades = events.filter(pl.col("event_type") == "trade")
    quality.trades_per_game = trades.height / game_count
    if trades.is_empty():
        return quality

    prices = np.asarray(trades["price"].to_list(), dtype=np.float64)
    quality.mean_trade_price = float(prices.mean())
    quality.extreme_prints = int((prices > 100).sum())

    halves: dict[str, list[float]] = {
        "early_goal": [],
        "early_other": [],
        "late_goal": [],
        "late_other": [],
    }
    for row in trades.iter_rows(named=True):
        goal = goal_by_game.get(str(row["game_id"]))
        late = bool(duration) and int(row["sim_time_ms"]) > duration / 2
        bucket = ("late" if late else "early") + ("_goal" if row["suit"] == goal else "_other")
        halves[bucket].append(float(row["price"]))
    quality.goal_premium_early = _difference(halves["early_goal"], halves["early_other"])
    quality.goal_premium_late = _difference(halves["late_goal"], halves["late_other"])

    volatilities = [
        float(np.std(group["price"].to_numpy(), ddof=1))
        for _, group in trades.group_by(["game_id", "suit"], maintain_order=True)
        if group.height > 1
    ]
    if volatilities:
        quality.price_volatility = float(np.mean(volatilities))

    quality.mean_spread, quality.two_sided_fraction = _spread_statistics(events)
    return quality


def _median_duration(games: pl.DataFrame, events: pl.DataFrame) -> float:
    """Median simulated length of a round, used to split early from late."""
    del games
    ends = events.filter(pl.col("event_type") == "game_ended")
    if ends.is_empty():
        return _as_float(events["sim_time_ms"].max())
    return float(np.median(np.asarray(ends["sim_time_ms"].to_list(), dtype=np.float64)))


def _difference(left: Sequence[float], right: Sequence[float]) -> float:
    """Mean of ``left`` minus mean of ``right``, or NaN if either is empty."""
    if not left or not right:
        return float("nan")
    return float(np.mean(left) - np.mean(right))


def _spread_statistics(events: pl.DataFrame) -> tuple[float, float]:
    """Time-weighted mean spread and the fraction of time a two-sided market existed."""
    weighted_total = 0.0
    two_sided_time = 0.0
    total_time = 0.0

    for _, group in events.group_by("game_id", maintain_order=True):
        bids: dict[str, int] = {}
        asks: dict[str, int] = {}
        previous = 0
        for row in group.sort("event_index").iter_rows(named=True):
            now = int(row["sim_time_ms"])
            delta = max(0, now - previous)
            if delta:
                spreads = [
                    asks[s] - bids[s] for s in bids.keys() & asks.keys() if asks[s] > bids[s]
                ]
                total_time += delta
                if spreads:
                    two_sided_time += delta
                    weighted_total += delta * float(np.mean(spreads))
            previous = now

            kind = str(row["event_type"])
            suit = row["suit"]
            if kind == "quote_posted" and suit is not None:
                target = bids if row["side"] == "bid" else asks
                target[str(suit)] = int(row["price"])
            elif kind == "quote_cancelled" and suit is not None:
                (bids if row["side"] == "bid" else asks).pop(str(suit), None)
            elif kind in {"quotes_cleared", "game_ended"}:
                bids.clear()
                asks.clear()

    mean_spread = weighted_total / two_sided_time if two_sided_time else float("nan")
    fraction = two_sided_time / total_time if total_time else 0.0
    return mean_spread, fraction


def _as_float(value: Any) -> float:  # noqa: ANN401 - polars aggregates are a wide union
    """Coerce a polars aggregate to a float, treating a null result as zero."""
    return 0.0 if value is None else float(value)


def _as_int(value: Any) -> int:  # noqa: ANN401 - polars aggregates are a wide union
    """Coerce a polars aggregate to an int, treating a null result as zero."""
    return 0 if value is None else int(value)


def _ratio(numerator: float | int | None, denominator: float | int | None) -> float:
    """Safe division that returns 0.0 rather than raising on an empty denominator."""
    if not denominator:
        return 0.0
    return float(numerator or 0) / float(denominator)


def _round(value: float | None, digits: int = 4) -> float | None:
    """Round for JSON output, mapping ``None`` and NaN to ``None``."""
    if value is None or np.isnan(value):
        return None
    return round(float(value), digits)
