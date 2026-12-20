"""Order-independent Elo-scale descriptive ratings for connected multiplayer tables.

Pairwise wins use terminal profit within each game; ties count as half a win.
All comparisons from a deal, including rotations and populations, are resampled
together. These are schedule-dependent Bradley-Terry estimates, not universal skill
or forecasts for models that have never played bridge games.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit


def _connected(wins: npt.NDArray[np.float64]) -> bool:
    reached = {0}
    while True:
        expanded = reached | {
            j for i in reached for j in range(len(wins)) if wins[i, j] + wins[j, i] > 0
        }
        if expanded == reached:
            return len(reached) == len(wins)
        reached = expanded


def _fit(wins: npt.NDArray[np.float64], anchor: int) -> npt.NDArray[np.float64]:
    observed = wins + wins.T > 0
    regularized = wins + 0.5 * observed

    def loss(values: npt.NDArray[np.float64]) -> tuple[float, npt.NDArray[np.float64]]:
        theta = np.append(values, 0.0)
        difference = theta[:, None] - theta[None, :]
        objective = float(np.sum(regularized * np.logaddexp(0.0, -difference)))
        residual = regularized * (expit(difference) - 1)
        gradient = residual.sum(axis=1) - residual.sum(axis=0)
        return objective, gradient[:-1]

    fitted = minimize(loss, np.zeros(len(wins) - 1), jac=True, method="L-BFGS-B")
    if not fitted.success:
        msg = f"rating fit failed: {fitted.message}"
        raise ValueError(msg)
    theta = np.append(fitted.x, 0.0)
    return np.asarray(1000 + (theta - theta[anchor]) * 400 / np.log(10), dtype=np.float64)


def _wins_by_seed(games: pl.DataFrame, names: list[str]) -> npt.NDArray[np.float64]:
    indices = {name: i for i, name in enumerate(names)}
    clusters: dict[int, npt.NDArray[np.float64]] = {}
    for block in games.partition_by("block_id"):
        if (
            block.height != 16
            or set(block["rotation"].to_list()) != {0, 1, 2, 3}
            or block["game_id"].n_unique() != 4
            or block["seed"].n_unique() != 1
            or block["player_id"].n_unique() != 4
        ):
            msg = "ratings require complete four-seat rotation blocks"
            raise ValueError(msg)
        for game in block.partition_by("game_id"):
            if game.height != 4 or game["player_id"].n_unique() != 4:
                msg = "ratings require unique seats in each game"
                raise ValueError(msg)
            deal = int(game["seed"][0])
            wins = clusters.setdefault(deal, np.zeros((len(names), len(names))))
            players = [
                (r["player_id"], r["net_profit"])
                for r in game.to_dicts()
                if r["player_id"] in indices
            ]
            if any(not np.isfinite(profit) for _, profit in players):
                msg = "ratings require finite profit"
                raise ValueError(msg)
            for left, left_profit in players:
                for right, right_profit in players:
                    if left != right:
                        wins[indices[left], indices[right]] += (
                            1.0
                            if left_profit > right_profit
                            else 0.5
                            if left_profit == right_profit
                            else 0.0
                        )
    if len(clusters) < 2:
        msg = "ratings require at least two independent deal seeds"
        raise ValueError(msg)
    return np.stack([clusters[key] for key in sorted(clusters)])


def rate_league(
    games: pl.DataFrame,
    *,
    anchor: str,
    samples: int = 1000,
    level: float = 0.95,
    seed: int = 0,
    agents: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Fit connected ratings and deal-cluster intervals from complete rotation blocks.

    A checked frame contains four seats/game and all four rotations per block.
    Incomplete blocks, disconnected comparisons and fewer than two deals are rejected.
    """
    if samples < 100 or not 0.5 < level < 1:
        msg = "ratings require >=100 bootstrap samples and confidence in (0.5, 1)"
        raise ValueError(msg)
    if games.is_empty() or set(games["status"].unique().to_list()) != {"complete"}:
        msg = "ratings require complete games"
        raise ValueError(msg)
    names = sorted(agents if agents is not None else games["player_id"].unique().to_list())
    if len(names) < 2 or len(set(names)) != len(names) or anchor not in names:
        msg = "ratings require unique agents including the anchor"
        raise ValueError(msg)
    indices = {name: i for i, name in enumerate(names)}
    matrices = _wins_by_seed(games, names)
    wins = matrices.sum(axis=0)
    if not _connected(wins):
        msg = "comparison graph is disconnected; play bridge games before ranking"
        raise ValueError(msg)
    anchor_index = indices[anchor]
    point = _fit(wins, anchor_index)
    rng = np.random.default_rng(seed)
    replicates = []
    for _ in range(samples):
        aggregate = matrices[rng.integers(0, len(matrices), len(matrices))].sum(axis=0)
        if _connected(aggregate):
            replicates.append(_fit(aggregate, anchor_index))
    if len(replicates) < samples * 0.95:
        msg = "too many disconnected bootstrap samples; rating uncertainty is unreliable"
        raise ValueError(msg)
    alpha = (1 - level) / 2
    low, high = np.quantile(np.stack(replicates), [alpha, 1 - alpha], axis=0)
    coverage = []
    for i, left in enumerate(names):
        for j in range(i + 1, len(names)):
            count = wins[i, j] + wins[j, i]
            coverage.append(
                {
                    "left": left,
                    "right": names[j],
                    "games": int(count),
                    "deal_seeds": int(np.count_nonzero(matrices[:, i, j] + matrices[:, j, i])),
                    "score_rate": float(wins[i, j] / count) if count else None,
                }
            )
    return {
        "method": "Bradley-Terry on within-game profit ordering, Elo scale (400/log(10))",
        "primary_metric": "seat-rotated mean net profit; ratings are secondary",
        "anchor": anchor,
        "anchor_rating": 1000,
        "regularization": "one virtual draw per observed pair; no fictitious graph edges",
        "independent_deals": len(matrices),
        "bootstrap_unit": "deal seed across all tables",
        "bootstrap_samples": samples,
        "valid_bootstrap_samples": len(replicates),
        "level": level,
        "ratings": sorted(
            [
                {
                    "agent_id": name,
                    "rating": float(point[i]),
                    "low": float(low[i]),
                    "high": float(high[i]),
                    "games": games.filter(pl.col("player_id") == name).height,
                }
                for i, name in enumerate(names)
            ],
            key=lambda row: row["rating"],
            reverse=True,
        ),
        "coverage": coverage,
        "limitations": "Exploratory composite likelihood; multiplayer and opponent effects "
        "can be nontransitive. Intervals are conditional on this schedule and "
        "regularization. Unplayed models have no measured rating.",
    }
