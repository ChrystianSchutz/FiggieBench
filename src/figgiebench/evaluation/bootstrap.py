"""Resampling-based inference for a zero-sum game.

Dependence and small samples require care when comparing Figgie outcomes:

*Outcomes within a game are not independent.* One seat's profit is another's loss, so
treating four seats from one game as four observations understates uncertainty badly.

*Individual profits can be bimodal.* Winning the majority is worth 100-120 chips
in a lump; this does not by itself invalidate large-sample inference for a mean.

The bootstrap keeps seat rotations together and clusters population blocks by shared
deal seed. One deal played against several populations remains one independent draw.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "Interval",
    "block_means",
    "bootstrap_mean",
    "holm_adjust",
    "paired_bootstrap",
]


@dataclass(frozen=True, slots=True)
class Interval:
    """A point estimate with a bootstrap confidence interval.

    Attributes:
        point: The observed statistic.
        low: Lower percentile bound.
        high: Upper percentile bound.
        level: Confidence level, e.g. ``0.95``.
        blocks: Number of resampling units the interval is based on.
        p_value: Two-sided bootstrap p-value against a null of zero, when meaningful.
    """

    point: float
    low: float
    high: float
    level: float
    blocks: int
    p_value: float | None = None

    @property
    def half_width(self) -> float:
        """Half the interval width; the quantity a sequential stopping rule watches."""
        return (self.high - self.low) / 2

    @property
    def excludes_zero(self) -> bool:
        """Whether the interval lies entirely above or entirely below zero."""
        return self.low > 0 or self.high < 0

    def as_dict(self) -> dict[str, float | int | None]:
        """JSON-friendly rendering."""
        return {
            "point": round(self.point, 4),
            "low": round(self.low, 4),
            "high": round(self.high, 4),
            "level": self.level,
            "blocks": self.blocks,
            "p_value": None if self.p_value is None else round(self.p_value, 5),
        }

    def __str__(self) -> str:
        """Compact rendering for tables, e.g. ``+12.30 [+4.10, +20.50]``."""
        return f"{self.point:+.2f} [{self.low:+.2f}, {self.high:+.2f}]"


def block_means(values: Sequence[float], block_ids: Sequence[str]) -> dict[str, float]:
    """Average ``values`` within each block.

    Raises:
        ValueError: If the two sequences differ in length.
    """
    if len(values) != len(block_ids):
        msg = f"values and block_ids differ in length: {len(values)} vs {len(block_ids)}"
        raise ValueError(msg)
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for value, block in zip(values, block_ids, strict=True):
        totals[block] = totals.get(block, 0.0) + float(value)
        counts[block] = counts.get(block, 0) + 1
    return {block: totals[block] / counts[block] for block in totals}


def _percentile_interval(samples: np.ndarray, point: float, level: float, blocks: int) -> Interval:
    alpha = (1.0 - level) / 2.0
    low, high = np.quantile(samples, [alpha, 1.0 - alpha])
    # Approximate null-centered bootstrap test, with a finite-sample correction.
    # The sampling distribution is centered at the observed point before testing zero.
    p_value = float(
        (np.count_nonzero(np.abs(samples - point) >= abs(point)) + 1) / (samples.size + 1)
    )
    return Interval(
        point=point,
        low=float(low),
        high=float(high),
        level=level,
        blocks=blocks,
        p_value=p_value,
    )


def bootstrap_mean(
    block_values: Mapping[str, float] | Sequence[float],
    *,
    samples: int = 10_000,
    level: float = 0.95,
    seed: int = 0,
    clusters: Mapping[str, str] | None = None,
) -> Interval:
    """Bootstrap the mean of one value per block.

    Args:
        block_values: One number per resampling block.
        samples: Bootstrap replicates.
        level: Confidence level.
        seed: Seed for the resampling generator, so intervals are reproducible.
        clusters: Block-to-deal mapping; resample all blocks of a deal together.

    Returns:
        The mean with a percentile interval.

    Raises:
        ValueError: If there are no blocks.
    """
    array = np.asarray(
        list(block_values.values()) if isinstance(block_values, Mapping) else list(block_values),
        dtype=np.float64,
    )
    if array.size == 0:
        msg = "cannot bootstrap an empty sample"
        raise ValueError(msg)
    if samples < 1 or not 0 < level < 1:
        msg = "samples must be positive and level must be between zero and one"
        raise ValueError(msg)
    totals = array
    counts = np.ones(array.size, dtype=np.float64)
    if clusters is not None:
        if not isinstance(block_values, Mapping):
            msg = "clustered bootstrap requires named block values"
            raise ValueError(msg)
        grouped: dict[str, list[float]] = {}
        for block, value in block_values.items():
            grouped.setdefault(clusters[block], []).append(value)
        totals = np.asarray([sum(values) for values in grouped.values()], dtype=np.float64)
        counts = np.asarray([len(values) for values in grouped.values()], dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, totals.size, size=(samples, totals.size))
    replicates = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
    interval = _percentile_interval(replicates, float(array.mean()), level, totals.size)
    if totals.size < 2:
        return Interval(interval.point, float("nan"), float("nan"), level, totals.size)
    return interval


def paired_bootstrap(
    left: Mapping[str, float],
    right: Mapping[str, float],
    *,
    samples: int = 10_000,
    level: float = 0.95,
    seed: int = 0,
    clusters: Mapping[str, str] | None = None,
) -> Interval:
    """Bootstrap the mean paired difference ``left - right`` over shared blocks.

    Only blocks present in both mappings are used, so a run that stopped early still
    produces a valid -- if smaller -- comparison.

    Raises:
        ValueError: If the two agents share no blocks.
    """
    shared = sorted(set(left) & set(right))
    if not shared:
        msg = "the two series share no blocks, so they cannot be paired"
        raise ValueError(msg)
    differences = {block: left[block] - right[block] for block in shared}
    return bootstrap_mean(differences, samples=samples, level=level, seed=seed, clusters=clusters)


def holm_adjust(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down adjustment for a family of comparisons.

    Reporting a table of raw pairwise p-values across many models invites reading the
    smallest one as a result. Holm controls the family-wise error rate without the
    conservatism of plain Bonferroni.
    """
    if not p_values:
        return {}
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    total = len(ordered)
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, (key, value) in enumerate(ordered):
        candidate = min(1.0, (total - rank) * value)
        running = max(running, candidate)
        adjusted[key] = running
    return adjusted
