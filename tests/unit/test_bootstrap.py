"""Block bootstrap and multiple-comparison correction."""

from __future__ import annotations

import numpy as np
import pytest

from figgiebench.evaluation.bootstrap import (
    block_means,
    bootstrap_mean,
    holm_adjust,
    paired_bootstrap,
)


def test_block_means_averages_within_blocks():
    means = block_means([1.0, 3.0, 10.0], ["a", "a", "b"])
    assert means == {"a": 2.0, "b": 10.0}


def test_block_means_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="differ in length"):
        block_means([1.0], ["a", "b"])


def test_interval_covers_the_sample_mean():
    values = {f"b{i}": float(i) for i in range(50)}
    interval = bootstrap_mean(values, samples=2_000, seed=1)
    assert interval.point == pytest.approx(24.5)
    assert interval.low < interval.point < interval.high
    assert interval.blocks == 50


def test_interval_is_reproducible():
    values = {f"b{i}": float(i % 7) for i in range(40)}
    first = bootstrap_mean(values, samples=1_000, seed=7)
    second = bootstrap_mean(values, samples=1_000, seed=7)
    assert (first.low, first.high) == (second.low, second.high)


def test_interval_narrows_with_more_blocks():
    rng = np.random.default_rng(0)
    small = {f"b{i}": float(v) for i, v in enumerate(rng.normal(0, 10, 30))}
    large = {f"b{i}": float(v) for i, v in enumerate(rng.normal(0, 10, 600))}
    assert (
        bootstrap_mean(large, samples=2_000, seed=0).half_width
        < bootstrap_mean(small, samples=2_000, seed=0).half_width
    )


def test_a_clear_effect_excludes_zero_and_a_null_effect_does_not():
    rng = np.random.default_rng(3)
    shifted = {f"b{i}": float(v) for i, v in enumerate(rng.normal(20, 5, 100))}
    centred = {f"b{i}": float(v) for i, v in enumerate(rng.normal(0, 5, 100))}
    assert bootstrap_mean(shifted, samples=4_000, seed=0).excludes_zero
    assert not bootstrap_mean(centred, samples=4_000, seed=0).excludes_zero


def test_empty_sample_is_an_error():
    with pytest.raises(ValueError, match="empty sample"):
        bootstrap_mean({}, samples=100)


class TestPaired:
    def test_pairing_uses_only_shared_blocks(self):
        left = {"a": 10.0, "b": 20.0, "c": 30.0}
        right = {"b": 5.0, "c": 10.0, "d": 99.0}
        interval = paired_bootstrap(left, right, samples=1_000, seed=0)
        assert interval.blocks == 2
        assert interval.point == pytest.approx(17.5)

    def test_pairing_removes_shared_variance(self):
        """A constant per-block offset should vanish from the paired difference."""
        rng = np.random.default_rng(11)
        deal_effect = rng.normal(0, 50, 200)
        left = {f"b{i}": float(v + 5) for i, v in enumerate(deal_effect)}
        right = {f"b{i}": float(v) for i, v in enumerate(deal_effect)}
        interval = paired_bootstrap(left, right, samples=4_000, seed=0)
        assert interval.point == pytest.approx(5.0, abs=1e-9)
        assert interval.half_width < 1e-6

    def test_disjoint_series_are_an_error(self):
        with pytest.raises(ValueError, match="share no blocks"):
            paired_bootstrap({"a": 1.0}, {"b": 1.0})


class TestHolm:
    def test_empty_family(self):
        assert holm_adjust({}) == {}

    def test_step_down_multipliers_and_monotone_enforcement(self):
        """Holm multiplies the k-th smallest p by (m - k), then enforces monotonicity."""
        adjusted = holm_adjust({"a": 0.01, "b": 0.02, "c": 0.03})
        assert adjusted["a"] == pytest.approx(0.03)  # 3 * 0.01
        assert adjusted["b"] == pytest.approx(0.04)  # 2 * 0.02
        # 1 * 0.03 = 0.03 would be below b, so the running maximum carries forward.
        assert adjusted["c"] == pytest.approx(0.04)

    def test_adjusted_values_are_monotone_and_bounded(self):
        raw = {f"k{i}": p for i, p in enumerate([0.001, 0.04, 0.2, 0.5, 0.9])}
        adjusted = holm_adjust(raw)
        ordered = [adjusted[k] for k in sorted(raw, key=lambda k: raw[k])]
        assert ordered == sorted(ordered)
        assert all(0.0 <= value <= 1.0 for value in adjusted.values())
        assert all(adjusted[k] >= raw[k] for k in raw)
