"""Deal-cluster inference must not manufacture sample size from repeated populations."""

from __future__ import annotations

import math

import pytest

from figgiebench.evaluation.bootstrap import bootstrap_mean, paired_bootstrap


def test_replicating_population_blocks_does_not_invent_independent_deals():
    independent = {str(seed): float(seed**2) for seed in range(10)}
    repeated = {f"{pop}:{seed}": value for seed, value in independent.items() for pop in range(8)}
    clusters = {block: block.split(":")[1] for block in repeated}
    correct = bootstrap_mean(repeated, clusters=clusters, samples=5000, seed=11)
    reference = bootstrap_mean(independent, samples=5000, seed=11)
    naive = bootstrap_mean(repeated, samples=5000, seed=11)
    assert correct.blocks == 10
    assert correct.point == reference.point
    assert correct.low == pytest.approx(reference.low)
    assert correct.high == pytest.approx(reference.high)
    assert naive.half_width < correct.half_width


def test_unequal_cluster_sizes_preserve_the_rotation_block_weighted_estimand():
    interval = bootstrap_mean(
        {"a": 0.0, "b": 10.0, "c": 10.0},
        clusters={"a": "seed0", "b": "seed1", "c": "seed1"},
        samples=500,
    )
    assert interval.point == pytest.approx(20 / 3)
    assert interval.blocks == 2


def test_pair_before_clustering_never_pairs_different_opponent_tables():
    interval = paired_bootstrap(
        {"shared": 7.0, "only-left": 999.0},
        {"shared": 2.0, "only-right": -999.0},
        clusters={"shared": "s1", "only-left": "s1", "only-right": "s1"},
        samples=500,
    )
    assert interval.point == 5.0
    assert interval.blocks == 1
    assert math.isnan(interval.low)
    assert interval.p_value is None
