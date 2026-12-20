"""Belief scoring."""

from __future__ import annotations

import math

import numpy as np
import pytest

from figgiebench.evaluation.calibration import (
    brier_score,
    expected_calibration_error,
    log_loss,
    score_beliefs,
)

UNIFORM = [0.25, 0.25, 0.25, 0.25]
CERTAIN_CORRECT = [1.0, 0.0, 0.0, 0.0]
CERTAIN_WRONG = [0.0, 0.0, 0.0, 1.0]


def test_uniform_belief_scores_the_reference_values():
    probabilities = np.array([UNIFORM])
    truth = np.array([0])
    assert brier_score(probabilities, truth) == pytest.approx(0.75)
    assert log_loss(probabilities, truth) == pytest.approx(math.log(4))


def test_perfect_belief_scores_zero():
    probabilities = np.array([CERTAIN_CORRECT])
    truth = np.array([0])
    assert brier_score(probabilities, truth) == pytest.approx(0.0)
    assert log_loss(probabilities, truth) == pytest.approx(0.0)


def test_confidently_wrong_is_the_worst_brier_score():
    probabilities = np.array([CERTAIN_WRONG])
    truth = np.array([0])
    assert brier_score(probabilities, truth) == pytest.approx(2.0)
    assert log_loss(probabilities, truth) > 20


def test_log_loss_punishes_ruling_out_the_truth_far_harder_than_brier():
    """Brier saturates at 2; log loss does not, which is why both are reported.

    An agent that drops the true goal suit from 0.1 to 0.001 has made a much worse
    mistake than the Brier score can express.
    """
    truth = np.array([0])
    near_miss = np.array([[0.1, 0.3, 0.3, 0.3]])
    disaster = np.array([[0.001, 0.333, 0.333, 0.333]])

    brier_ratio = brier_score(disaster, truth) / brier_score(near_miss, truth)
    log_ratio = log_loss(disaster, truth) / log_loss(near_miss, truth)
    assert brier_ratio < 1.5
    assert log_ratio > 2.5


def test_empty_input_is_not_an_error():
    empty = np.zeros((0, 4))
    assert math.isnan(brier_score(empty, np.zeros(0, dtype=int)))
    assert math.isnan(log_loss(empty, np.zeros(0, dtype=int)))


class TestCalibrationError:
    def test_a_perfectly_calibrated_forecaster_scores_zero(self):
        rng = np.random.default_rng(5)
        rows = []
        truths = []
        for _ in range(4_000):
            confidence = 0.7
            correct = rng.random() < confidence
            rest = (1 - confidence) / 3
            rows.append([confidence, rest, rest, rest])
            truths.append(0 if correct else 1)
        error, bins = expected_calibration_error(np.array(rows), np.array(truths))
        assert error < 0.03
        assert bins

    def test_overconfidence_shows_up_as_a_positive_gap(self):
        rows = np.array([[0.95, 0.02, 0.02, 0.01]] * 100)
        truths = np.array([0] * 50 + [1] * 50)
        error, bins = expected_calibration_error(rows, truths)
        assert error > 0.4
        assert bins[0].gap > 0


class TestScoreBeliefs:
    def test_reports_every_field(self):
        report = score_beliefs(
            [CERTAIN_CORRECT, UNIFORM],
            [0, 0],
            reference_true_probability=[0.5, 0.5],
            elapsed_fraction=[0.1, 0.9],
            game_ids=["g1", "g1"],
        )
        assert report.predictions == 2
        assert report.accuracy == pytest.approx(1.0)
        assert report.time_to_confidence == pytest.approx(0.1)
        assert report.belief_regret is not None
        assert report.mean_entropy_bits == pytest.approx(1.0)

    def test_regret_is_positive_when_the_agent_is_worse_than_the_reference(self):
        report = score_beliefs(
            [[0.1, 0.3, 0.3, 0.3]],
            [0],
            reference_true_probability=[0.6],
        )
        assert report.belief_regret is not None
        assert report.belief_regret > 0

    def test_regret_is_negative_when_the_agent_beats_the_reference(self):
        report = score_beliefs(
            [[0.9, 0.05, 0.03, 0.02]],
            [0],
            reference_true_probability=[0.4],
        )
        assert report.belief_regret is not None
        assert report.belief_regret < 0

    def test_time_to_confidence_is_none_when_never_confident(self):
        report = score_beliefs(
            [UNIFORM, UNIFORM],
            [0, 0],
            elapsed_fraction=[0.1, 0.9],
            game_ids=["g1", "g1"],
        )
        assert report.time_to_confidence is None

    def test_time_to_confidence_averages_across_games(self):
        report = score_beliefs(
            [CERTAIN_CORRECT, CERTAIN_CORRECT],
            [0, 0],
            elapsed_fraction=[0.2, 0.8],
            game_ids=["g1", "g2"],
        )
        assert report.time_to_confidence == pytest.approx(0.5)

    def test_empty_input_returns_an_empty_report(self):
        assert score_beliefs([], []).predictions == 0
