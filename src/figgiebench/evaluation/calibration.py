"""Scoring beliefs about the goal suit.

This is where the benchmark separates *made money* from *understood the game*. An
agent can profit by market making without ever forming a view, and it can hold a
correct view and still lose to bad execution. Scoring the stated belief directly makes
those two failure modes distinguishable.

Everything here scores a distribution over four suits against the one that actually
paid, and is comparable across agents because every agent is asked the same question at
the same points in the round.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "CalibrationBin",
    "CalibrationReport",
    "brier_score",
    "expected_calibration_error",
    "log_loss",
    "score_beliefs",
]

_EPSILON = 1e-12
"""Floor applied before taking a logarithm, so one confident mistake is finite."""


def brier_score(probabilities: np.ndarray, truth_index: np.ndarray) -> float:
    """Multi-class Brier score, averaged over predictions.

    Ranges from 0 (perfect) to 2 (confidently wrong). A uniform belief over four suits
    scores 0.75, which is the number any agent must beat to be doing inference at all.
    """
    if probabilities.size == 0:
        return float("nan")
    truth = np.zeros_like(probabilities)
    truth[np.arange(len(truth_index)), truth_index] = 1.0
    return float(np.mean(np.sum((probabilities - truth) ** 2, axis=1)))


def log_loss(probabilities: np.ndarray, truth_index: np.ndarray) -> float:
    """Negative log likelihood of the true goal suit, in nats.

    Punishes confident errors far harder than the Brier score, which is the point:
    an agent that puts 0.99 on the wrong suit has made a different kind of mistake
    from one that was merely uncertain. A uniform belief scores ``ln 4 = 1.386``.
    """
    if probabilities.size == 0:
        return float("nan")
    picked = probabilities[np.arange(len(truth_index)), truth_index]
    return float(-np.mean(np.log(np.clip(picked, _EPSILON, 1.0))))


@dataclass(frozen=True, slots=True)
class CalibrationBin:
    """One reliability-diagram bucket."""

    lower: float
    upper: float
    count: int
    mean_confidence: float
    accuracy: float

    @property
    def gap(self) -> float:
        """Confidence minus accuracy; positive means overconfident."""
        return self.mean_confidence - self.accuracy


def expected_calibration_error(
    probabilities: np.ndarray, truth_index: np.ndarray, *, bins: int = 10
) -> tuple[float, list[CalibrationBin]]:
    """Top-label expected calibration error and its reliability bins.

    Buckets predictions by the confidence assigned to the most likely suit and compares
    that to how often the most likely suit was right.
    """
    if probabilities.size == 0:
        return float("nan"), []
    confidence = probabilities.max(axis=1)
    predicted = probabilities.argmax(axis=1)
    correct = (predicted == truth_index).astype(np.float64)

    edges = np.linspace(0.0, 1.0, bins + 1)
    report: list[CalibrationBin] = []
    error = 0.0
    for index in range(bins):
        low, high = edges[index], edges[index + 1]
        mask = (confidence > low) & (confidence <= high) if index else (confidence <= high)
        count = int(mask.sum())
        if count == 0:
            continue
        mean_confidence = float(confidence[mask].mean())
        accuracy = float(correct[mask].mean())
        error += count / len(confidence) * abs(mean_confidence - accuracy)
        report.append(
            CalibrationBin(
                lower=float(low),
                upper=float(high),
                count=count,
                mean_confidence=mean_confidence,
                accuracy=accuracy,
            )
        )
    return error, report


@dataclass(slots=True)
class CalibrationReport:
    """Belief quality for one agent.

    Attributes:
        predictions: How many beliefs were scored.
        brier: Mean Brier score; lower is better, 0.75 is uniform.
        log_loss: Mean negative log likelihood; 1.386 is uniform.
        accuracy: Share of beliefs whose most likely suit was the goal suit.
        ece: Top-label expected calibration error.
        bins: Reliability-diagram buckets.
        belief_regret: Mean log loss minus that of the exact hand-only Bayesian
            posterior on the same information. Positive means the agent is worse than
            the arithmetic it could have done; negative means it extracted something
            from order flow that the hand alone does not contain.
        time_to_confidence: Mean fraction of the round elapsed before the agent first
            put at least ``confidence_threshold`` on the true goal suit. ``None`` when
            it never did.
        confidence_threshold: The threshold used above.
        mean_entropy_bits: Average entropy of the reported beliefs; 2.0 is uniform.
    """

    predictions: int = 0
    brier: float = float("nan")
    log_loss: float = float("nan")
    accuracy: float = float("nan")
    ece: float = float("nan")
    bins: list[CalibrationBin] = field(default_factory=list)
    belief_regret: float | None = None
    time_to_confidence: float | None = None
    confidence_threshold: float = 0.75
    mean_entropy_bits: float = float("nan")

    def as_dict(self) -> dict[str, object]:
        """JSON-friendly rendering."""
        return {
            "predictions": self.predictions,
            "brier": _round(self.brier),
            "log_loss": _round(self.log_loss),
            "accuracy": _round(self.accuracy),
            "ece": _round(self.ece),
            "belief_regret": _round(self.belief_regret),
            "time_to_confidence": _round(self.time_to_confidence),
            "confidence_threshold": self.confidence_threshold,
            "mean_entropy_bits": _round(self.mean_entropy_bits),
            "bins": [
                {
                    "lower": b.lower,
                    "upper": b.upper,
                    "count": b.count,
                    "mean_confidence": _round(b.mean_confidence),
                    "accuracy": _round(b.accuracy),
                }
                for b in self.bins
            ],
        }


def _round(value: float | None, digits: int = 4) -> float | None:
    """Round for JSON output, mapping ``None`` and NaN to ``None``."""
    if value is None or np.isnan(value):
        return None
    return round(float(value), digits)


def score_beliefs(
    probabilities: Sequence[Sequence[float]],
    truth_index: Sequence[int],
    *,
    reference_true_probability: Sequence[float] | None = None,
    elapsed_fraction: Sequence[float] | None = None,
    game_ids: Sequence[str] | None = None,
    confidence_threshold: float = 0.75,
    bins: int = 10,
) -> CalibrationReport:
    """Score a set of stated beliefs.

    Args:
        probabilities: One length-4 distribution per prediction, in canonical suit
            order.
        truth_index: Canonical index of the true goal suit for each prediction.
        reference_true_probability: Probability the exact hand-only posterior gave the
            true goal suit, used for belief regret.
        elapsed_fraction: Fraction of the round elapsed at each prediction, used for
            time-to-confidence.
        game_ids: Game each prediction came from; time-to-confidence is computed per
            game and then averaged.
        confidence_threshold: Threshold for time-to-confidence.
        bins: Reliability-diagram bucket count.
    """
    matrix = np.asarray(probabilities, dtype=np.float64)
    if matrix.ndim != 2 or matrix.size == 0:
        return CalibrationReport(confidence_threshold=confidence_threshold)
    truth = np.asarray(truth_index, dtype=np.int64)

    ece, bin_report = expected_calibration_error(matrix, truth, bins=bins)
    true_probability = matrix[np.arange(len(truth)), truth]
    with np.errstate(divide="ignore", invalid="ignore"):
        entropies = -np.sum(np.where(matrix > 0, matrix * np.log2(matrix), 0.0), axis=1)

    regret: float | None = None
    if reference_true_probability is not None:
        reference = np.asarray(reference_true_probability, dtype=np.float64)
        usable = ~np.isnan(reference)
        if usable.any():
            agent_loss = -np.log(np.clip(true_probability[usable], _EPSILON, 1.0))
            reference_loss = -np.log(np.clip(reference[usable], _EPSILON, 1.0))
            regret = float(np.mean(agent_loss - reference_loss))

    return CalibrationReport(
        predictions=int(matrix.shape[0]),
        brier=brier_score(matrix, truth),
        log_loss=log_loss(matrix, truth),
        accuracy=float(np.mean(matrix.argmax(axis=1) == truth)),
        ece=ece,
        bins=bin_report,
        belief_regret=regret,
        time_to_confidence=_time_to_confidence(
            true_probability, elapsed_fraction, game_ids, confidence_threshold
        ),
        confidence_threshold=confidence_threshold,
        mean_entropy_bits=float(np.mean(entropies)),
    )


def _time_to_confidence(
    true_probability: np.ndarray,
    elapsed_fraction: Sequence[float] | None,
    game_ids: Sequence[str] | None,
    threshold: float,
) -> float | None:
    """Mean elapsed fraction at which the agent first became confident, per game."""
    if elapsed_fraction is None or game_ids is None:
        return None
    elapsed = np.asarray(elapsed_fraction, dtype=np.float64)
    if elapsed.size != true_probability.size:
        return None
    first: dict[str, float] = {}
    for probability, moment, game in zip(true_probability, elapsed, game_ids, strict=True):
        if probability >= threshold and game not in first:
            first[game] = float(moment)
    if not first:
        return None
    return float(np.mean(list(first.values())))
