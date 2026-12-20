"""Statistical evaluation of benchmark runs."""

from __future__ import annotations

from figgiebench.evaluation.analysis import (
    AgentSummary,
    Analysis,
    MarketQuality,
    analyze_frames,
    analyze_run,
)
from figgiebench.evaluation.bootstrap import (
    Interval,
    block_means,
    bootstrap_mean,
    holm_adjust,
    paired_bootstrap,
)
from figgiebench.evaluation.calibration import CalibrationReport, score_beliefs
from figgiebench.evaluation.report import render_report

__all__ = [
    "AgentSummary",
    "Analysis",
    "CalibrationReport",
    "Interval",
    "MarketQuality",
    "analyze_frames",
    "analyze_run",
    "block_means",
    "bootstrap_mean",
    "holm_adjust",
    "paired_bootstrap",
    "render_report",
    "score_beliefs",
]
