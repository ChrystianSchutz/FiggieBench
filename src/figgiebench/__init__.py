"""FiggieBench: a reproducible benchmark for LLM agents in Jane Street's Figgie market game."""

from __future__ import annotations

__all__ = ["BENCHMARK_VERSION", "__version__"]

__version__ = "0.5.0"

#: Benchmark methodology version. Bump whenever rules, prompts, market timing,
#: baseline behaviour or the observation schema change (see docs/reproducibility.md).
BENCHMARK_VERSION = "0.4"
