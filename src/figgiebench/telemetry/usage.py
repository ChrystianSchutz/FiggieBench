"""Token, latency and cost accounting for model calls.

Every LLM call in the benchmark produces a :class:`TokenUsage` record, including
failed ones. Aggregate cost is never estimated from decision counts -- it is summed
from these records, so ``$/game`` on the leaderboard is a measurement rather than a
projection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

__all__ = ["CallOutcome", "TokenUsage", "sum_usage"]


class CallOutcome(StrEnum):
    """How a provider call ended.

    Failure modes are recorded separately so the leaderboard can distinguish a model
    that trades badly from one whose provider was flaky. ``ACCOUNT_LIMITED`` is the one
    failure a run cannot trade through: the key has no credit or allowance left, so
    every remaining call would fail the same way and the run stops rather than
    accumulating games nobody may draw a conclusion from.
    """

    OK = "ok"
    TIMEOUT = "timeout"
    RATE_LIMITED = "rate_limited"
    PROVIDER_ERROR = "provider_error"
    ACCOUNT_LIMITED = "account_limited"
    MALFORMED_JSON = "malformed_json"
    SCHEMA_VIOLATION = "schema_violation"
    TRUNCATED = "truncated"
    UNAVAILABLE_MODEL = "unavailable_model"
    CACHED = "cached"

    @property
    def is_failure(self) -> bool:
        """Whether this outcome prevented a usable decision."""
        return self not in {CallOutcome.OK, CallOutcome.CACHED}


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Resource consumption of a single provider call.

    Attributes:
        input_tokens: Prompt tokens billed at the full input rate.
        cached_input_tokens: Prompt tokens served from a provider-side prompt cache,
            billed at the discounted read rate.
        cache_write_tokens: Prompt tokens written *into* a provider-side cache. These
            are billed at a premium over the base input rate, not at the read rate, so
            they are counted separately: folding them in with cache reads understates
            the cost of a cached prompt by an order of magnitude.
        output_tokens: Completion tokens, including reasoning tokens where the
            provider bills them as output.
        reasoning_tokens: Reasoning tokens, when the provider reports them separately.
        latency_ms: Wall-clock latency of the call.
        cost_usd: Billed cost, or ``None`` for subscription-mode calls where no
            per-call price exists.
        outcome: How the call ended.
        attempts: Transport attempts made, including the successful one.
    """

    input_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float | None = 0.0
    outcome: CallOutcome = CallOutcome.OK
    attempts: int = 1

    @property
    def total_tokens(self) -> int:
        """Input plus output tokens."""
        return (
            self.input_tokens
            + self.cached_input_tokens
            + self.cache_write_tokens
            + self.output_tokens
        )

    def as_dict(self) -> dict[str, object]:
        """JSON-friendly rendering for ``decisions.parquet``."""
        return {
            "input_tokens": self.input_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "output_tokens": self.output_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "latency_ms": self.latency_ms,
            "cost_usd": self.cost_usd,
            "outcome": self.outcome.value,
            "attempts": self.attempts,
        }


@dataclass(slots=True)
class UsageTotals:
    """Mutable accumulator over many calls."""

    calls: int = 0
    failures: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    cost_is_known: bool = True
    outcomes: dict[str, int] = field(default_factory=dict)

    def add(self, usage: TokenUsage) -> None:
        """Fold one call into the totals."""
        self.calls += 1
        self.failures += int(usage.outcome.is_failure)
        self.input_tokens += usage.input_tokens
        self.cached_input_tokens += usage.cached_input_tokens
        self.cache_write_tokens += usage.cache_write_tokens
        self.output_tokens += usage.output_tokens
        self.reasoning_tokens += usage.reasoning_tokens
        self.latency_ms += usage.latency_ms
        if usage.cost_usd is None:
            self.cost_is_known = False
        else:
            self.cost_usd += usage.cost_usd
        self.outcomes[usage.outcome.value] = self.outcomes.get(usage.outcome.value, 0) + 1

    def as_dict(self) -> dict[str, object]:
        """JSON-friendly rendering for run summaries."""
        return {
            "calls": self.calls,
            "failures": self.failures,
            "input_tokens": self.input_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "output_tokens": self.output_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "latency_ms": self.latency_ms,
            "cost_usd": self.cost_usd if self.cost_is_known else None,
            "outcomes": dict(self.outcomes),
        }


def sum_usage(records: list[TokenUsage]) -> UsageTotals:
    """Aggregate a list of call records."""
    totals = UsageTotals()
    for record in records:
        totals.add(record)
    return totals
