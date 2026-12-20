"""Provider-agnostic model calls.

The engine knows nothing about providers, and the agent knows only this interface.
Everything provider-specific -- endpoint shape, structured-output syntax, usage field
names -- lives behind :class:`LLMClient`.

Retries are transport-only and deterministic. A response that parsed but decided badly
is never retried: that would silently resample until a model got lucky, and would make
the benchmark measure the harness rather than the model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import orjson

from figgiebench.telemetry.hashing import sha256_text
from figgiebench.telemetry.usage import CallOutcome, TokenUsage

__all__ = [
    "DEFAULT_RETRY_ATTEMPTS",
    "AccountLimitError",
    "LLMClient",
    "LLMRequest",
    "LLMResponse",
    "ProviderError",
    "ProviderTimeoutError",
    "RateLimitedError",
    "UnavailableModelError",
]

DEFAULT_RETRY_ATTEMPTS = 2
"""Transport retries per call, in addition to the first attempt."""


class ProviderError(RuntimeError):
    """A provider call failed in a way the harness should record, not crash on."""

    outcome: CallOutcome = CallOutcome.PROVIDER_ERROR

    def __init__(self, message: str = "", *, metadata: dict[str, Any] | None = None) -> None:
        self.metadata = dict(metadata or {})
        super().__init__(message)


class RateLimitedError(ProviderError):
    """The provider rejected the call for rate reasons."""

    outcome = CallOutcome.RATE_LIMITED


class ProviderTimeoutError(ProviderError):
    """The provider did not respond in time."""

    outcome = CallOutcome.TIMEOUT


class UnavailableModelError(ProviderError):
    """The requested model does not exist or is not accessible."""

    outcome = CallOutcome.UNAVAILABLE_MODEL


class AccountLimitError(ProviderError):
    """The account, not the model, refused the call: no credit or allowance left.

    Distinct from :class:`RateLimitedError`, which clears on its own. This one does
    not: every subsequent call in the run fails identically, so the runner stops
    instead of spending wall-clock time filling a result directory with games whose
    seats never actually played.
    """

    outcome = CallOutcome.ACCOUNT_LIMITED


@dataclass(frozen=True, slots=True)
class LLMRequest:
    """One structured-output request.

    Attributes:
        system: System prompt. Versioned and hashed; part of the benchmark.
        user: The serialised observation.
        schema: JSON schema the response must satisfy.
        schema_name: Name for providers that require one.
        max_output_tokens: Output cap, including reasoning tokens where they are
            billed as output.
        temperature: Sampling temperature; ``None`` leaves the provider default.
        top_p: Nucleus sampling parameter.
        reasoning_effort: Provider-native reasoning budget, when supported.
        cache_key: Stable identity of this request, used by the replay cache.
    """

    system: str
    user: str
    schema: dict[str, Any]
    schema_name: str = "figgie_decision"
    max_output_tokens: int = 512
    temperature: float | None = 0.0
    top_p: float | None = None
    reasoning_effort: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def cache_key(self) -> str:
        """Content hash of everything that could change the response.

        The schema is part of that identity, not just its name: the same observation
        asked with a belief field and without one is a different question, and a cached
        answer to one is not an answer to the other.
        """
        return sha256_text(
            "\x1f".join(
                [
                    self.system,
                    self.user,
                    self.schema_name,
                    orjson.dumps(self.schema, option=orjson.OPT_SORT_KEYS).decode(),
                    str(self.max_output_tokens),
                    str(self.temperature),
                    str(self.top_p),
                    str(self.reasoning_effort),
                ]
            )
        )

    @property
    def prompt_hash(self) -> str:
        """Hash of the system prompt alone, recorded for prompt versioning."""
        return sha256_text(self.system)


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """One model response, successful or not.

    Attributes:
        text: Raw text as returned, before any parsing.
        payload: Decoded JSON object when the provider returned one directly.
        usage: Tokens, latency, cost and outcome.
        finish_reason: Provider-reported stop reason, used to detect truncation.
    """

    text: str
    payload: dict[str, Any] | None = None
    usage: TokenUsage = field(default_factory=TokenUsage)
    finish_reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def truncated(self) -> bool:
        """Whether the provider stopped because of the output cap."""
        return self.finish_reason in {"length", "max_tokens", "max_output_tokens"}


@runtime_checkable
class LLMClient(Protocol):
    """What an agent needs from a provider."""

    @property
    def provider(self) -> str:
        """Provider name, recorded in the manifest."""
        ...

    @property
    def model(self) -> str:
        """Exact model identifier. Never a family name like "Claude"."""
        ...

    async def complete(self, request: LLMRequest) -> LLMResponse:
        """Send one request, returning a response even on failure."""
        ...

    async def aclose(self) -> None:
        """Release connections."""
        ...

    def describe(self) -> dict[str, Any]:
        """Manifest entry: provider, exact model, sampling parameters."""
        ...
