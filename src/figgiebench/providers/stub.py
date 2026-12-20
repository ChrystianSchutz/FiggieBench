"""A scripted client, for tests and for exercising the harness without spending money.

Everything the LLM harness does around a model call -- schema construction, parsing,
coercion, failure classification, cost accounting, illegal-action recording -- is
testable only if a model can be made to return exactly the text a test needs, including
malformed text. That is what this is for.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import orjson

from figgiebench.providers.base import LLMRequest, LLMResponse
from figgiebench.telemetry.usage import CallOutcome, TokenUsage

__all__ = ["StubClient", "scripted"]


class StubClient:
    """Returns pre-scripted responses in order.

    Attributes:
        responses: Either literal response strings or callables taking the request and
            returning one. The last entry repeats once the script is exhausted.
    """

    def __init__(
        self,
        responses: Sequence[str | Callable[[LLMRequest], str]],
        *,
        model: str = "stub-model-v1",
        provider_name: str = "stub",
        usage: TokenUsage | None = None,
        outcome: CallOutcome = CallOutcome.OK,
    ) -> None:
        if not responses:
            msg = "a stub client needs at least one scripted response"
            raise ValueError(msg)
        self._responses = list(responses)
        self._model = model
        self._provider = provider_name
        self._usage = usage or TokenUsage(
            input_tokens=100, output_tokens=20, latency_ms=1.0, cost_usd=0.0
        )
        self._outcome = outcome
        self.calls: list[LLMRequest] = []

    @property
    def provider(self) -> str:
        """Provider name."""
        return self._provider

    @property
    def model(self) -> str:
        """Exact model identifier."""
        return self._model

    async def complete(self, request: LLMRequest) -> LLMResponse:
        """Return the next scripted response."""
        index = min(len(self.calls), len(self._responses) - 1)
        self.calls.append(request)
        scripted_value = self._responses[index]
        text = scripted_value(request) if callable(scripted_value) else scripted_value

        payload: dict[str, Any] | None = None
        try:
            decoded = orjson.loads(text)
            payload = decoded if isinstance(decoded, dict) else None
        except orjson.JSONDecodeError:
            payload = None
        usage = TokenUsage(
            input_tokens=self._usage.input_tokens,
            output_tokens=self._usage.output_tokens,
            latency_ms=self._usage.latency_ms,
            cost_usd=self._usage.cost_usd,
            outcome=self._outcome,
        )
        return LLMResponse(text=text, payload=payload, usage=usage, finish_reason="stop")

    async def aclose(self) -> None:
        """No connections to release."""

    def describe(self) -> dict[str, Any]:
        """Manifest entry."""
        return {"provider": self._provider, "model": self._model, "stub": True}


def scripted(*actions: dict[str, Any]) -> list[str]:
    """Serialise decision dictionaries into scripted response strings."""
    return [orjson.dumps(action).decode() for action in actions]
