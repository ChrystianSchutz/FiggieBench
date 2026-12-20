"""Anthropic client, via the official SDK.

Claude models are reached through ``anthropic.AsyncAnthropic`` rather than raw HTTP, so
the harness gets the SDK's typed errors, its own retry handling and -- most importantly
for a benchmark -- its exact usage accounting, including cache reads and writes.

Two model-family details matter and are handled here rather than left to the caller:

*Sampling parameters are rejected.* Current Claude models return a 400 for
``temperature`` and ``top_p``. The benchmark's determinism comes from fixed seeds and
fixed prompts, not from ``temperature=0``, so this costs nothing and is recorded in the
run manifest so the difference from other providers is visible.

*Reasoning depth is set with effort, not a token budget.* ``budget_tokens`` is removed
on current models; ``output_config.effort`` is the knob, which is exactly what the
reasoning-budget experiment needs.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, cast

import orjson

from figgiebench.providers.base import (
    DEFAULT_RETRY_ATTEMPTS,
    LLMRequest,
    LLMResponse,
)
from figgiebench.providers.pricing import PriceTable, default_price_table
from figgiebench.telemetry.usage import CallOutcome, TokenUsage

if TYPE_CHECKING:  # pragma: no cover - import cost only matters at runtime
    from anthropic import AsyncAnthropic

__all__ = ["AnthropicClient"]

_TRUNCATED = {"max_tokens", "length"}


class AnthropicClient:
    """Structured-output client for the Anthropic Messages API.

    Attributes:
        effort: Reasoning depth (``low`` .. ``max``). ``None`` leaves the model
            default, which is ``high`` on current models.
    """

    def __init__(
        self,
        *,
        model: str = "claude-opus-5",
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_s: float = 300.0,
        retry_attempts: int = DEFAULT_RETRY_ATTEMPTS,
        effort: str | None = None,
        price_table: PriceTable | None = None,
        client: AsyncAnthropic | None = None,
    ) -> None:
        """Create a client.

        Raises:
            RuntimeError: If the ``anthropic`` extra is not installed.
        """
        self._model = model
        self.effort = effort
        self.retry_attempts = retry_attempts
        self._prices = price_table or default_price_table()
        if client is not None:
            self._client = client
        else:
            try:
                from anthropic import AsyncAnthropic as _AsyncAnthropic  # noqa: PLC0415
            except ImportError as exc:  # pragma: no cover - depends on the install
                msg = (
                    "the Anthropic provider needs the optional dependency: "
                    "install with `uv sync --extra anthropic`"
                )
                raise RuntimeError(msg) from exc
            kwargs: dict[str, Any] = {"timeout": timeout_s, "max_retries": retry_attempts}
            if api_key:
                kwargs["api_key"] = api_key
            if base_url:
                kwargs["base_url"] = base_url
            self._client = _AsyncAnthropic(**kwargs)

    @property
    def provider(self) -> str:
        """Provider name, recorded in the manifest."""
        return "anthropic"

    @property
    def model(self) -> str:
        """Exact model identifier."""
        return self._model

    async def aclose(self) -> None:
        """Close the underlying connection pool."""
        await self._client.close()

    def describe(self) -> dict[str, Any]:
        """Manifest entry for this client."""
        return {
            "provider": "anthropic",
            "model": self._model,
            "effort": self.effort,
            "retry_attempts": self.retry_attempts,
            "sampling": "provider default (temperature and top_p are rejected by "
            "current Claude models)",
            "priced": self._prices.price_for(self._model) is not None,
        }

    async def complete(self, request: LLMRequest) -> LLMResponse:
        """Send one request using the Messages API with a JSON-schema output format.

        Returns:
            The response. Failures come back as an :class:`LLMResponse` carrying a
            failure outcome rather than raising.
        """
        output_config: dict[str, Any] = {
            "format": {"type": "json_schema", "schema": request.schema}
        }
        effort = request.reasoning_effort or self.effort
        if effort:
            output_config["effort"] = effort

        started = time.perf_counter()
        try:
            message = await self._client.messages.create(
                model=self._model,
                max_tokens=request.max_output_tokens,
                system=request.system,
                messages=[{"role": "user", "content": request.user}],
                # The SDK types these as TypedDicts; the schema is built at runtime.
                output_config=cast("Any", output_config),
            )
        except Exception as exc:
            latency_ms = (time.perf_counter() - started) * 1000
            return LLMResponse(
                text="",
                usage=TokenUsage(
                    latency_ms=latency_ms,
                    cost_usd=0.0,
                    outcome=_classify(exc),
                    attempts=self.retry_attempts + 1,
                ),
                finish_reason=f"error: {type(exc).__name__}: {exc}",
            )

        from anthropic.types import TextBlock  # noqa: PLC0415 - optional dependency

        latency_ms = (time.perf_counter() - started) * 1000
        text = "".join(block.text for block in message.content if isinstance(block, TextBlock))
        raw = message.usage
        usage = TokenUsage(
            input_tokens=int(getattr(raw, "input_tokens", 0) or 0),
            cached_input_tokens=int(getattr(raw, "cache_read_input_tokens", 0) or 0),
            cache_write_tokens=int(getattr(raw, "cache_creation_input_tokens", 0) or 0),
            output_tokens=int(getattr(raw, "output_tokens", 0) or 0),
            latency_ms=latency_ms,
            outcome=CallOutcome.OK,
            attempts=1,
        )
        usage = _with(usage, cost=self._prices.cost(self._model, usage))
        if message.stop_reason in _TRUNCATED:
            usage = _with(usage, outcome=CallOutcome.TRUNCATED)
        elif message.stop_reason == "refusal":
            usage = _with(usage, outcome=CallOutcome.PROVIDER_ERROR)

        payload: dict[str, Any] | None = None
        if text:
            try:
                decoded = orjson.loads(text)
                payload = decoded if isinstance(decoded, dict) else None
            except orjson.JSONDecodeError:
                payload = None
        return LLMResponse(
            text=text, payload=payload, usage=usage, finish_reason=message.stop_reason
        )


def _classify(exception: BaseException) -> CallOutcome:
    """Map an SDK exception to a recorded failure mode."""
    name = type(exception).__name__
    if "RateLimit" in name:
        return CallOutcome.RATE_LIMITED
    if "Timeout" in name:
        return CallOutcome.TIMEOUT
    if "NotFound" in name:
        return CallOutcome.UNAVAILABLE_MODEL
    return CallOutcome.PROVIDER_ERROR


def _with(
    usage: TokenUsage,
    *,
    cost: float | object | None = ...,
    outcome: CallOutcome | None = None,
) -> TokenUsage:
    """Return a copy of ``usage`` with cost and/or outcome replaced."""
    return TokenUsage(
        input_tokens=usage.input_tokens,
        cached_input_tokens=usage.cached_input_tokens,
        cache_write_tokens=usage.cache_write_tokens,
        output_tokens=usage.output_tokens,
        reasoning_tokens=usage.reasoning_tokens,
        latency_ms=usage.latency_ms,
        cost_usd=usage.cost_usd if cost is ... else cost,  # type: ignore[arg-type]
        outcome=outcome or usage.outcome,
        attempts=usage.attempts,
    )
