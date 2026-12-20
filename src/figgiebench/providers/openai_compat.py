"""Client for any OpenAI-compatible ``/chat/completions`` endpoint.

One adapter covers hosted OpenAI, OpenRouter, and every local server that speaks the
same protocol -- vLLM, llama.cpp's server, LM Studio, Ollama's compatibility layer --
so a locally served open-weight model needs no benchmark-specific integration. That was
a hard requirement: a benchmark only frontier labs can run is not reproducible.

Written against ``httpx`` rather than a vendor SDK because local servers implement the
protocol to varying degrees, and the harness needs to see exactly what came back --
including a missing ``usage`` block -- instead of having it normalised away.
"""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import replace
from typing import Any, ClassVar

import httpx
import orjson
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential

from figgiebench.providers.base import (
    DEFAULT_RETRY_ATTEMPTS,
    AccountLimitError,
    LLMRequest,
    LLMResponse,
    ProviderError,
    ProviderTimeoutError,
    RateLimitedError,
    UnavailableModelError,
)
from figgiebench.providers.pricing import PriceTable, default_price_table
from figgiebench.telemetry.usage import CallOutcome, TokenUsage

__all__ = ["OpenAICompatibleClient"]

_RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


class OpenAICompatibleClient:
    """Structured-output client for an OpenAI-compatible chat endpoint.

    Attributes:
        base_url: Endpoint root, e.g. ``https://api.openai.com/v1`` or
            ``http://localhost:8000/v1``.
        structured_output: ``json_schema`` uses the provider's schema enforcement;
            ``json_object`` asks only for valid JSON; ``prompt`` relies on the system
            prompt alone. Local servers vary, so this is configurable rather than
            assumed.
    """

    _completion_path: ClassVar[str] = "/chat/completions"

    def __init__(
        self,
        *,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        provider_name: str = "openai_compatible",
        timeout_s: float = 120.0,
        retry_attempts: int = DEFAULT_RETRY_ATTEMPTS,
        structured_output: str = "json_schema",
        extra_headers: dict[str, str] | None = None,
        extra_body: dict[str, Any] | None = None,
        price_table: PriceTable | None = None,
        retry_timeouts: bool = True,
        concurrency: int | None = None,
        stream: bool = False,
        retry_unavailable_models: bool = False,
    ) -> None:
        self._model = model
        self._provider = provider_name
        self.base_url = base_url.rstrip("/")
        self.structured_output = structured_output
        self.retry_attempts = retry_attempts
        # A reasoning model given a generous timeout that still hits it is usually
        # thinking, not stalled; retrying repeats the whole wait for the same outcome.
        self.retry_timeouts = retry_timeouts
        self.extra_body = dict(extra_body or {})
        _validate_extra_body(self.extra_body)
        self.timeout_s = timeout_s
        self.stream = stream
        self.retry_unavailable_models = retry_unavailable_models
        if concurrency is not None and concurrency < 1:
            msg = "provider concurrency must be positive"
            raise ValueError(msg)
        self._semaphore = asyncio.Semaphore(concurrency) if concurrency is not None else None
        self._prices = price_table or default_price_table()
        headers = {"Content-Type": "application/json", **(extra_headers or {})}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._client = httpx.AsyncClient(base_url=self.base_url, headers=headers, timeout=timeout_s)

    @property
    def provider(self) -> str:
        """Provider name, recorded in the manifest."""
        return self._provider

    @property
    def model(self) -> str:
        """Exact model identifier."""
        return self._model

    async def aclose(self) -> None:
        """Close the underlying connection pool."""
        await self._client.aclose()

    def describe(self) -> dict[str, Any]:
        """Manifest entry for this client."""
        return {
            "provider": self._provider,
            "model": self._model,
            "base_url": self.base_url,
            "structured_output": self.structured_output,
            "retry_attempts": self.retry_attempts,
            "retry_timeouts": self.retry_timeouts,
            "timeout_s": self.timeout_s,
            "stream": self.stream,
            "retry_unavailable_models": self.retry_unavailable_models,
            "priced": self._prices.price_for(self._model) is not None,
            "extra_body": self.extra_body,
            "pricing_source": self._prices.source,
            "pricing_sha256": self._prices.fingerprint,
        }

    # ------------------------------------------------------------------ call

    async def complete(self, request: LLMRequest) -> LLMResponse:
        """Send one request.

        Transport failures are retried with exponential backoff, always with the same
        prompt and the same sampling parameters. A response that parsed but decided
        badly is never retried.

        Returns:
            The response. Failures come back as an :class:`LLMResponse` carrying a
            failure outcome rather than raising, so one bad call cannot abort a run.
        """
        if self._semaphore is None:
            return await self._complete(request)
        async with self._semaphore:
            return await self._complete(request)

    async def _complete(self, request: LLMRequest) -> LLMResponse:
        """Perform one admitted request, including transport retries."""
        payload = self._payload(request)
        started = time.perf_counter()
        attempts = 0
        uncertain_attempt = False
        uncertain_receipts: list[dict[str, Any]] = []

        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(self.retry_attempts + 1),
                wait=wait_exponential(multiplier=1, min=1, max=20),
                retry=retry_if_exception(self._should_retry),
                reraise=True,
            ):
                with attempt:
                    attempts += 1
                    try:
                        body = await self._post(payload)
                    except ProviderError as exc:
                        uncertain_attempt |= not _known_unbilled_refusal(exc)
                        if not _known_unbilled_refusal(exc):
                            uncertain_receipts.append({"attempt": attempts, **exc.metadata})
                        raise
            latency_ms = (time.perf_counter() - started) * 1000
            response = self._to_response(body, latency_ms, attempts)
            if uncertain_attempt:
                return replace(
                    response,
                    usage=_with_cost(response.usage, None),
                    metadata={
                        **response.metadata,
                        "known_final_attempt_cost_usd": response.usage.cost_usd,
                        "cost_source": "unknown_previous_attempt",
                        "uncertain_attempt_receipts": uncertain_receipts,
                    },
                )
            return response
        except ProviderError as exc:
            latency_ms = (time.perf_counter() - started) * 1000
            return LLMResponse(
                text="",
                usage=TokenUsage(
                    latency_ms=latency_ms,
                    cost_usd=0.0
                    if _known_unbilled_refusal(exc) and not uncertain_attempt
                    else None,
                    outcome=getattr(exc, "outcome", CallOutcome.PROVIDER_ERROR),
                    attempts=attempts,
                ),
                finish_reason=f"error: {exc}",
                metadata={
                    **exc.metadata,
                    "uncertain_attempt_receipts": uncertain_receipts,
                },
            )

    async def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        """One HTTP attempt.

        Raises:
            ProviderTimeoutError: On a transport timeout.
            RateLimitedError: On HTTP 429.
            AccountLimitError: On HTTP 402, or on the 403 that OpenRouter returns when
                a key has exhausted its credit or spend limit.
            UnavailableModelError: On HTTP 404.
            ProviderError: On any other failure.
        """
        receipt: dict[str, Any] = {}
        response: httpx.Response | None = None
        try:
            # httpx timeouts bound inactivity. Keep-alive bytes must not extend an
            # attempt indefinitely; the outer deadline also bounds the whole body.
            async with asyncio.timeout(self.timeout_s):
                request = self._client.build_request("POST", self._completion_path, json=payload)
                response = await self._client.send(request, stream=True)
                receipt = {
                    "response_id": response.headers.get("x-generation-id"),
                    "request_id": response.headers.get("x-request-id"),
                    "http_status": response.status_code,
                }
                await response.aread()
        except (TimeoutError, httpx.TimeoutException) as exc:
            message = (
                "absolute attempt deadline exceeded" if isinstance(exc, TimeoutError) else str(exc)
            )
            raise ProviderTimeoutError(message, metadata=receipt) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(str(exc), metadata=receipt) from exc
        finally:
            if response is not None:
                await response.aclose()

        if response.status_code == 429:
            raise RateLimitedError(_detail(response))
        if response.status_code == 402 or (
            response.status_code == 403 and _is_account_limit(response.text)
        ):
            raise AccountLimitError(_detail(response))
        if response.status_code == 404:
            raise UnavailableModelError(_detail(response))
        if response.status_code in _RETRYABLE_STATUS or response.status_code >= 500:
            raise ProviderError(_detail(response), metadata=receipt)
        if response.status_code >= 400:
            # A 4xx that is not rate limiting or a missing model is a bad request:
            # retrying it identically would only waste the budget.
            raise _NonRetryableError(_detail(response))
        try:
            decoded = (
                _decode_sse(response.text)
                if "text/event-stream" in response.headers.get("content-type", "")
                else response.json()
            )
        except ValueError as exc:
            # A 200 carrying something that is not JSON is a proxy or gateway failure.
            # Letting it escape would lose the usage record for a call that was billed.
            raise ProviderError(f"HTTP 200 with a non-JSON body: {exc}", metadata=receipt) from exc
        if not isinstance(decoded, dict):
            raise ProviderError(
                f"HTTP 200 with a non-object body: {type(decoded).__name__}", metadata=receipt
            )
        result: dict[str, Any] = decoded
        if not result.get("id") and receipt.get("response_id"):
            result["id"] = receipt["response_id"]
        result["_request_id"] = receipt.get("request_id")
        return result

    def _should_retry(self, exception: BaseException) -> bool:
        """Retry policy for this client: transport failures, timeouts only if enabled."""
        if isinstance(exception, ProviderTimeoutError) and not self.retry_timeouts:
            return False
        if isinstance(exception, UnavailableModelError):
            return self.retry_unavailable_models
        return _is_retryable(exception)

    # --------------------------------------------------------------- payload

    def _payload(self, request: LLMRequest) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.user},
            ],
            "max_completion_tokens": request.max_output_tokens,
            **self.extra_body,
        }
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.top_p is not None:
            payload["top_p"] = request.top_p
        if request.reasoning_effort is not None:
            payload["reasoning_effort"] = request.reasoning_effort

        if self.structured_output == "json_schema":
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": request.schema_name,
                    "strict": True,
                    "schema": request.schema,
                },
            }
        elif self.structured_output == "json_object":
            payload["response_format"] = {"type": "json_object"}
        if self.stream:
            payload.update(stream=True, stream_options={"include_usage": True})
        return payload

    def _to_response(self, body: dict[str, Any], latency_ms: float, attempts: int) -> LLMResponse:
        """Read one response body defensively.

        Endpoints behind a proxy do not always return the shape they promise, and a
        surprising body must degrade to a recorded failure rather than an exception:
        an exception here would lose the usage record for a call that was billed.
        """
        choices = body.get("choices")
        first = choices[0] if isinstance(choices, list) and choices else {}
        if not isinstance(first, dict):
            first = {}
        message = first.get("message")
        text = (message.get("content") if isinstance(message, dict) else None) or ""
        finish_reason = first.get("finish_reason")

        raw_usage = body.get("usage")
        if not isinstance(raw_usage, dict):
            raw_usage = {}
        details = raw_usage.get("prompt_tokens_details")
        details = details if isinstance(details, dict) else {}
        completion_details = raw_usage.get("completion_tokens_details")
        completion_details = completion_details if isinstance(completion_details, dict) else {}
        cached = int(details.get("cached_tokens") or 0)
        cache_write = int(details.get("cache_write_tokens") or 0)
        prompt_tokens = int(raw_usage.get("prompt_tokens") or 0)

        usage = TokenUsage(
            input_tokens=max(0, prompt_tokens - cached),
            cached_input_tokens=cached,
            cache_write_tokens=cache_write,
            output_tokens=int(raw_usage.get("completion_tokens") or 0),
            reasoning_tokens=int(completion_details.get("reasoning_tokens") or 0),
            latency_ms=latency_ms,
            outcome=CallOutcome.OK,
            attempts=attempts,
        )
        # OpenRouter reports the amount actually charged in every non-streaming
        # response. Prefer that over a static price table: it includes routing,
        # temporary discounts, cache pricing and per-request charges.
        reported_cost = raw_usage.get("cost")
        valid_reported_cost = (
            isinstance(reported_cost, int | float)
            and not isinstance(reported_cost, bool)
            and math.isfinite(reported_cost)
            and reported_cost >= 0
        )
        cost = (
            float(reported_cost)
            if valid_reported_cost and reported_cost is not None
            else (
                self._prices.cost(self._model, usage)
                if reported_cost is None
                and "prompt_tokens" in raw_usage
                and "completion_tokens" in raw_usage
                else None
            )
        )
        usage = _with_cost(usage, cost)
        provider_error = body.get("error")
        missing_choices = not isinstance(choices, list) or not choices
        if provider_error or missing_choices:
            code = str(provider_error.get("code", "")) if isinstance(provider_error, dict) else ""
            outcome = {
                "408": CallOutcome.TIMEOUT,
                "504": CallOutcome.TIMEOUT,
                "429": CallOutcome.RATE_LIMITED,
                "402": CallOutcome.ACCOUNT_LIMITED,
                "404": CallOutcome.UNAVAILABLE_MODEL,
            }.get(code, CallOutcome.PROVIDER_ERROR)
            usage = _with_outcome(usage, outcome)
            finish_reason = f"error: provider returned {code or 'no usable choices'}"
        elif finish_reason in {"length", "max_tokens"}:
            usage = _with_outcome(usage, CallOutcome.TRUNCATED)
        elif not text and usage.output_tokens > 0:
            # A reasoning model that spends its whole completion allowance thinking
            # returns an empty answer, and some providers still call that a clean
            # stop. Recording it as malformed JSON would blame the model for a budget
            # the harness set, so it is classified by what actually happened.
            usage = _with_outcome(usage, CallOutcome.TRUNCATED)

        payload: dict[str, Any] | None = None
        if text:
            try:
                decoded = orjson.loads(text)
                payload = decoded if isinstance(decoded, dict) else None
            except orjson.JSONDecodeError:
                payload = None
        return LLMResponse(
            text=text,
            payload=payload,
            usage=usage,
            finish_reason=finish_reason,
            metadata={
                "provider_error": provider_error,
                "missing_choices": missing_choices,
                "response_id": body.get("id"),
                "request_id": body.get("_request_id"),
                "model": body.get("model"),
                "provider": body.get("provider"),
                **({"raw_sse": body["_raw_sse"]} if "_raw_sse" in body else {}),
                "cost_source": "provider_reported"
                if valid_reported_cost
                else "static_estimate"
                if cost is not None
                else "unknown",
            },
        )


class _NonRetryableError(ProviderError):
    """A 4xx that identical retries cannot fix, such as a malformed request."""


def _validate_extra_body(body: dict[str, Any]) -> None:
    reserved = {
        "model",
        "messages",
        "max_tokens",
        "max_completion_tokens",
        "response_format",
        "stream",
        "stream_options",
        "n",
        "best_of",
    }
    if conflicts := reserved.intersection(body):
        msg = (
            "extra_body cannot override request identity, output bounds or shape: "
            f"{sorted(conflicts)}"
        )
        raise ValueError(msg)


def _known_unbilled_refusal(exception: BaseException) -> bool:
    """A definitive request refusal, rather than an uncertain upstream completion."""
    return isinstance(
        exception, (RateLimitedError, AccountLimitError, UnavailableModelError, _NonRetryableError)
    )


def _is_retryable(exception: BaseException) -> bool:
    """Retry transport and capacity failures; never retry a bad request."""
    return isinstance(exception, ProviderError) and not isinstance(
        exception, (_NonRetryableError, UnavailableModelError, AccountLimitError)
    )


_ACCOUNT_LIMIT_MARKERS = ("key limit exceeded", "credit", "quota", "insufficient funds")


def _is_account_limit(body: str) -> bool:
    """Whether a 403 body is an account/credit refusal rather than a permission one.

    A 403 is otherwise a legitimate authorisation failure for one request. OpenRouter
    reuses it for an exhausted key, which is fatal for the whole run, so the two are
    told apart by the message rather than by the status alone.
    """
    lowered = body.lower()
    return any(marker in lowered for marker in _ACCOUNT_LIMIT_MARKERS)


def _detail(response: httpx.Response) -> str:
    """Short, log-safe description of an HTTP failure."""
    return f"HTTP {response.status_code}: {response.text[:300]}"


def _with_cost(usage: TokenUsage, cost: float | None) -> TokenUsage:
    """Attach a computed cost to a usage record."""
    return TokenUsage(
        input_tokens=usage.input_tokens,
        cached_input_tokens=usage.cached_input_tokens,
        cache_write_tokens=usage.cache_write_tokens,
        output_tokens=usage.output_tokens,
        reasoning_tokens=usage.reasoning_tokens,
        latency_ms=usage.latency_ms,
        cost_usd=cost,
        outcome=usage.outcome,
        attempts=usage.attempts,
    )


def _decode_sse(text: str) -> dict[str, Any]:
    """Assemble one SSE completion, retaining usage, errors and the original frames."""
    body: dict[str, Any] = {"_raw_sse": text}
    content: list[str] = []
    finish: str | None = None
    done = False
    for event in _sse_events(text):
        if event == "[DONE]":
            done = True
            break
        try:
            chunk = orjson.loads(event)
        except orjson.JSONDecodeError:
            body["error"] = {"message": "invalid JSON in an SSE event"}
            continue
        if not isinstance(chunk, dict):
            body["error"] = {"message": "non-object SSE event"}
            continue
        for key in ("id", "model", "provider", "usage", "error"):
            if chunk.get(key) is not None:
                body[key] = chunk[key]
        choices = chunk.get("choices")
        first = choices[0] if isinstance(choices, list) and choices else {}
        if not isinstance(first, dict):
            continue
        delta = first.get("delta") or {}
        piece = delta.get("content") if isinstance(delta, dict) else None
        if isinstance(piece, str):
            content.append(piece)
        if first.get("finish_reason") is not None:
            finish = first["finish_reason"]
    if not done:
        body.setdefault("error", {"message": "SSE stream ended without DONE"})
    if finish is not None or content:
        body["choices"] = [{"message": {"content": "".join(content)}, "finish_reason": finish}]
    return body


def _sse_events(text: str) -> list[str]:
    """Read SSE data fields, including multi-line events and keepalive comments."""
    frames: list[str] = []
    events: list[str] = []
    for line in text.splitlines():
        if not line and frames:
            events.append("\n".join(frames))
            frames = []
        elif line.startswith("data:"):
            frames.append(line[5:].removeprefix(" "))
    if frames:
        events.append("\n".join(frames))
    return events


def _with_outcome(usage: TokenUsage, outcome: CallOutcome) -> TokenUsage:
    """Replace the outcome on a usage record."""
    return TokenUsage(
        input_tokens=usage.input_tokens,
        cached_input_tokens=usage.cached_input_tokens,
        cache_write_tokens=usage.cache_write_tokens,
        output_tokens=usage.output_tokens,
        reasoning_tokens=usage.reasoning_tokens,
        latency_ms=usage.latency_ms,
        cost_usd=usage.cost_usd,
        outcome=outcome,
        attempts=usage.attempts,
    )
