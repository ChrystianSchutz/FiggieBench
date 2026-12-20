"""A successful retry cannot erase an earlier potentially billed completion."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from figgiebench.providers.base import (
    AccountLimitError,
    LLMRequest,
    ProviderError,
    ProviderTimeoutError,
    RateLimitedError,
    UnavailableModelError,
)
from figgiebench.providers.openai_compat import OpenAICompatibleClient


@pytest.mark.parametrize(
    "error", [ProviderError("gateway failed"), ProviderTimeoutError("timeout")]
)
async def test_ambiguous_terminal_failure_has_unknown_billing(monkeypatch, error):
    client = OpenAICompatibleClient(model="test", retry_attempts=0)

    async def post(_):
        raise error

    monkeypatch.setattr(client, "_post", post)
    try:
        response = await client.complete(LLMRequest(system="x", user="y", schema={}))
    finally:
        await client.aclose()
    assert response.usage.cost_usd is None


@pytest.mark.parametrize(
    "error",
    [AccountLimitError("no credit"), RateLimitedError("capacity"), UnavailableModelError("404")],
)
async def test_definitive_refusal_is_not_charged(monkeypatch, error):
    client = OpenAICompatibleClient(model="test", retry_attempts=0)

    async def post(_):
        raise error

    monkeypatch.setattr(client, "_post", post)
    try:
        response = await client.complete(LLMRequest(system="x", user="y", schema={}))
    finally:
        await client.aclose()
    assert response.usage.cost_usd == 0


@pytest.mark.parametrize("ambiguous", [True, False])
async def test_successful_retry_keeps_prior_billing_uncertainty(monkeypatch, ambiguous):
    client = OpenAICompatibleClient(model="test", retry_attempts=1)
    count = 0

    async def post(_):
        nonlocal count
        count += 1
        if count == 1:
            if ambiguous:
                raise ProviderError("connection lost after sending request")
            raise RateLimitedError("request refused")
        return {
            "choices": [{"message": {"content": '{"action":{"type":"pass"}}'}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "cost": 0.04},
        }

    monkeypatch.setattr(client, "_post", post)
    try:
        response = await client.complete(LLMRequest(system="x", user="y", schema={}))
    finally:
        await client.aclose()
    assert response.text
    assert response.usage.attempts == 2
    if ambiguous:
        assert response.usage.cost_usd is None
        assert response.metadata["known_final_attempt_cost_usd"] == pytest.approx(0.04)
    else:
        assert response.usage.cost_usd == pytest.approx(0.04)


@pytest.mark.parametrize("cost", [-1, float("nan"), float("inf"), True])
async def test_invalid_reported_charge_is_unknown_even_with_a_static_price(cost):
    client = OpenAICompatibleClient(model="claude-opus-5")
    try:
        response = client._to_response(
            {
                "choices": [{"message": {"content": "{}"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10, "cost": cost},
            },
            latency_ms=1,
            attempts=1,
        )
    finally:
        await client.aclose()
    assert response.usage.cost_usd is None
    assert response.metadata["cost_source"] == "unknown"


@pytest.mark.parametrize("failure", ["timeout", "invalid_json"])
async def test_headers_survive_body_failure_and_allow_ledger_lookup(failure):
    class BrokenBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            if failure == "timeout":
                raise httpx.ReadTimeout("body stalled")
            yield b"not JSON"

    async def handler(request):
        return httpx.Response(
            200,
            headers={"x-generation-id": "gen-test-receipt", "x-request-id": "req-test"},
            stream=BrokenBody(),
        )

    client = OpenAICompatibleClient(model="test", retry_attempts=0)
    await client._client.aclose()
    client._client = httpx.AsyncClient(
        base_url="https://example.invalid/v1", transport=httpx.MockTransport(handler)
    )
    try:
        response = await client.complete(LLMRequest(system="x", user="y", schema={}))
    finally:
        await client.aclose()
    assert response.usage.cost_usd is None
    assert response.metadata["response_id"] == "gen-test-receipt"
    assert response.metadata["request_id"] == "req-test"
    assert response.metadata["uncertain_attempt_receipts"][0]["http_status"] == 200


async def test_keepalive_bytes_do_not_extend_the_absolute_attempt_deadline():
    class KeepAlive(httpx.AsyncByteStream):
        async def __aiter__(self):
            while True:
                await asyncio.sleep(0.003)
                yield b" "

    async def handler(request):
        return httpx.Response(200, headers={"x-generation-id": "gen-slow"}, stream=KeepAlive())

    client = OpenAICompatibleClient(model="test", timeout_s=0.03, retry_attempts=0)
    await client._client.aclose()
    client._client = httpx.AsyncClient(
        base_url="https://example.invalid/v1", transport=httpx.MockTransport(handler)
    )
    try:
        response = await asyncio.wait_for(
            client.complete(LLMRequest(system="x", user="y", schema={})), timeout=2
        )
    finally:
        await client.aclose()
    assert response.usage.outcome.value == "timeout"
    assert response.usage.cost_usd is None
    assert response.metadata["response_id"] == "gen-slow"
    assert response.finish_reason is not None
    assert "absolute attempt deadline" in response.finish_reason
