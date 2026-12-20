"""OpenAI-compatible response parsing used by OpenRouter and local servers."""

from __future__ import annotations

import pytest

from figgiebench.providers.base import (
    AccountLimitError,
    ProviderError,
    UnavailableModelError,
)
from figgiebench.providers.openai_compat import (
    OpenAICompatibleClient,
    _is_account_limit,
    _is_retryable,
)
from figgiebench.telemetry.usage import CallOutcome


def test_unavailable_model_is_not_retried_but_transient_provider_error_is():
    assert not _is_retryable(UnavailableModelError("missing or policy-blocked"))
    assert _is_retryable(ProviderError("temporary upstream failure"))


@pytest.mark.parametrize(
    "error, expected",
    [
        (None, CallOutcome.PROVIDER_ERROR),
        ({"code": 408, "message": "upstream timed out"}, CallOutcome.TIMEOUT),
        ({"code": "429"}, CallOutcome.RATE_LIMITED),
        ({"code": 503}, CallOutcome.PROVIDER_ERROR),
        ({"code": 504}, CallOutcome.TIMEOUT),
    ],
)
async def test_http_200_without_choices_is_a_provider_failure_with_unknown_cost(error, expected):
    client = OpenAICompatibleClient(model="unknown", base_url="https://example.invalid/v1")
    try:
        response = client._to_response(
            {"id": "generation-receipt", "error": error}, latency_ms=120000, attempts=1
        )
    finally:
        await client.aclose()
    assert response.usage.outcome == expected
    assert response.usage.cost_usd is None
    assert response.metadata["response_id"] == "generation-receipt"
    assert response.metadata["missing_choices"]
    assert response.metadata["provider_error"] == error


async def test_http_200_provider_error_preserves_an_explicit_zero_charge():
    client = OpenAICompatibleClient(model="unknown", base_url="https://example.invalid/v1")
    try:
        response = client._to_response(
            {"error": {"code": 408}, "usage": {"cost": 0}}, latency_ms=120000, attempts=1
        )
    finally:
        await client.aclose()
    assert response.usage.outcome == CallOutcome.TIMEOUT
    assert response.usage.cost_usd == 0


@pytest.mark.asyncio
async def test_openrouter_reported_cost_and_cache_usage_are_preserved():
    client = OpenAICompatibleClient(
        model="vendor/new-model",
        base_url="https://example.invalid/v1",
        provider_name="openrouter",
    )
    try:
        response = client._to_response(
            {
                "choices": [
                    {
                        "message": {"content": '{"action":{"type":"pass"}}'},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 8,
                    "cost": 0.001234,
                    "prompt_tokens_details": {
                        "cached_tokens": 20,
                        "cache_write_tokens": 30,
                    },
                },
            },
            latency_ms=12.0,
            attempts=1,
        )
    finally:
        await client.aclose()

    assert response.usage.input_tokens == 100
    assert response.usage.cached_input_tokens == 20
    assert response.usage.cache_write_tokens == 30
    assert response.usage.cost_usd == pytest.approx(0.001234)


@pytest.mark.asyncio
async def test_static_price_table_remains_the_fallback_without_reported_cost():
    client = OpenAICompatibleClient(
        model="unknown-model",
        base_url="https://example.invalid/v1",
    )
    try:
        response = client._to_response(
            {
                "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            },
            latency_ms=1.0,
            attempts=1,
        )
    finally:
        await client.aclose()

    assert response.usage.cost_usd is None


def test_account_limit_is_not_retried():
    assert not _is_retryable(AccountLimitError("Key limit exceeded (total limit)"))


@pytest.mark.asyncio
async def test_missing_usage_cannot_become_a_free_call_for_a_priced_model():
    client = OpenAICompatibleClient(model="claude-opus-5", base_url="https://example.invalid/v1")
    try:
        response = client._to_response(
            {"choices": [{"message": {"content": "{}"}}]}, latency_ms=1, attempts=1
        )
    finally:
        await client.aclose()
    assert response.usage.cost_usd is None
    assert response.metadata["cost_source"] == "unknown"


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ('{"error":{"message":"Key limit exceeded (total limit)","code":403}}', True),
        ('{"error":{"message":"Insufficient credits","code":403}}', True),
        ('{"error":{"message":"Not allowed to use this model","code":403}}', False),
    ],
)
def test_account_limit_is_told_apart_from_an_ordinary_forbidden(body, expected):
    assert _is_account_limit(body) is expected


@pytest.mark.asyncio
async def test_an_empty_answer_that_spent_its_budget_thinking_is_truncated_not_malformed():
    """A reasoning model can consume the whole allowance and still report a clean stop.

    Recording that as malformed JSON blames the model for a cap the harness chose; the
    failure the run actually needs to see is that no answer fitted in the budget.
    """
    client = OpenAICompatibleClient(
        model="vendor/reasoner",
        base_url="https://example.invalid/v1",
        provider_name="openrouter",
    )
    try:
        response = client._to_response(
            {
                "choices": [{"message": {"content": ""}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 900,
                    "completion_tokens": 496,
                    "completion_tokens_details": {"reasoning_tokens": 496},
                },
            },
            latency_ms=4000.0,
            attempts=1,
        )
    finally:
        await client.aclose()

    assert response.text == ""
    assert response.usage.outcome is CallOutcome.TRUNCATED
