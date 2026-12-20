"""Reliability gates and cached answers must preserve experimental conditions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from figgiebench.providers.base import LLMRequest
from figgiebench.providers.cache import CacheMode, CachingClient
from figgiebench.providers.stub import StubClient
from figgiebench.runner.config import BenchmarkConfig
from figgiebench.runner.validation import validate_runtime


async def test_shared_cache_cannot_return_another_models_answer(tmp_path: Path):
    request = LLMRequest(system="rules", user="same hand", schema={})
    cache = tmp_path / "shared.jsonl"
    first = CachingClient(
        StubClient(["first"], model="model-A"), path=cache, mode=CacheMode.READ_WRITE
    )
    await first.complete(request)
    second = CachingClient(
        StubClient(["second"], model="model-B"), path=cache, mode=CacheMode.READ_WRITE
    )
    assert (await second.complete(request)).text == "second"
    assert second.hits == 0
    repeated = CachingClient(
        StubClient(["wrong"], model="model-A"), path=cache, mode=CacheMode.READ
    )
    assert (await repeated.complete(request)).text == "first"
    assert repeated.hits == 1


def _payload() -> dict[str, Any]:
    return {
        "name": "validation",
        "agents": [
            {"id": "a", "type": "seller"},
            {"id": "b", "type": "seller"},
            {"id": "c", "type": "seller"},
            {"id": "d", "type": "seller"},
        ],
        "populations": [{"name": "p", "agents": ["a", "b", "c", "d"]}],
    }


def test_duplicate_population_names_are_rejected():
    payload = _payload()
    payload["populations"].append(payload["populations"][0])
    with pytest.raises(ValueError, match="population names must be unique"):
        BenchmarkConfig.model_validate(payload)


@pytest.mark.parametrize("limit", [0, -1, float("nan"), float("inf")])
def test_nonpositive_or_nonfinite_dollar_allowances_are_rejected(limit):
    payload = _payload()
    payload["budget"] = {"max_cost_usd": limit}
    with pytest.raises(ValueError):
        BenchmarkConfig.model_validate(payload)


def test_bad_agent_options_are_rejected_without_starting_a_run():
    payload = _payload()
    payload["agents"][0]["params"] = {"typo_option": True}
    with pytest.raises(TypeError):
        validate_runtime(BenchmarkConfig.model_validate(payload))


def test_preflight_cannot_reuse_final_seeds():
    payload = _payload()
    payload["preflight"] = {"enabled": True, "seed_start": 10000}
    with pytest.raises(ValueError, match="seeds must not overlap"):
        BenchmarkConfig.model_validate(payload)


@pytest.mark.parametrize(
    "field",
    [
        "model",
        "messages",
        "max_tokens",
        "max_completion_tokens",
        "response_format",
        "stream",
        "n",
        "best_of",
    ],
)
def test_extra_body_cannot_bypass_model_identity_or_the_cost_bound(field):
    payload = _payload()
    payload["agents"][0] = {
        "id": "a",
        "type": "llm",
        "params": {"provider": {"type": "openrouter", "model": "test", "extra_body": {field: 999}}},
    }
    with pytest.raises(ValueError, match="extra_body cannot override"):
        validate_runtime(BenchmarkConfig.model_validate(payload))
