"""Validate runtime constructor options without keys, calls or CLI subprocesses."""

from __future__ import annotations

import inspect
from typing import Any

from figgiebench.agents.llm.agent import LLMAgent
from figgiebench.agents.llm.prompts import track_spec
from figgiebench.agents.registry import build_agent
from figgiebench.providers.cache import CacheMode
from figgiebench.providers.decisions import DecisionsClient
from figgiebench.providers.openai_compat import OpenAICompatibleClient, _validate_extra_body
from figgiebench.providers.stub import StubClient
from figgiebench.providers.subscription import SubscriptionClient
from figgiebench.runner.config import BenchmarkConfig


def validate_runtime(config: BenchmarkConfig) -> None:
    """Reject unknown constructor settings before an experiment starts spending."""
    config.to_game_config()
    for agent in config.agents:
        if agent.type != "llm":
            build_agent(agent.id, agent.type, agent.params)
            continue
        params = dict(agent.params)
        provider = dict(params.pop("provider", {}))
        inspect.signature(LLMAgent).bind(agent.id, client=None, **params)
        track_spec(params.get("track", "rules_only"))
        if (
            provider.get("type") == "openrouter_decisions"
            and params.get("action_menu") != "market_grid_v2"
        ):
            msg = "Decisions API requires the disclosed market_grid_v2 action menu"
            raise ValueError(msg)
        if params.get("belief_mode", "always") not in {"always", "checkpoints", "never"}:
            msg = "unknown belief_mode"
            raise ValueError(msg)
        if any(not 0 <= value <= 1 for value in params.get("belief_checkpoints", [])):
            msg = "belief checkpoints must be fractions of a round"
            raise ValueError(msg)
        for name in ("max_output_tokens", "max_input_bytes"):
            if name in params and (not isinstance(params[name], int) or params[name] < 1):
                msg = f"{agent.id}: {name} must be a positive integer"
                raise ValueError(msg)
        if int(params.get("event_window", 12)) < 0:
            msg = "event_window must be nonnegative"
            raise ValueError(msg)
        _validate_provider(provider)


def _validate_provider(provider: dict[str, Any]) -> None:
    kind = provider.pop("type", "openai_compatible")
    if "api_key" in provider:
        msg = "use api_key_env rather than putting a secret in a benchmark config"
        raise ValueError(msg)
    headers = provider.get("extra_headers") or {}
    if any(name.lower() in {"authorization", "x-api-key"} for name in headers):
        msg = "authentication headers must come from api_key_env"
        raise ValueError(msg)
    provider.pop("api_key_env", None)
    provider.pop("pricing_path", None)
    cache = provider.pop("cache", None)
    if cache:
        CacheMode(cache.get("mode", "off"))
    constructors = {
        "openai_compatible": OpenAICompatibleClient,
        "openai": OpenAICompatibleClient,
        "openrouter": OpenAICompatibleClient,
        "openrouter_decisions": DecisionsClient,
        "local": OpenAICompatibleClient,
        "vllm": OpenAICompatibleClient,
        "ollama": OpenAICompatibleClient,
        "subscription": SubscriptionClient,
        "cli": SubscriptionClient,
        "stub": StubClient,
    }
    if kind == "anthropic":
        from figgiebench.providers.anthropic_client import AnthropicClient  # noqa: PLC0415

        constructor: Any = AnthropicClient
    elif kind in constructors:
        constructor = constructors[kind]
    else:
        msg = f"unknown provider type {kind!r}"
        raise ValueError(msg)
    inspect.signature(constructor).bind(**provider)
    if constructor in {OpenAICompatibleClient, DecisionsClient}:
        _validate_extra_body(provider.get("extra_body") or {})
    if constructor is DecisionsClient and set(provider.get("extra_body") or {}) - {"provider"}:
        msg = "Decisions API does not accept reasoning or chat request options"
        raise ValueError(msg)
    for name in ("timeout_s", "concurrency", "batch_size"):
        if name in provider and float(provider[name]) <= 0:
            msg = f"provider {name} must be positive"
            raise ValueError(msg)
    if int(provider.get("retry_attempts", 0)) < 0:
        msg = "retry_attempts must be nonnegative"
        raise ValueError(msg)
    if provider.get("structured_output", "json_schema") not in {
        "json_schema",
        "json_object",
        "prompt",
        "decisions",
    }:
        msg = "unknown structured_output mode"
        raise ValueError(msg)
