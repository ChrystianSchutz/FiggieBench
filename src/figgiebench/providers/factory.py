"""Building provider clients from configuration.

API keys are read from the environment, named by the config. A benchmark config is
meant to be committed alongside its results, so it must never be able to carry a
secret.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from dotenv import find_dotenv, load_dotenv

from figgiebench.providers.base import LLMClient
from figgiebench.providers.cache import CacheMode, CachingClient
from figgiebench.providers.pricing import PriceTable

__all__ = ["build_client"]


def build_client(config: Mapping[str, Any]) -> LLMClient:
    """Construct a provider client from a config mapping.

    Args:
        config: The ``provider`` block of an LLM agent's params. ``type`` selects the
            adapter; ``api_key_env`` names the environment variable holding the key.

    Returns:
        A client, wrapped in a response cache when one is configured.

    Raises:
        ValueError: If the provider type is unknown or a required key is missing.
    """
    # Make the local CLI as convenient as a Node project: a repository-root `.env`
    # works out of the box, while an explicitly exported variable still wins.
    dotenv_path = find_dotenv(usecwd=True)
    if dotenv_path:
        load_dotenv(dotenv_path, override=False)
    settings = dict(config)
    provider_type = str(settings.pop("type", "openai_compatible"))
    cache_settings = settings.pop("cache", None)
    price_path = settings.pop("pricing_path", None)
    if price_path is not None:
        settings["price_table"] = PriceTable.load(price_path)

    api_key_env = settings.pop("api_key_env", None)
    if api_key_env:
        api_key = os.environ.get(str(api_key_env))
        if not api_key:
            msg = (
                f"environment variable {api_key_env!r} is not set; "
                f"add it to .env, export it, or change api_key_env in the config"
            )
            raise ValueError(msg)
        settings["api_key"] = api_key

    client = _build_inner(provider_type, settings)
    if cache_settings:
        cache = dict(cache_settings)
        client = CachingClient(
            client,
            path=cache.get("path", "results/.response-cache.jsonl"),
            mode=CacheMode(cache.get("mode", "off")),
        )
    return client


def _build_inner(provider_type: str, settings: dict[str, Any]) -> LLMClient:
    """Dispatch on the provider type.

    Raises:
        ValueError: If the type is unknown.
    """
    match provider_type:
        case "openrouter_decisions":
            from figgiebench.providers.decisions import DecisionsClient  # noqa: PLC0415

            return DecisionsClient(**settings)
        case "openai_compatible" | "openai" | "openrouter" | "local" | "vllm" | "ollama":
            from figgiebench.providers.openai_compat import (  # noqa: PLC0415
                OpenAICompatibleClient,
            )

            settings.setdefault("provider_name", provider_type)
            if provider_type == "openrouter":
                settings.setdefault("base_url", "https://openrouter.ai/api/v1")
            return OpenAICompatibleClient(**settings)
        case "anthropic":
            from figgiebench.providers.anthropic_client import (  # noqa: PLC0415
                AnthropicClient,
            )

            return AnthropicClient(**settings)
        case "subscription" | "cli":
            from figgiebench.providers.subscription import (  # noqa: PLC0415
                SubscriptionClient,
            )

            return SubscriptionClient(**settings)
        case "stub":
            from figgiebench.providers.stub import StubClient  # noqa: PLC0415

            return StubClient(**settings)
        case _:
            known = "openai_compatible, anthropic, subscription, stub"
            msg = f"unknown provider type {provider_type!r}; available: {known}"
            raise ValueError(msg)
