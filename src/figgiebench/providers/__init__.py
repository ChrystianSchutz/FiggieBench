"""Model providers.

Adapters are imported lazily by :func:`build_client` so that installing the Anthropic
extra is optional and a run against a local OpenAI-compatible server pulls in nothing
it does not need.
"""

from __future__ import annotations

from figgiebench.providers.base import (
    LLMClient,
    LLMRequest,
    LLMResponse,
    ProviderError,
    RateLimitedError,
)
from figgiebench.providers.cache import CacheMode, CachingClient
from figgiebench.providers.factory import build_client
from figgiebench.providers.pricing import ModelPrice, PriceTable, default_price_table

__all__ = [
    "CacheMode",
    "CachingClient",
    "LLMClient",
    "LLMRequest",
    "LLMResponse",
    "ModelPrice",
    "PriceTable",
    "ProviderError",
    "RateLimitedError",
    "build_client",
    "default_price_table",
]
