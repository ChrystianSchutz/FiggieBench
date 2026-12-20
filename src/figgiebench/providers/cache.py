"""An opt-in response cache for deterministic replay.

Caching model outputs is dangerous in a benchmark: reusing one sampled decision across
distinct games would turn independent observations into copies of each other and quietly
shrink every confidence interval. So this is **off by default**, and when it is on the
run manifest says so.

The legitimate uses are narrow and both are replay, not measurement:

* re-running the analysis pipeline over an existing run without paying again,
* debugging the harness against a fixed set of model responses.

Cache hits are recorded with :attr:`CallOutcome.CACHED`, so a cached run can never be
mistaken for a fresh one in the results.
"""

from __future__ import annotations

import asyncio
from enum import StrEnum
from pathlib import Path
from typing import Any

import orjson

from figgiebench.providers.base import LLMClient, LLMRequest, LLMResponse
from figgiebench.telemetry.hashing import sha256_of
from figgiebench.telemetry.usage import CallOutcome, TokenUsage

__all__ = ["CacheMode", "CachingClient"]


class CacheMode(StrEnum):
    """How a :class:`CachingClient` behaves.

    Attributes:
        OFF: Pass everything through. The default.
        READ: Serve cache hits; do not store new responses.
        READ_WRITE: Serve hits and store misses.
    """

    OFF = "off"
    READ = "read"
    READ_WRITE = "read_write"


class CachingClient:
    """Wraps a client with a content-addressed response cache on disk."""

    def __init__(
        self,
        inner: LLMClient,
        *,
        path: str | Path,
        mode: CacheMode = CacheMode.OFF,
    ) -> None:
        self._inner = inner
        self.mode = mode
        self.path = Path(path)
        self._entries: dict[str, dict[str, Any]] = {}
        self._lock = asyncio.Lock()
        self.hits = 0
        self.misses = 0
        self._identity = sha256_of(
            {"provider": inner.provider, "model": inner.model, "settings": inner.describe()}
        )
        if mode is not CacheMode.OFF and self.path.exists():
            self._load()

    @property
    def provider(self) -> str:
        """Provider name of the wrapped client."""
        return self._inner.provider

    @property
    def model(self) -> str:
        """Exact model identifier of the wrapped client."""
        return self._inner.model

    def _load(self) -> None:
        with self.path.open("rb") as handle:
            for line in handle:
                if line.strip():
                    entry = orjson.loads(line)
                    self._entries[str(entry["key"])] = entry

    async def complete(self, request: LLMRequest) -> LLMResponse:
        """Serve from cache when possible, otherwise call the wrapped client."""
        if self.mode is CacheMode.OFF:
            return await self._inner.complete(request)

        key = sha256_of({"request": request.cache_key, "client": self._identity})
        entry = self._entries.get(key)
        if entry is not None:
            self.hits += 1
            return LLMResponse(
                text=str(entry["text"]),
                payload=entry.get("payload"),
                usage=TokenUsage(outcome=CallOutcome.CACHED, cost_usd=0.0),
                finish_reason=entry.get("finish_reason"),
                metadata=entry.get("metadata", {}),
            )

        self.misses += 1
        response = await self._inner.complete(request)
        if self.mode is CacheMode.READ_WRITE and not response.usage.outcome.is_failure:
            await self._store(key, response)
        return response

    async def _store(self, key: str, response: LLMResponse) -> None:
        entry = {
            "key": key,
            "model": self.model,
            "text": response.text,
            "payload": response.payload,
            "finish_reason": response.finish_reason,
            "metadata": response.metadata,
        }
        async with self._lock:
            self._entries[key] = entry
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("ab") as handle:
                handle.write(orjson.dumps(entry))
                handle.write(b"\n")

    async def aclose(self) -> None:
        """Close the wrapped client."""
        await self._inner.aclose()

    def describe(self) -> dict[str, Any]:
        """Manifest entry, including the cache mode so results are never ambiguous."""
        return {
            **self._inner.describe(),
            "cache_mode": self.mode.value,
            "cache_path": str(self.path),
            "cache_hits": self.hits,
            "cache_misses": self.misses,
        }
