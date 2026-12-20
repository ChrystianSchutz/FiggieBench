"""Token pricing.

Cost on the leaderboard is measured from recorded token counts and a price table,
never estimated from decision counts. Prices change, so the rates live in a data file
rather than in code -- ``figgiebench/data/pricing.yaml``, shipped inside the package so
that an installed CLI prices a run the same way a checkout does, wherever it is run
from. A config can point at its own table with ``pricing_path``, and every run records
which table it used.

An unknown model yields ``None`` rather than zero. A missing price is missing
information; reporting it as free would quietly put an unpriced model at the top of
the profit-per-dollar table.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from figgiebench.telemetry.usage import TokenUsage

__all__ = ["ModelPrice", "PriceTable", "default_price_table"]

DEFAULT_PRICING_PATH = Path(__file__).resolve().parent.parent / "data" / "pricing.yaml"
"""The shipped table, resolved against the package rather than the process's
working directory: a benchmark must not become unpriced because it was started
from another folder, and an unpriced run cannot enforce ``max_cost_usd``."""

_PER_MILLION = 1_000_000


@dataclass(frozen=True, slots=True)
class ModelPrice:
    """USD per million tokens for one model.

    Attributes:
        input_usd: Uncached prompt tokens.
        cached_input_usd: Prompt tokens read from a provider-side cache. Falls back to
            the full input rate when the provider publishes no discount.
        cache_write_usd: Prompt tokens written into a provider-side cache, which every
            provider that offers caching bills at a *premium* over the base rate.
            Falls back to the input rate -- an understatement, but a far smaller one
            than charging a cache write at the discounted read rate.
        output_usd: Completion tokens, including billed reasoning tokens.
    """

    input_usd: float
    output_usd: float
    cached_input_usd: float | None = None
    cache_write_usd: float | None = None

    def cost(self, usage: TokenUsage) -> float:
        """Billed cost of one call."""
        cached_rate = self.input_usd if self.cached_input_usd is None else self.cached_input_usd
        write_rate = self.input_usd if self.cache_write_usd is None else self.cache_write_usd
        return (
            usage.input_tokens * self.input_usd
            + usage.cached_input_tokens * cached_rate
            + usage.cache_write_tokens * write_rate
            + usage.output_tokens * self.output_usd
        ) / _PER_MILLION


@dataclass(frozen=True, slots=True)
class PriceTable:
    """Model prices, keyed by exact model identifier."""

    prices: dict[str, ModelPrice]
    source: str = "<inline>"

    @property
    def fingerprint(self) -> str:
        """Content hash of the effective rates, independent of file location."""
        from figgiebench.telemetry.hashing import sha256_of  # noqa: PLC0415

        return sha256_of({model: dataclasses.asdict(price) for model, price in self.prices.items()})

    def price_for(self, model: str) -> ModelPrice | None:
        """Look up a model, falling back to a prefix match for dated snapshots."""
        if model in self.prices:
            return self.prices[model]
        candidates = [key for key in self.prices if model.startswith(key)]
        if not candidates:
            return None
        return self.prices[max(candidates, key=len)]

    def cost(self, model: str, usage: TokenUsage) -> float | None:
        """Cost of one call, or ``None`` when the model has no published price."""
        price = self.price_for(model)
        return None if price is None else price.cost(usage)

    @classmethod
    def from_mapping(cls, raw: dict[str, Any], source: str = "<inline>") -> PriceTable:
        """Build a table from a parsed pricing file.

        Raises:
            ValueError: If an entry is missing a required rate.
        """
        prices: dict[str, ModelPrice] = {}
        for model, entry in (raw.get("models") or {}).items():
            try:
                prices[str(model)] = ModelPrice(
                    input_usd=float(entry["input_usd_per_1m"]),
                    output_usd=float(entry["output_usd_per_1m"]),
                    cached_input_usd=(
                        float(entry["cached_input_usd_per_1m"])
                        if entry.get("cached_input_usd_per_1m") is not None
                        else None
                    ),
                    cache_write_usd=(
                        float(entry["cache_write_usd_per_1m"])
                        if entry.get("cache_write_usd_per_1m") is not None
                        else None
                    ),
                )
            except (KeyError, TypeError, ValueError) as exc:
                msg = f"invalid price entry for {model!r} in {source}: {exc}"
                raise ValueError(msg) from exc
        return cls(prices=prices, source=source)

    @classmethod
    def load(cls, path: str | Path) -> PriceTable:
        """Read a pricing YAML file."""
        file_path = Path(path)
        raw = yaml.safe_load(file_path.read_text(encoding="utf-8")) or {}
        return cls.from_mapping(raw, source=str(file_path))


@lru_cache(maxsize=1)
def default_price_table() -> PriceTable:
    """The shipped price table, or an empty one when it is absent.

    An empty table means every cost is reported as unknown, which is the correct
    behaviour: it is visible in the results rather than silently zero.
    """
    if DEFAULT_PRICING_PATH.exists():
        return PriceTable.load(DEFAULT_PRICING_PATH)
    return PriceTable(prices={}, source="<none>")
