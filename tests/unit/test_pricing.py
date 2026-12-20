"""Token pricing and the cost table."""

from __future__ import annotations

import pytest

from figgiebench.providers.pricing import (
    DEFAULT_PRICING_PATH,
    ModelPrice,
    PriceTable,
    default_price_table,
)
from figgiebench.telemetry.usage import TokenUsage

USAGE = TokenUsage(input_tokens=1_000_000, output_tokens=500_000)


def test_cost_is_charged_per_million_tokens():
    price = ModelPrice(input_usd=3.0, output_usd=15.0)
    assert price.cost(USAGE) == pytest.approx(3.0 + 7.5)


def test_cached_prompt_tokens_use_the_cached_rate():
    price = ModelPrice(input_usd=3.0, output_usd=15.0, cached_input_usd=0.3)
    usage = TokenUsage(input_tokens=1_000_000, cached_input_tokens=1_000_000)
    assert price.cost(usage) == pytest.approx(3.3)


def test_cached_tokens_fall_back_to_the_uncached_rate_when_unpriced():
    price = ModelPrice(input_usd=3.0, output_usd=15.0)
    usage = TokenUsage(cached_input_tokens=1_000_000)
    assert price.cost(usage) == pytest.approx(3.0)


def test_unknown_model_costs_none_rather_than_zero():
    table = PriceTable(prices={"known": ModelPrice(input_usd=1.0, output_usd=1.0)})
    assert table.cost("mystery-model", USAGE) is None
    assert table.price_for("mystery-model") is None


def test_dated_snapshots_match_the_longest_prefix():
    table = PriceTable(
        prices={
            "claude": ModelPrice(input_usd=1.0, output_usd=1.0),
            "claude-opus": ModelPrice(input_usd=2.0, output_usd=2.0),
        }
    )
    price = table.price_for("claude-opus-5-20260101")
    assert price is not None
    assert price.input_usd == 2.0


def test_exact_identifier_beats_a_prefix():
    table = PriceTable(
        prices={
            "gpt-5": ModelPrice(input_usd=1.0, output_usd=1.0),
            "gpt-5-mini": ModelPrice(input_usd=0.1, output_usd=0.1),
        }
    )
    price = table.price_for("gpt-5-mini")
    assert price is not None
    assert price.input_usd == 0.1


def test_cache_writes_are_charged_at_their_own_rate():
    price = ModelPrice(input_usd=5.0, output_usd=25.0, cached_input_usd=0.5, cache_write_usd=6.25)
    usage = TokenUsage(cache_write_tokens=1_000_000)
    assert price.cost(usage) == pytest.approx(6.25)


def test_cache_writes_fall_back_to_the_input_rate_not_the_read_rate():
    price = ModelPrice(input_usd=5.0, output_usd=25.0, cached_input_usd=0.5)
    usage = TokenUsage(cache_write_tokens=1_000_000)
    assert price.cost(usage) == pytest.approx(5.0)


def test_shipped_table_loads_and_prices_are_positive():
    table = default_price_table()
    assert table.prices
    for model, price in table.prices.items():
        assert price.input_usd > 0, model
        assert price.output_usd > 0, model
        if price.cached_input_usd is not None:
            assert 0 <= price.cached_input_usd <= price.input_usd, model
        if price.cache_write_usd is not None:
            assert price.cache_write_usd >= price.input_usd, model


def test_the_shipped_table_is_found_from_any_working_directory(tmp_path, monkeypatch):
    """An installed CLI is run from anywhere; an unpriced run cannot enforce a budget."""
    monkeypatch.chdir(tmp_path)
    default_price_table.cache_clear()
    try:
        assert DEFAULT_PRICING_PATH.is_absolute()
        assert default_price_table().prices
    finally:
        default_price_table.cache_clear()


def test_a_malformed_entry_is_rejected_with_the_model_named():
    raw = {"models": {"broken": {"input_usd_per_1m": 1.0}}}
    with pytest.raises(ValueError, match="broken"):
        PriceTable.from_mapping(raw, source="test")
