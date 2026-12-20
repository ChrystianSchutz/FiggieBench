"""Published cache discounts must never shrink the full-input reservation."""

from __future__ import annotations

import pytest

from figgiebench.runner.routes import _check_reservation, _within_price_ceiling


def test_lower_cache_write_price_does_not_replace_full_prompt_rate():
    endpoints = [
        {
            "pricing": {
                "prompt": "0.000002",
                "completion": "0.000012",
                "input_cache_write": "0.000000375",
            }
        }
    ]
    with pytest.raises(ValueError, match="exceed"):
        _check_reservation("google/model", {"max_output_tokens": 1000}, endpoints, 0.05)


def test_cache_write_premium_and_long_context_overrides_are_both_considered():
    endpoints = [
        {
            "pricing": {
                "prompt": "0.000002",
                "completion": "0.00001",
                "input_cache_write": "0.0000025",
                "overrides": [{"prompt": "0.000004", "completion": "0.00002"}],
            }
        }
    ]
    with pytest.raises(ValueError, match="exceed"):
        _check_reservation("vendor/model", {"max_output_tokens": 1000}, endpoints, 0.2)
    _check_reservation("vendor/model", {"max_output_tokens": 1000}, endpoints, 0.3)


def test_fixed_request_fees_are_included_in_the_admission_bound():
    endpoints = [{"pricing": {"prompt": "0.0000001", "completion": "0.0000005", "request": "0.03"}}]
    with pytest.raises(ValueError, match="exceed"):
        _check_reservation("vendor/model", {"max_output_tokens": 1000}, endpoints, 0.03)


def test_reservation_covers_every_potentially_billed_transport_attempt():
    endpoint = {"pricing": {"prompt": "0.000002", "completion": "0.00001"}}
    params = {"max_output_tokens": 1000, "provider": {"retry_attempts": 2}}
    with pytest.raises(ValueError, match="exceed"):
        _check_reservation("vendor/model", params, [endpoint], 0.2)
    _check_reservation("vendor/model", params, [endpoint], 0.35)


def test_price_ceiling_excludes_fast_routes_and_missing_rates():
    ceiling = {"prompt": 2, "completion": 10}
    assert _within_price_ceiling(
        {"pricing": {"prompt": "0.000002", "completion": "0.00001"}}, ceiling
    )
    assert not _within_price_ceiling(
        {"pricing": {"prompt": "0.000004", "completion": "0.00002"}}, ceiling
    )
    assert not _within_price_ceiling({"pricing": {"prompt": "0.000002"}}, ceiling)
