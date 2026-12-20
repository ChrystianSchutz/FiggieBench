"""Conservative reservations cover admitted calls rather than only settled spend."""

from __future__ import annotations

import pytest

from figgiebench.runner.budget import BudgetGuard
from figgiebench.telemetry.usage import TokenUsage


async def test_concurrent_worst_case_reservations_cannot_overbook_the_allowance():
    guard = BudgetGuard(max_cost_usd=0.1, max_call_cost_usd=0.04)
    assert await guard.reserve() is None
    assert await guard.reserve() is None
    assert await guard.reserve() is not None
    await guard.record_call(TokenUsage(cost_usd=0.04))
    await guard.record_call(TokenUsage(cost_usd=0.04))
    assert guard.spent_usd == pytest.approx(0.08)


async def test_unknown_billing_stops_bounded_paid_runs():
    guard = BudgetGuard(max_cost_usd=5.0, max_call_cost_usd=0.02)
    await guard.reserve()
    await guard.record_call(TokenUsage(cost_usd=None))
    assert guard.unpriced_calls == 1
    assert "unknown call cost" in str(guard.halt_reason)


async def test_known_part_of_a_mixed_cost_call_survives_the_halt():
    guard = BudgetGuard(max_cost_usd=5.0, max_call_cost_usd=0.1)
    await guard.reserve()
    await guard.record_call(TokenUsage(cost_usd=None), known_cost_usd=0.04)
    assert guard.spent_usd == pytest.approx(0.04)
    assert guard.unpriced_calls == 1
    assert guard.priced_calls == 0
    assert guard.halt_reason
