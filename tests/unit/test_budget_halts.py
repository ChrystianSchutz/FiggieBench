"""Halts stop model calls; game caps only stop new games."""

from __future__ import annotations

import pytest

from figgiebench.runner.budget import BudgetGuard
from figgiebench.telemetry.usage import CallOutcome, TokenUsage


async def test_a_game_cap_never_refuses_a_model_call():
    guard = BudgetGuard(max_games=1)
    assert await guard.admit_game()
    assert not await guard.admit_game()
    assert await guard.reserve() is None, "a game already running must be able to finish"
    assert guard.halt_reason is None
    assert "game limit" in str(guard.stop_reason)


async def test_consecutive_transport_failures_trip_the_breaker_per_model():
    guard = BudgetGuard(max_consecutive_provider_failures=3)
    timeout = TokenUsage(outcome=CallOutcome.TIMEOUT)
    for _ in range(2):
        await guard.record_call(timeout, source="a")
    await guard.record_call(TokenUsage(), source="a")  # a success resets the streak
    for _ in range(2):
        await guard.record_call(timeout, source="a")
        await guard.record_call(timeout, source="b")
    assert guard.halt_reason is None

    await guard.record_call(TokenUsage(outcome=CallOutcome.PROVIDER_ERROR), source="b")
    assert "b failed 3 calls in a row" in str(guard.halt_reason)


async def test_model_failures_do_not_count_as_provider_failures():
    guard = BudgetGuard(max_consecutive_provider_failures=2)
    for _ in range(5):
        await guard.record_call(TokenUsage(outcome=CallOutcome.TRUNCATED), source="a")
    assert guard.halt_reason is None


async def test_a_restored_run_keeps_what_it_already_spent():
    guard = BudgetGuard(max_cost_usd=1.0)
    guard.restore(spent_usd=0.9, calls=10, priced_calls=10, unpriced_calls=0, games=2)
    assert guard.halt_reason is None
    assert guard.games_started == 2
    await guard.record_call(TokenUsage(cost_usd=0.2))
    assert "cost limit" in str(guard.halt_reason)
    assert guard.spent_usd == pytest.approx(1.1)
