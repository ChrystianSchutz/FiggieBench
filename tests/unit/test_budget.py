"""The spend guard, including admission under concurrency."""

from __future__ import annotations

import asyncio

import pytest

from figgiebench.runner.budget import BudgetGuard
from figgiebench.telemetry.usage import TokenUsage

PRICED = TokenUsage(input_tokens=1000, output_tokens=100, cost_usd=1.0)
UNPRICED = TokenUsage(input_tokens=1000, output_tokens=100, cost_usd=None)


class TestCallLimit:
    async def test_admits_exactly_the_permitted_number_of_calls(self):
        guard = BudgetGuard(max_calls=3)
        admitted = 0
        for _ in range(10):
            if await guard.reserve() is not None:
                break
            admitted += 1
            await guard.record_call(PRICED)
        assert admitted == 3
        assert guard.calls == 3
        assert "call limit" in str(guard.stop_reason)

    async def test_concurrent_reservations_cannot_overshoot_the_limit(self):
        """The bug this guards: n workers all seeing an unexhausted budget at once."""
        guard = BudgetGuard(max_calls=5)
        started = 0

        async def worker() -> None:
            nonlocal started
            for _ in range(10):
                if await guard.reserve() is not None:
                    return
                started += 1
                await asyncio.sleep(0)  # the provider call: in flight, unsettled
                await guard.record_call(PRICED)

        await asyncio.gather(*(worker() for _ in range(8)))

        assert started == 5
        assert guard.calls == 5
        assert guard.in_flight == 0


class TestCostLimit:
    async def test_stops_once_the_cost_limit_is_reached(self):
        guard = BudgetGuard(max_cost_usd=2.5)
        admitted = 0
        while await guard.reserve() is None:
            admitted += 1
            await guard.record_call(PRICED)
        assert admitted == 3
        assert guard.spent_usd == pytest.approx(3.0)
        assert "cost limit" in str(guard.stop_reason)

    async def test_in_flight_calls_are_charged_at_the_observed_mean(self):
        guard = BudgetGuard(max_cost_usd=10.0)
        await guard.reserve()
        await guard.record_call(PRICED)  # establishes a $1.00 mean

        # Nine more admitted but unsettled calls commit the remaining budget.
        for _ in range(9):
            assert await guard.reserve() is None
        assert guard.in_flight == 9
        assert await guard.reserve() is not None

    async def test_unpriced_calls_never_satisfy_a_cost_limit_silently(self):
        guard = BudgetGuard(max_cost_usd=1.0, max_calls=4)
        while await guard.reserve() is None:
            await guard.record_call(UNPRICED)
        assert guard.spent_usd == 0.0
        assert guard.unpriced_calls == 4
        assert guard.priced_calls == 0
        assert "call limit" in str(guard.stop_reason)


class TestReservations:
    async def test_a_released_reservation_frees_its_capacity(self):
        guard = BudgetGuard(max_calls=1)
        assert await guard.reserve() is None
        await guard.release()
        assert guard.in_flight == 0
        assert await guard.reserve() is None

    async def test_an_unlimited_guard_admits_everything(self):
        guard = BudgetGuard()
        for _ in range(50):
            assert await guard.reserve() is None
            await guard.record_call(PRICED)
        assert guard.stop_reason is None
        assert guard.spent_usd == pytest.approx(50.0)

    async def test_the_game_limit_stops_new_games_but_not_calls_in_running_ones(self):
        guard = BudgetGuard(max_games=1)
        assert await guard.admit_game()
        assert not await guard.admit_game()
        assert await guard.reserve() is None
        assert guard.halt_reason is None
        assert "game limit" in str(guard.stop_reason)

    async def test_the_manifest_separates_priced_from_unpriced_calls(self):
        guard = BudgetGuard()
        await guard.reserve()
        await guard.record_call(PRICED)
        await guard.reserve()
        await guard.record_call(UNPRICED)
        recorded = guard.as_dict()
        assert recorded["priced_calls"] == 1
        assert recorded["unpriced_calls"] == 1
        assert recorded["calls"] == 2
