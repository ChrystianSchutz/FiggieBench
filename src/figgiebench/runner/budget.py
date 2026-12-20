"""Spend limits and circuit breakers for benchmark runs.

An LLM benchmark that can quietly cost an unbounded amount of money is not one anyone
will run twice. Every provider call is metered here, and the runner stops cleanly --
keeping whatever it has already written -- as soon as a limit is reached.

Two kinds of stop are kept apart, because they affect results differently:

*A halt* (cost limit, call limit, an exhausted key, a provider that keeps failing) means
no further model call may be made. Games already in flight cannot finish honestly -- the
model seats would pass while the baselines kept trading -- so the engine aborts them and
the analysis excludes them. :attr:`BudgetGuard.halt_reason` is that signal.

*A game cap* only stops new games from being dispatched. Games in flight finish
normally and their results are valid.

Admission is separate from accounting. A benchmark runs many games at once, so several
agents can reach the guard before any of their calls have returned; a limit checked
only against *completed* calls would be overshot by everything in flight. Callers
therefore reserve capacity with :meth:`BudgetGuard.reserve` before calling a provider
and settle up with :meth:`BudgetGuard.record_call` afterwards.
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass, field

from figgiebench.telemetry.usage import CallOutcome, TokenUsage

__all__ = ["TRANSPORT_FAILURES", "BudgetGuard"]

TRANSPORT_FAILURES = frozenset(
    {CallOutcome.TIMEOUT, CallOutcome.RATE_LIMITED, CallOutcome.PROVIDER_ERROR}
)
"""Outcomes where the provider, not the model, failed -- and which may clear on their own."""


@dataclass
class BudgetGuard:
    """Tracks spend against the limits declared in a benchmark config.

    Attributes:
        max_cost_usd: Halt once billed cost reaches this.
        max_calls: Halt once this many provider calls have been made.
        max_games: Dispatch no new game once this many have been started.
        max_consecutive_provider_failures: Halt once one model has failed at the
            transport level this many times in a row. A provider that is down turns
            every remaining game into a game its seat did not play.
    """

    max_cost_usd: float | None = None
    max_calls: int | None = None
    max_games: int | None = None
    max_consecutive_provider_failures: int | None = None
    max_call_cost_usd: float | None = None

    spent_usd: float = 0.0
    calls: int = 0
    games: int = 0
    games_started: int = 0
    unpriced_calls: int = 0
    priced_calls: int = 0
    _in_flight: int = field(default=0, repr=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    _halt_reason: str | None = field(default=None, repr=False)
    _game_cap_reason: str | None = field(default=None, repr=False)
    _failure_streaks: dict[str, int] = field(default_factory=dict, repr=False)

    @property
    def halt_reason(self) -> str | None:
        """Why no further model call may be made, or ``None``."""
        return self._halt_reason

    @property
    def stop_reason(self) -> str | None:
        """Why the run stopped early for any reason, halt or game cap."""
        return self._halt_reason or self._game_cap_reason

    @property
    def exhausted(self) -> bool:
        """Whether a halt has been reached."""
        return self._halt_reason is not None

    @property
    def in_flight(self) -> int:
        """Calls admitted but not yet settled."""
        return self._in_flight

    @property
    def mean_cost_usd(self) -> float:
        """Mean cost of the priced calls seen so far; ``0.0`` before the first one."""
        return self.spent_usd / self.priced_calls if self.priced_calls else 0.0

    def check(self) -> None:
        """Update the halt reason from settled totals."""
        self._refresh()

    def _refresh(self) -> None:
        """Set the halt reason if a spend limit has been reached. Caller holds the lock."""
        if self._halt_reason is not None:
            return
        if self.max_cost_usd is not None and self.spent_usd >= self.max_cost_usd:
            self._halt_reason = f"cost limit reached: ${self.spent_usd:.4f}"
        elif self.max_calls is not None and self.calls >= self.max_calls:
            self._halt_reason = f"call limit reached: {self.calls} calls"

    def restore(
        self,
        *,
        spent_usd: float,
        calls: int,
        priced_calls: int,
        unpriced_calls: int,
        games: int,
    ) -> None:
        """Carry the totals of an earlier, interrupted attempt into a resumed run.

        A resumed run must not get a fresh allowance: the money was already spent.
        """
        self.spent_usd = spent_usd
        self.calls = calls
        self.priced_calls = priced_calls
        self.unpriced_calls = unpriced_calls
        self.games = games
        self.games_started = games
        self._refresh()

    async def admit_game(self) -> bool:
        """Claim a slot for a new game. ``False`` once halted or at the game cap."""
        async with self._lock:
            if self._halt_reason is not None:
                return False
            if self.max_games is not None and self.games_started >= self.max_games:
                self._game_cap_reason = f"game limit reached: {self.games_started}"
                return False
            self.games_started += 1
            return True

    async def reserve(self) -> str | None:
        """Claim capacity for one provider call before making it.

        Returns:
            ``None`` when the call may proceed, or the halt reason when it may not.

        Calls already in flight are charged against both limits at the mean cost
        observed so far, so a run with concurrency *n* cannot overshoot its limits by
        *n* unaccounted calls. With nothing in flight this reduces to the plain check,
        which is why a sequential run behaves exactly as before.
        """
        async with self._lock:
            self._refresh()
            if self._halt_reason is not None:
                return self._halt_reason
            if self.max_calls is not None and self.calls + self._in_flight + 1 > self.max_calls:
                self._halt_reason = f"call limit reached: {self.calls} calls"
                return self._halt_reason
            projected = self.spent_usd + self._in_flight * self.mean_cost_usd
            if self.max_call_cost_usd is not None:
                projected = self.spent_usd + (self._in_flight + 1) * self.max_call_cost_usd
                if self.max_cost_usd is not None and projected > self.max_cost_usd:
                    self._halt_reason = f"insufficient budget for reserved call: ${projected:.4f}"
                    return self._halt_reason
            if self.max_cost_usd is not None and projected >= self.max_cost_usd:
                self._halt_reason = f"cost limit reached: ${projected:.4f} committed"
                return self._halt_reason
            self._in_flight += 1
            return None

    async def release(self) -> None:
        """Give back a reservation whose call never happened."""
        async with self._lock:
            self._in_flight = max(0, self._in_flight - 1)

    async def record_call(
        self, usage: TokenUsage, *, source: str | None = None, known_cost_usd: float = 0.0
    ) -> None:
        """Meter one completed provider call, settling its reservation.

        Args:
            usage: The call's accounting record.
            source: Which model configuration made the call, for the failure breaker.
            known_cost_usd: Known subtotal when a retried call has uncertain total billing.

        Subscription-mode calls have no per-call price. They still count towards
        ``max_calls`` and are tallied separately, so a cost limit is never silently
        satisfied by calls whose cost is simply unknown.
        """
        if not math.isfinite(known_cost_usd) or known_cost_usd < 0:
            msg = "known cost subtotal must be finite and nonnegative"
            raise ValueError(msg)
        async with self._lock:
            self._in_flight = max(0, self._in_flight - 1)
            self.calls += 1
            if usage.cost_usd is None:
                self.spent_usd += known_cost_usd
                self.unpriced_calls += 1
                if self.max_call_cost_usd is not None:
                    self._halt_reason = (
                        "unknown call cost: reconcile provider billing before continuing"
                    )
            else:
                self.priced_calls += 1
                self.spent_usd += usage.cost_usd
                if self.max_call_cost_usd is not None and usage.cost_usd > self.max_call_cost_usd:
                    self._halt_reason = "call exceeded configured conservative cost reservation"
            if source is not None:
                self._track_failures(source, usage.outcome)
            self._refresh()

    def _track_failures(self, source: str, outcome: CallOutcome) -> None:
        """Update one model's run of transport failures. Caller holds the lock."""
        if outcome not in TRANSPORT_FAILURES:
            self._failure_streaks[source] = 0
            return
        streak = self._failure_streaks.get(source, 0) + 1
        self._failure_streaks[source] = streak
        limit = self.max_consecutive_provider_failures
        if limit is not None and streak >= limit and self._halt_reason is None:
            self._halt_reason = (
                f"provider for {source} failed {streak} calls in a row (last: {outcome.value})"
            )

    async def abort(self, reason: str) -> None:
        """Halt the run for a reason that is not a spend limit.

        Used for failures no amount of remaining budget can trade through -- an
        exhausted API key, a model that does not exist. The first reason wins, so a run
        that was already stopping for cost is not relabelled by a later straggler.
        """
        async with self._lock:
            if self._halt_reason is None:
                self._halt_reason = reason

    async def record_game(self) -> None:
        """Count a finished game."""
        async with self._lock:
            self.games += 1

    def would_exceed_cost(self, projected_usd: float) -> bool:
        """Whether adding ``projected_usd`` would cross the cost limit."""
        if self.max_cost_usd is None:
            return False
        return self.spent_usd + projected_usd > self.max_cost_usd

    def as_dict(self) -> dict[str, object]:
        """JSON-friendly rendering for the run manifest."""
        return {
            "limits": {
                "max_cost_usd": self.max_cost_usd,
                "max_calls": self.max_calls,
                "max_games": self.max_games,
                "max_consecutive_provider_failures": self.max_consecutive_provider_failures,
                "max_call_cost_usd": self.max_call_cost_usd,
            },
            "spent_usd": round(self.spent_usd, 6),
            "calls": self.calls,
            "priced_calls": self.priced_calls,
            "unpriced_calls": self.unpriced_calls,
            "games": self.games,
            "stop_reason": self.stop_reason,
            "halted": self.exhausted,
        }
