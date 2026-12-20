"""Running a whole benchmark.

Games are internally sequential -- that is what makes them reproducible -- so all the
concurrency lives here: many games run at once, which is what overlaps model latency.

Three failure paths are handled explicitly, because an LLM run is long and paid for:

* **Budget halt.** New games are not dispatched, and games already in flight are
  aborted at their next decision rather than finished with a seat that can only pass.
* **A crashing game.** The exception is recorded against that game and the rest of the
  run continues.
* **Interruption.** Every finished game has already been handed to the
  :class:`GameSink` -- in practice appended to ``games.jsonl`` -- so Ctrl+C, a crash or
  a closed laptop loses only the games that were mid-play, and ``--resume`` skips the
  rest.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from figgiebench import BENCHMARK_VERSION, __version__
from figgiebench.engine.game import GameEngine, GameResult
from figgiebench.runner.budget import BudgetGuard
from figgiebench.runner.config import BenchmarkConfig
from figgiebench.runner.factory import AgentBuilder
from figgiebench.runner.provenance import implementation_provenance
from figgiebench.runner.rotation import GamePlan, build_plan
from figgiebench.runner.validation import validate_runtime
from figgiebench.telemetry.journal import CallJournal

__all__ = ["BenchmarkRunner", "GameSink", "RunOutcome", "RunStatus"]

ProgressCallback = Callable[[int, int, GameResult], None]

type RunStatus = Literal["running", "completed", "stopped", "interrupted"]


class GameSink(Protocol):
    """Receives each game the moment it finishes, so nothing waits for the run to end."""

    def game_finished(self, result: GameResult, plan: GamePlan) -> None:
        """Persist one finished game."""
        ...

    def game_failed(self, plan: GamePlan, error: BaseException) -> None:
        """Record a game that raised instead of finishing."""
        ...


@dataclass(slots=True)
class RunOutcome:
    """Everything a finished, stopped or interrupted run produced."""

    config: BenchmarkConfig
    config_hash: str
    results: list[GameResult] = field(default_factory=list)
    plans: list[GamePlan] = field(default_factory=list)
    budget: BudgetGuard = field(default_factory=BudgetGuard)
    started_at: float = 0.0
    finished_at: float = 0.0
    git_sha: str | None = None
    git_dirty: bool | None = None
    resumed_games: int = 0
    failed_games: list[dict[str, str]] = field(default_factory=list)
    interrupted: bool = False
    provenance: dict[str, Any] = field(default_factory=dict)
    budget_carryover: dict[str, Any] = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        """Wall-clock duration of this attempt."""
        end = self.finished_at or time.time()
        return max(0.0, end - self.started_at)

    @property
    def completed_games(self) -> int:
        """Games on record: played in this attempt or carried over from an earlier one."""
        return len(self.results) + self.resumed_games

    @property
    def completed(self) -> bool:
        """Whether every planned game was played."""
        return self.completed_games == len(self.plans)

    @property
    def status(self) -> RunStatus:
        """How the run ended."""
        if self.interrupted:
            return "interrupted"
        if self.finished_at == 0.0:
            return "running"
        clean = self.completed and not self.failed_games and self.budget.halt_reason is None
        return "completed" if clean else "stopped"

    def plan_for(self, game_id: str) -> GamePlan:
        """Look up the plan entry for a finished game."""
        return next(plan for plan in self.plans if plan.game_id == game_id)

    def manifest(self) -> dict[str, Any]:
        """Everything needed to recreate this experiment."""
        return {
            "benchmark_version": BENCHMARK_VERSION,
            "package_version": __version__,
            "status": self.status,
            "git_sha": self.git_sha,
            "git_dirty": self.git_dirty,
            "provenance": self.provenance,
            "budget_carryover": self.budget_carryover,
            "config_hash": self.config_hash,
            "config": self.config.model_dump(mode="json"),
            "planned_games": len(self.plans),
            "completed_games": self.completed_games,
            "resumed_games": self.resumed_games,
            "failed_games": self.failed_games,
            "budget": self.budget.as_dict(),
            "duration_s": round(self.duration_s, 3),
            "populations": [p.name for p in self.config.populations],
        }


class BenchmarkRunner:
    """Executes a :class:`BenchmarkConfig`."""

    def __init__(
        self,
        config: BenchmarkConfig,
        *,
        builder: AgentBuilder | None = None,
        git_sha: str | None = None,
        git_dirty: bool | None = None,
    ) -> None:
        validate_runtime(config)
        self.config = config
        self.budget = BudgetGuard(
            max_cost_usd=config.budget.max_cost_usd,
            max_calls=config.budget.max_calls,
            max_games=config.budget.max_games,
            max_consecutive_provider_failures=config.budget.max_consecutive_provider_failures,
            max_call_cost_usd=config.budget.max_call_cost_usd,
        )
        self.builder = builder or AgentBuilder(
            {agent.id: agent for agent in config.agents}, budget=self.budget
        )
        self.git_sha = git_sha
        self.git_dirty = git_dirty
        self.provenance = implementation_provenance()
        from hashlib import sha256  # noqa: PLC0415
        from pathlib import Path  # noqa: PLC0415

        self.provenance["custom_pricing"] = {
            agent.id: sha256(
                Path(agent.params["provider"]["pricing_path"]).read_bytes()
            ).hexdigest()
            for agent in config.agents
            if agent.params.get("provider", {}).get("pricing_path")
        }
        self.budget_carryover: dict[str, Any] = {}
        self.outcome = self._new_outcome()

    def _new_outcome(self) -> RunOutcome:
        return RunOutcome(
            config=self.config,
            config_hash=self.config.config_hash(),
            plans=self.plan(),
            budget=self.budget,
            git_sha=self.git_sha,
            git_dirty=self.git_dirty,
            provenance=self.provenance,
            budget_carryover=self.budget_carryover,
        )

    def plan(self) -> list[GamePlan]:
        """Enumerate the games this config describes."""
        return build_plan(
            populations=[(p.name, p.agents) for p in self.config.populations],
            deals=self.config.deals,
            seed_start=self.config.seed_start,
            rules=self.config.rules.to_engine(),
            seat_rotation=self.config.seat_rotation,
            deal_indices={
                p.name: p.deal_indices
                for p in self.config.populations
                if p.deal_indices is not None
            },
        )

    async def run(
        self,
        *,
        progress: ProgressCallback | None = None,
        sink: GameSink | None = None,
        skip: Collection[str] = (),
    ) -> RunOutcome:
        """Play every planned game, subject to the budget.

        Args:
            progress: Called after each finished game with ``(done, total, result)``.
            sink: Receives each game as soon as it finishes.
            skip: Game ids already on record from an earlier attempt.

        Results are returned in plan order regardless of completion order, so a run is
        reproducible even though games finish out of sequence. :attr:`outcome` is
        populated as the run progresses, so it is usable even if this coroutine is
        cancelled.
        """
        outcome = self.outcome = self._new_outcome()
        outcome.started_at = time.time()
        if sink is not None and isinstance(sink, CallJournal):
            self.builder.call_journal = sink
        pending = [plan for plan in outcome.plans if plan.game_id not in skip]
        outcome.resumed_games = len(outcome.plans) - len(pending)
        game_config = self.config.to_game_config()
        semaphore = asyncio.Semaphore(self.config.concurrency)
        completed: dict[str, GameResult] = {}

        async def play(plan: GamePlan) -> None:
            async with semaphore:
                if not await self.budget.admit_game():
                    return
                try:
                    agents = [self.builder.build(agent_id) for agent_id in plan.seating]
                    engine = GameEngine(
                        game_id=plan.game_id,
                        seed=plan.deal_seed,
                        agents=agents,
                        config=game_config,
                        deal=plan.deal,
                        abort_check=lambda: self.budget.halt_reason,
                    )
                    result = await engine.run()
                except Exception as exc:  # one broken game must not take the run with it
                    outcome.failed_games.append(
                        {"game_id": plan.game_id, "error": f"{type(exc).__name__}: {exc}"}
                    )
                    if sink is not None:
                        sink.game_failed(plan, exc)
                    return
                completed[plan.game_id] = result
                if sink is not None:
                    sink.game_finished(result, plan)
                await self.budget.record_game()
                if progress is not None:
                    progress(len(completed) + outcome.resumed_games, len(outcome.plans), result)

        try:
            await asyncio.gather(*(play(plan) for plan in pending))
        except asyncio.CancelledError:
            outcome.interrupted = True
            raise
        finally:
            outcome.results = [
                completed[p.game_id] for p in outcome.plans if p.game_id in completed
            ]
            outcome.finished_at = time.time()
            await self.builder.aclose()
        return outcome


def estimate_run(config: BenchmarkConfig, *, llm_agent_ids: Sequence[str] = ()) -> dict[str, Any]:
    """Project the size and cost of a run before paying for it.

    The estimate is deliberately an upper bound on calls: it assumes every decision
    opportunity is taken and no prompt cache hits. Token counts come from the
    configured per-model estimates, so they are as good as those numbers and no better.
    """
    games = config.total_games
    per_game_decisions = config.market.max_decisions
    if per_game_decisions is None:
        seconds = config.rules.duration_ms / 1000
        per_game_decisions = int(
            seconds * config.market.consideration_rate_hz * config.rules.num_players
        )

    llm_seats = set(llm_agent_ids) or {agent.id for agent in config.agents if agent.type == "llm"}
    calls_per_game = 0
    for population in config.populations:
        seats = sum(1 for agent_id in population.agents if agent_id in llm_seats)
        calls_per_game = max(calls_per_game, seats)
    share = calls_per_game / config.rules.num_players if config.rules.num_players else 0.0

    return {
        "games": games,
        "decisions_per_game": per_game_decisions,
        "total_decisions": games * per_game_decisions,
        "llm_seats_per_game": calls_per_game,
        "estimated_model_calls": int(games * per_game_decisions * share),
        "budget": {
            "max_cost_usd": config.budget.max_cost_usd,
            "max_calls": config.budget.max_calls,
            "max_games": config.budget.max_games,
        },
    }
