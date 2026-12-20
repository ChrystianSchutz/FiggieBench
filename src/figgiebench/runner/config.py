"""Declarative benchmark configuration.

Experiments are files, not command-line archaeology. A run records the SHA-256 of the
config that produced it, so "which prompt, which model version, which opponent
population, which seeds" is answerable from the result directory alone.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from figgiebench.engine.config import GameConfig, MarketConfig, Scheduler
from figgiebench.engine.state import GameRules
from figgiebench.telemetry.hashing import sha256_of

__all__ = [
    "AgentSpec",
    "BenchmarkConfig",
    "BudgetSpec",
    "EvaluationSpec",
    "MarketSpec",
    "PopulationSpec",
    "RulesSpec",
    "load_config",
]


class _Strict(BaseModel):
    """Base model that rejects unknown keys, so a typo in a config is an error."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class RulesSpec(_Strict):
    """Economic parameters. Defaults reproduce official four-player Figgie."""

    num_players: int = 4
    starting_cash: int = 350
    ante: int = 50
    hand_size: int = 10
    card_payout: int = 10
    duration_ms: int = 240_000
    max_quote_price: int = 1_000
    allow_crossing_quotes: bool = True
    require_quote_improvement: bool = True

    def to_engine(self) -> GameRules:
        """Convert to the engine's rule set."""
        return GameRules(**self.model_dump())


class MarketSpec(_Strict):
    """Microstructure and pacing parameters."""

    scheduler: Scheduler = Scheduler.ROUND_ROBIN
    consideration_rate_hz: float = 1.0
    round_robin_interval_ms: int = 500
    max_decisions: int | None = Field(default=200, gt=0)
    max_decisions_per_player: int | None = Field(default=None, gt=0)
    recent_events_window: int = Field(default=20, ge=0)
    action_latency_ms: dict[str, int] = Field(default_factory=dict)
    stop_after_idle_decisions: int | None = Field(default=None, gt=0)

    def to_engine(self) -> MarketConfig:
        """Convert to the engine's market configuration."""
        return MarketConfig(**self.model_dump())


class AgentSpec(_Strict):
    """One participant.

    Attributes:
        id: Identifier used as the player id, in result tables and in populations.
        type: Registered agent type, e.g. ``fundamentalist`` or ``llm``.
        params: Constructor arguments, recorded verbatim in the manifest.
    """

    id: str
    type: str
    params: dict[str, Any] = Field(default_factory=dict)


class PopulationSpec(_Strict):
    """A table: which agents sit down together.

    Ranking a model against a single opponent mix measures that mix as much as the
    model, so a serious config declares several.
    """

    name: str
    agents: list[str]
    deal_indices: list[int] | None = None

    @model_validator(mode="after")
    def _check_unique(self) -> PopulationSpec:
        if len(set(self.agents)) != len(self.agents):
            msg = f"population {self.name!r} seats the same agent twice: {self.agents}"
            raise ValueError(msg)
        if self.deal_indices is not None and (
            not self.deal_indices
            or len(set(self.deal_indices)) != len(self.deal_indices)
            or any(index < 0 for index in self.deal_indices)
        ):
            msg = "deal_indices must be nonempty, unique nonnegative indices"
            raise ValueError(msg)
        return self


class EvaluationSpec(_Strict):
    """Statistical settings for the analysis stage."""

    bootstrap_samples: int = 10_000
    confidence_level: float = 0.95
    belief_checkpoints: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 0.95)
    multiple_comparison_correction: Literal["holm", "none"] = "holm"

    @model_validator(mode="after")
    def _check_ranges(self) -> EvaluationSpec:
        if not 0.5 < self.confidence_level < 1.0:
            msg = f"confidence_level must be in (0.5, 1), got {self.confidence_level}"
            raise ValueError(msg)
        if self.bootstrap_samples < 100:
            msg = "bootstrap_samples below 100 gives meaningless intervals"
            raise ValueError(msg)
        if any(not 0.0 <= c <= 1.0 for c in self.belief_checkpoints):
            msg = f"belief checkpoints must be fractions of the round: {self.belief_checkpoints}"
            raise ValueError(msg)
        return self


class BudgetSpec(_Strict):
    """Hard limits. The runner stops when any is reached.

    A benchmark that can silently spend an unbounded amount of money is not one you
    can run twice.
    """

    max_cost_usd: float | None = Field(default=None, gt=0)
    max_calls: int | None = Field(default=None, gt=0)
    max_games: int | None = Field(default=None, gt=0)
    max_consecutive_provider_failures: int | None = Field(default=20, gt=0)
    max_call_cost_usd: float | None = Field(default=None, gt=0)


class QualitySpec(_Strict):
    """Reliability checks; a gate passes only with sufficient calls per model."""

    min_valid_call_rate: float = Field(default=0.95, ge=0, le=1)
    min_calls_per_model: int = Field(default=30, gt=0)
    max_p95_latency_ms: float = Field(default=120_000, gt=0)
    require_known_cost: bool = True


class PreflightSpec(_Strict):
    """Separate diagnostic seeds with final prompts, routes and market settings."""

    enabled: bool = False
    deals: int = Field(default=3, gt=0)
    seed_start: int = 19_000_000
    max_cost_usd: float = Field(default=0.5, gt=0)
    quality: QualitySpec = Field(default_factory=QualitySpec)
    populations: list[str] | None = None
    max_projected_cost_usd: float | None = Field(default=None, gt=0)
    projection_safety_factor: float = Field(default=1.5, ge=1)
    concurrency: int | None = Field(default=None, gt=0)


class BenchmarkConfig(_Strict):
    """A complete experiment.

    Attributes:
        name: Run name; also the default results subdirectory.
        seed_start: First deal seed. Deal ``i`` uses ``seed_start + i``.
        deals: Number of underlying deals per population.
        seat_rotation: Play every deal once per seating rotation, so each agent holds
            each hand. Mandatory for paired comparisons; see docs/methodology.md.
        concurrency: Games in flight at once. Games are internally sequential, so this
            is what overlaps model latency.
    """

    name: str
    seed_start: int = 10_000
    deals: int = 50
    seat_rotation: bool = True
    concurrency: int = 8
    rules: RulesSpec = Field(default_factory=RulesSpec)
    market: MarketSpec = Field(default_factory=MarketSpec)
    agents: list[AgentSpec]
    populations: list[PopulationSpec]
    evaluation: EvaluationSpec = Field(default_factory=EvaluationSpec)
    budget: BudgetSpec = Field(default_factory=BudgetSpec)
    notes: str = ""
    preflight: PreflightSpec = Field(default_factory=PreflightSpec)
    require_clean_git: bool = False

    @model_validator(mode="after")
    def _check_references(self) -> BenchmarkConfig:
        known = {agent.id for agent in self.agents}
        if len(known) != len(self.agents):
            msg = "agent ids must be unique"
            raise ValueError(msg)
        if not self.populations:
            msg = "at least one population is required"
            raise ValueError(msg)
        if len({population.name for population in self.populations}) != len(self.populations):
            msg = "population names must be unique"
            raise ValueError(msg)
        self.to_game_config()
        if self.preflight.max_projected_cost_usd is not None and (
            self.market.scheduler != Scheduler.ROUND_ROBIN or self.market.max_decisions is None
        ):
            msg = "preflight cost projection requires finite round-robin decisions"
            raise ValueError(msg)
        if self.preflight.enabled and (
            self.seed_start < self.preflight.seed_start + self.preflight.deals
            and self.preflight.seed_start < self.seed_start + self.deals
        ):
            msg = "preflight and final deal seeds must not overlap"
            raise ValueError(msg)
        for population in self.populations:
            if population.deal_indices is not None and any(
                index >= self.deals for index in population.deal_indices
            ):
                msg = f"population {population.name!r}: deal_indices exceed declared deals"
                raise ValueError(msg)
            unknown = [a for a in population.agents if a not in known]
            if unknown:
                msg = f"population {population.name!r} references unknown agents: {unknown}"
                raise ValueError(msg)
            if len(population.agents) != self.rules.num_players:
                msg = (
                    f"population {population.name!r} seats {len(population.agents)} agents "
                    f"but the rules expect {self.rules.num_players}"
                )
                raise ValueError(msg)
        if self.deals < 1:
            msg = "deals must be at least 1"
            raise ValueError(msg)
        if self.concurrency < 1:
            msg = "concurrency must be at least 1"
            raise ValueError(msg)
        self._check_preflight_populations()
        return self

    def _check_preflight_populations(self) -> None:
        selected = self.preflight.populations
        if selected is not None:
            available = {population.name: population for population in self.populations}
            if (
                not selected
                or len(set(selected)) != len(selected)
                or set(selected) - available.keys()
            ):
                msg = "preflight populations must be nonempty, unique declared population names"
                raise ValueError(msg)
            covered = {agent for name in selected for agent in available[name].agents}
            required = {agent.id for agent in self.agents if agent.type == "llm"}
            if not required <= covered:
                msg = "preflight populations must cover every model"
                raise ValueError(msg)

    @property
    def games_per_population(self) -> int:
        """Games played per population, accounting for seat rotation."""
        rotations = self.rules.num_players if self.seat_rotation else 1
        return self.deals * rotations

    @property
    def total_games(self) -> int:
        """Games in the whole run before any budget cap."""
        rotations = self.rules.num_players if self.seat_rotation else 1
        return rotations * sum(
            self.deals if population.deal_indices is None else len(population.deal_indices)
            for population in self.populations
        )

    def agent_spec(self, agent_id: str) -> AgentSpec:
        """Look up one agent's specification."""
        return next(agent for agent in self.agents if agent.id == agent_id)

    def to_game_config(self) -> GameConfig:
        """Engine configuration shared by every game in the run."""
        return GameConfig(rules=self.rules.to_engine(), market=self.market.to_engine())

    def config_hash(self) -> str:
        """SHA-256 of the canonical config. Recorded with every result."""
        return sha256_of(self.model_dump(mode="json"))


def load_config(path: str | Path) -> BenchmarkConfig:
    """Read and validate a YAML benchmark config.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the file is empty or not a mapping.
    """
    file_path = Path(path)
    raw = yaml.safe_load(file_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        msg = f"{file_path} must contain a YAML mapping, got {type(raw).__name__}"
        raise ValueError(msg)
    return BenchmarkConfig.model_validate(raw)
