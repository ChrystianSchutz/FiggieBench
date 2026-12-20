"""Writing and reading benchmark result artefacts.

A run directory is the unit of publication. It contains everything needed to check the
numbers without rerunning any model:

``manifest.json``
    Config, config hash, git SHA and dirty flag, versions, budget, run status. Written
    when the run starts and rewritten when it ends.
``games.jsonl``
    One complete game per line, sufficient for exact replay. **Append-only**: each game
    is written and flushed to disk the moment it finishes, so an interrupted run keeps
    every finished game and ``figgiebench run --resume`` continues from there.
``run.log``
    One timestamped line per finished, voided or crashed game.
``failed-games.jsonl``
    Games that raised instead of finishing, with the error.
``void-games.jsonl``
    Void games set aside by ``--resume`` so they can be replayed with a new budget.
``games.parquet``, ``decisions.parquet``, ``events.parquet``
    Flat tables for analysis, rebuilt from ``games.jsonl`` when the run ends.
``summary.json``, ``leaderboard.csv``, ``report.md``
    Written by the evaluation layer.
``provider-outcomes.csv``, ``provider-errors.csv``
    Call reliability, token, retry, latency, cost, and grouped failure diagnostics.

Every game carries a ``status``. A ``void`` game is one in which some seat could not
play honestly -- the game was aborted, a model call was skipped for budget, the key or
the model route was refused, or an agent crashed -- and the analysis never scores it.
"""

from __future__ import annotations

import dataclasses
import os
import traceback
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import orjson
import polars as pl

from figgiebench.engine.actions import RejectionReason
from figgiebench.engine.cards import ALL_DECK_CONFIGURATIONS, Suit, SuitCounts
from figgiebench.engine.config import GameConfig, MarketConfig, Scheduler
from figgiebench.engine.deal import Deal
from figgiebench.engine.game import GameResult
from figgiebench.engine.state import GameRules
from figgiebench.providers.base import LLMRequest, LLMResponse
from figgiebench.runner.rotation import GamePlan
from figgiebench.runner.tournament import RunOutcome
from figgiebench.telemetry.usage import CallOutcome

_JSON_OPTIONS = orjson.OPT_SERIALIZE_NUMPY
"""Numpy scalars can reach a log through agent metadata; serialise rather than crash."""

_SUITS = [suit.value for suit in Suit]
_LOG_DETAIL = 160
"""Characters of a failure message kept on a ``run.log`` line; the full text is in the game."""

_SEAT_LOST_OUTCOMES = frozenset(
    {CallOutcome.ACCOUNT_LIMITED.value, CallOutcome.UNAVAILABLE_MODEL.value}
)
"""Call outcomes after which the seat was not really playing, so the game cannot count."""

__all__ = [
    "ResumeState",
    "RunWriter",
    "decision_rows",
    "event_rows",
    "game_record",
    "game_rows",
    "load_call_records",
    "load_game_records",
    "read_deal",
    "read_game_config",
    "record_status",
    "write_provider_diagnostics",
    "write_run",
]


# ------------------------------------------------------------------ encoding


def _config_record(config: GameConfig) -> dict[str, Any]:
    """Serialise the engine configuration for a game log."""
    market = dataclasses.asdict(config.market)
    market["scheduler"] = config.market.scheduler.value
    return {"rules": dataclasses.asdict(config.rules), "market": market}


def read_game_config(record: dict[str, Any]) -> GameConfig:
    """Rebuild the engine configuration from a game log entry."""
    payload = record["config"]
    market = dict(payload["market"])
    market["scheduler"] = Scheduler(market["scheduler"])
    market["action_latency_ms"] = dict(market.get("action_latency_ms") or {})
    return GameConfig(rules=GameRules(**payload["rules"]), market=MarketConfig(**market))


def read_deal(record: dict[str, Any]) -> Deal:
    """Rebuild the deal from a game log entry."""
    payload = record["deal"]
    configuration = ALL_DECK_CONFIGURATIONS[payload["deck_configuration_index"]]
    hands = tuple(SuitCounts(**hand) for hand in payload["hands"])
    return Deal(configuration=configuration, hands=hands)


def game_record(result: GameResult, plan: GamePlan | None = None) -> dict[str, Any]:
    """Full JSON record for one game, sufficient for replay, with its scoring status."""
    record = result.as_dict()
    record["config"] = _config_record(result.config)
    if plan is not None:
        record["population"] = plan.population
        record["deal_index"] = plan.deal_index
        record["rotation"] = plan.rotation
        record["block_id"] = plan.block_id
    kind, detail = _void_reason(record)
    record["status"] = "complete" if kind is None else "void"
    record["void_kind"] = kind
    record["void_reason"] = detail
    return record


def record_status(record: Mapping[str, Any]) -> tuple[str | None, str | None]:
    """Why a stored game cannot be scored, as ``(kind, detail)``; ``(None, None)`` if it can.

    Records written before games carried a status are classified from their contents.
    """
    if "status" in record:
        if record["status"] == "complete":
            return None, None
        return record.get("void_kind") or "void", record.get("void_reason")
    return _void_reason(record)


def _void_reason(record: Mapping[str, Any]) -> tuple[str | None, str | None]:
    if record.get("ended_reason") == "aborted":
        metadata = record.get("metadata") or {}
        return "aborted", str(metadata.get("abort_reason"))
    for decision in record.get("decisions", ()):
        metadata = decision.get("metadata") or {}
        usage = decision.get("usage") or {}
        who = f"{decision.get('player_id')}: {decision.get('failure')}"
        if metadata.get("skipped"):
            return "call_skipped", who
        if usage.get("outcome") in _SEAT_LOST_OUTCOMES:
            return str(usage["outcome"]), who
        if metadata.get("failure_kind") == RejectionReason.AGENT_ERROR.value:
            return "agent_error", who
    return None, None


# -------------------------------------------------------------------- tables


def game_rows(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """One row per seat in one stored game."""
    kind, _ = record_status(record)
    trades = sum(1 for event in record["events"] if event.get("event_type") == "trade")
    rows: list[dict[str, Any]] = []
    for outcome in record["outcomes"]:
        stats = outcome["stats"]
        usage = outcome["usage"]
        row: dict[str, Any] = {
            "game_id": record["game_id"],
            "population": record.get("population", ""),
            "block_id": record.get("block_id", record["game_id"]),
            "deal_index": record.get("deal_index", 0),
            "rotation": record.get("rotation", 0),
            "seed": record["seed"],
            "benchmark_version": record["benchmark_version"],
            "goal_suit": record["goal_suit"],
            "goal_size": record["goal_size"],
            "ended_reason": record["ended_reason"],
            "status": "complete" if kind is None else "void",
            "void_kind": kind,
            "trades": trades,
            "player_id": outcome["player_id"],
            "seat": outcome["seat"],
            "agent_kind": outcome["agent_kind"],
            "net_profit": outcome["net_profit"],
            "final_wealth": outcome["final_wealth"],
            "final_cash": outcome["final_cash"],
            "trading_pnl": outcome["trading_pnl"],
            "goal_cards": outcome["goal_cards"],
            "card_payout": outcome["card_payout"],
            "majority_share": outcome["majority_share"],
            "won_majority": outcome["won_majority"],
            "tied_for_majority": outcome["tied_for_majority"],
            "actions": sum(stats["actions_requested"].values()),
            "rejections": sum(stats["rejections"].values()),
            "illegal_action_rate": stats["illegal_action_rate"],
            "quotes_posted": stats["quotes_posted"],
            "quotes_cancelled": stats["quotes_cancelled"],
            "trades_as_aggressor": stats["trades_as_aggressor"],
            "trades_as_passive": stats["trades_as_passive"],
            "cash_spent": stats["cash_spent"],
            "cash_received": stats["cash_received"],
            "model_calls": usage["calls"],
            "model_failures": usage["failures"],
            "input_tokens": usage["input_tokens"],
            "cached_input_tokens": usage["cached_input_tokens"],
            "cache_write_tokens": usage["cache_write_tokens"],
            "output_tokens": usage["output_tokens"],
            "reasoning_tokens": usage["reasoning_tokens"],
            "cost_usd": usage["cost_usd"],
            "latency_ms": usage["latency_ms"],
        }
        for suit in _SUITS:
            row[f"initial_{suit}"] = outcome["initial_hand"][suit]
            row[f"final_{suit}"] = outcome["final_hand"][suit]
            row[f"bought_{suit}"] = stats["cards_bought"][suit]
            row[f"sold_{suit}"] = stats["cards_sold"][suit]
        rows.append(row)
    return rows


def decision_rows(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """One row per decision in one stored game, flattened for analysis."""
    kind, _ = record_status(record)
    duration = record["config"]["rules"]["duration_ms"]
    goal_suit = record["goal_suit"]
    rows: list[dict[str, Any]] = []
    for decision in record["decisions"]:
        belief = decision.get("belief") or {}
        usage = decision.get("usage") or {}
        reference = decision.get("reference") or {}
        reference_goal = reference.get("p_goal", {})
        requested = decision["requested_action"]
        metadata = decision.get("metadata")
        rows.append(
            {
                "game_id": record["game_id"],
                "population": record.get("population", ""),
                "block_id": record.get("block_id", record["game_id"]),
                "status": "complete" if kind is None else "void",
                "decision_index": decision["decision_index"],
                "player_id": decision["player_id"],
                "seat": decision["seat"],
                "observed_at_ms": decision["observed_at_ms"],
                "applied_at_ms": decision["applied_at_ms"],
                "elapsed_fraction": decision["observed_at_ms"] / duration if duration else 0.0,
                "observation_digest": decision["observation_digest"],
                "action_type": requested.get("type"),
                "action_suit": requested.get("suit"),
                "action_price": requested.get("price"),
                "normalized_type": decision["normalized_action"].get("type"),
                "accepted": decision["accepted"],
                "rejection": decision["rejection"],
                "failure": decision["failure"],
                "raw_response": decision.get("raw_response"),
                "trade_price": decision["trade_price"],
                "trade_suit": decision["trade_suit"],
                "goal_suit": goal_suit,
                "belief_true_goal": belief.get(goal_suit),
                **{f"belief_{suit}": belief.get(suit) for suit in _SUITS},
                **{f"reference_p_{suit}": reference_goal.get(suit) for suit in _SUITS},
                "reference_true_goal": reference.get("true_goal_p"),
                "reference_ev_buy": reference.get("ev_buy"),
                "reference_ev_sell": reference.get("ev_sell"),
                "reference_fair_mid": reference.get("fair_mid"),
                "wall_latency_ms": decision["wall_latency_ms"],
                "input_tokens": usage.get("input_tokens"),
                "cached_input_tokens": usage.get("cached_input_tokens"),
                "cache_write_tokens": usage.get("cache_write_tokens"),
                "output_tokens": usage.get("output_tokens"),
                "reasoning_tokens": usage.get("reasoning_tokens"),
                "cost_usd": usage.get("cost_usd"),
                "call_outcome": usage.get("outcome"),
                "attempts": usage.get("attempts"),
                "metadata": orjson.dumps(metadata, option=_JSON_OPTIONS).decode()
                if metadata
                else None,
            }
        )
    return rows


def event_rows(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """One row per market event in one stored game."""
    return [
        {"game_id": record["game_id"], "population": record.get("population", ""), **event}
        for event in record["events"]
    ]


# --------------------------------------------------------------------- files


@dataclass(frozen=True, slots=True)
class ResumeState:
    """What an earlier attempt left in a run directory.

    Attributes:
        completed_ids: Scorable games already on record; a resumed run skips them.
        void_games: Void games moved to ``void-games.jsonl`` so they are played again.
        torn_lines: Unreadable trailing lines dropped (a write cut off by a crash).
        spent_usd: Priced spend of every game on record, voided ones included.
        calls: Model calls made by those games.
        priced_calls: Calls with a known price.
        unpriced_calls: Calls with no per-call price (subscription mode).
    """

    completed_ids: frozenset[str]
    void_games: int
    torn_lines: int
    spent_usd: float
    calls: int
    priced_calls: int
    unpriced_calls: int
    unresolved_calls: int = 0


class RunWriter:
    """Writes a run directory incrementally.

    Implements :class:`~figgiebench.runner.tournament.GameSink`: the runner hands every
    game over the moment it finishes, and the game is on disk before the next one does.
    """

    def __init__(self, directory: str | Path) -> None:
        self.path = Path(directory)
        self.scorable_games = 0
        self.void_games = 0
        self.attempt_id = uuid4().hex
        self._origin_manifest: dict[str, Any] | None = None

    @property
    def games_path(self) -> Path:
        """The append-only game log."""
        return self.path / "games.jsonl"

    @property
    def has_games(self) -> bool:
        """Whether the directory already holds games from an earlier attempt."""
        return self.games_path.exists() and self.games_path.stat().st_size > 0

    # --------------------------------------------------------------- resume

    def prepare_resume(
        self, config_hash: str, *, provenance: Mapping[str, Any] | None = None
    ) -> ResumeState:
        """Keep the scorable games of an earlier attempt and set the void ones aside.

        Raises:
            ValueError: If the directory was produced by a different config.
        """
        manifest_path = self.path / "manifest.json"
        self._check_resume_identity(manifest_path, config_hash, provenance)

        records, torn = _read_records(self.games_path)
        void_path = self.path / "void-games.jsonl"
        earlier_void, _ = _read_records(void_path)

        complete: dict[str, dict[str, Any]] = {}
        void: list[dict[str, Any]] = []
        for record in records:
            kind, _ = record_status(record)
            if kind is None:
                complete.setdefault(str(record["game_id"]), record)
            else:
                void.append(record)

        spent, calls, priced, unpriced, unresolved = _call_accounting(
            [*records, *earlier_void], _journal_calls(self.path / "calls.jsonl")
        )
        if void:
            for record in void:
                self._append_json("void-games.jsonl", record)
        temporary = self.games_path.with_suffix(".jsonl.tmp")
        with temporary.open("wb") as handle:
            for record in complete.values():
                handle.write(orjson.dumps(record, option=_JSON_OPTIONS) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(self.games_path)

        return ResumeState(
            completed_ids=frozenset(complete),
            void_games=len(void),
            torn_lines=torn,
            spent_usd=spent,
            calls=calls,
            priced_calls=priced,
            unpriced_calls=unpriced,
            unresolved_calls=unresolved,
        )

    def _check_resume_identity(
        self, manifest_path: Path, config_hash: str, provenance: Mapping[str, Any] | None
    ) -> None:
        if manifest_path.exists():
            previous = orjson.loads(manifest_path.read_bytes())
            recorded = previous.get("config_hash")
            if recorded and recorded != config_hash:
                msg = (
                    f"{self.path} was produced by config {recorded[:12]}, not "
                    f"{config_hash[:12]}; resuming would mix two experiments"
                )
                raise ValueError(msg)
            if provenance is not None and previous.get("provenance") != dict(provenance):
                msg = (
                    "implementation, prompts or dependencies changed; "
                    "start a new run instead of mixing experiments"
                )
                raise ValueError(msg)
            self._origin_manifest = previous.get("origin_manifest") or previous
        elif provenance is not None:
            msg = "missing manifest provenance; legacy artifacts cannot be resumed safely"
            raise ValueError(msg)

    # ------------------------------------------------------------- lifecycle

    def start(self, manifest: Mapping[str, Any], *, resume: bool = False) -> None:
        """Create the directory and record that a run is under way."""
        self.path.mkdir(parents=True, exist_ok=True)
        if not resume:
            for name in (
                "games.jsonl",
                "failed-games.jsonl",
                "void-games.jsonl",
                "run.log",
                "calls.jsonl",
                "attempts.jsonl",
            ):
                (self.path / name).unlink(missing_ok=True)
            self._origin_manifest = None
        self.attempt_id = uuid4().hex
        self.games_path.touch()
        if self._origin_manifest is None:
            self._origin_manifest = dict(manifest)
        if resume:
            _repair_journal_tail(self.path / "calls.jsonl")
        self._append_json(
            "attempts.jsonl",
            {"attempt_id": self.attempt_id, "event": "started", "manifest": dict(manifest)},
        )
        self._write_manifest(manifest)
        self.log(
            f"{'resumed' if resume else 'started'} {manifest.get('config', {}).get('name')}: "
            f"{manifest.get('planned_games')} planned games, commit {manifest.get('git_sha')}"
            f"{' (dirty)' if manifest.get('git_dirty') else ''}"
        )

    def game_finished(self, result: GameResult, plan: GamePlan | None) -> None:
        """Append one game to ``games.jsonl`` and force it to disk."""
        record = game_record(result, plan)
        record["attempt_id"] = self.attempt_id
        with self.games_path.open("ab") as handle:
            handle.write(orjson.dumps(record, option=_JSON_OPTIONS) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())

        usage = [outcome["usage"] for outcome in record["outcomes"]]
        cost = sum(float(u["cost_usd"] or 0.0) for u in usage)
        status = record["status"]
        if record["void_kind"]:
            status += f" ({record['void_kind']}: {str(record['void_reason'])[:_LOG_DETAIL]})"
        self.log(
            f"game {record['game_id']} {status} ended={record['ended_reason']} "
            f"trades={sum(1 for e in record['events'] if e.get('event_type') == 'trade')} "
            f"calls={sum(int(u['calls']) for u in usage)} "
            f"failures={sum(int(u['failures']) for u in usage)} cost=${cost:.4f}"
        )

    def game_failed(self, plan: GamePlan, error: BaseException) -> None:
        """Record a game that raised instead of finishing."""
        entry = {
            "game_id": plan.game_id,
            "population": plan.population,
            "block_id": plan.block_id,
            "error": f"{type(error).__name__}: {error}",
            "traceback": "".join(traceback.format_exception(error)),
        }
        with (self.path / "failed-games.jsonl").open("ab") as handle:
            handle.write(orjson.dumps(entry) + b"\n")
        self.log(f"game {plan.game_id} CRASHED: {entry['error']}")

    def log(self, message: str) -> None:
        """Append one timestamped line to ``run.log``."""
        self.path.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(tz=UTC).isoformat(timespec="seconds")
        with (self.path / "run.log").open("a", encoding="utf-8") as handle:
            handle.write(f"{stamp} {message}\n")

    def finalize(self, manifest: Mapping[str, Any]) -> Path:
        """Rebuild the flat tables from ``games.jsonl`` and write the final manifest.

        Safe to call after a crash or an interruption: it reads only what is on disk.
        """
        self.path.mkdir(parents=True, exist_ok=True)
        games: list[dict[str, Any]] = []
        decisions: list[dict[str, Any]] = []
        events: list[dict[str, Any]] = []
        calls = _journal_calls(self.path / "calls.jsonl")
        legacy_spent = 0.0
        legacy_calls = legacy_priced = legacy_unpriced = 0
        self.scorable_games = self.void_games = 0
        if self.games_path.exists():
            for record in load_game_records(self.games_path):
                old_cost, old_count, old_priced, old_unpriced, _ = _call_accounting(
                    [record], calls, include_journal=False
                )
                legacy_spent += old_cost
                legacy_calls += old_count
                legacy_priced += old_priced
                legacy_unpriced += old_unpriced
                games.extend(game_rows(record))
                decisions.extend(decision_rows(record))
                events.extend(event_rows(record))
                if record_status(record)[0] is None:
                    self.scorable_games += 1
                else:
                    self.void_games += 1

        _write_table(games, self.path / "games.parquet")
        _write_table(decisions, self.path / "decisions.parquet")
        _write_table(events, self.path / "events.parquet")
        all_calls = load_call_records(self.path)
        _write_table(all_calls, self.path / "calls.parquet")
        _write_provider_diagnostics(pl.DataFrame(all_calls, infer_schema_length=None), self.path)

        final = {
            **manifest,
            "scorable_games": self.scorable_games,
            "void_games": self.void_games,
        }
        self._write_manifest(final)
        self._append_json(
            "attempts.jsonl",
            {"attempt_id": self.attempt_id, "event": "finished", "manifest": final},
        )
        spent, count, priced, unpriced, unresolved = _call_accounting([], calls)
        spent += legacy_spent
        count += legacy_calls
        priced += legacy_priced
        unpriced += legacy_unpriced
        (self.path / "billing.json").write_bytes(
            orjson.dumps(
                {
                    "known_cost_usd": spent,
                    "calls": count,
                    "priced_calls": priced,
                    "unpriced_calls": unpriced,
                    "unresolved_calls": unresolved,
                    "total_cost_usd": spent if unpriced == 0 else None,
                    "source": "durable call journal; includes void and interrupted games",
                },
                option=orjson.OPT_INDENT_2,
            )
        )
        self.log(
            f"finalised: status={final.get('status')} scorable={self.scorable_games} "
            f"void={self.void_games} failed={len(final.get('failed_games') or [])} "
            f"stop_reason={str(final.get('budget', {}).get('stop_reason'))[:_LOG_DETAIL]}"
        )
        return self.path

    def call_started(
        self, game_id: str, player_id: str, request: LLMRequest, provider: Mapping[str, Any]
    ) -> str:
        """Force a request to disk before entering the provider adapter."""
        call_id = uuid4().hex
        self._append_json(
            "calls.jsonl",
            {
                "call_id": call_id,
                "attempt_id": self.attempt_id,
                "event": "started",
                "game_id": game_id,
                "player_id": player_id,
                "provider": dict(provider),
                "request": dataclasses.asdict(request),
            },
        )
        return call_id

    def call_finished(
        self, call_id: str, response: LLMResponse | None, error: str | None = None
    ) -> None:
        """Force raw response and accounting to disk before parsing or market execution."""
        self._append_json(
            "calls.jsonl",
            {
                "call_id": call_id,
                "attempt_id": self.attempt_id,
                "event": "returned" if response is not None else "uncertain",
                "text": response.text if response is not None else None,
                "payload": response.payload if response is not None else None,
                "usage": response.usage.as_dict() if response is not None else None,
                "finish_reason": response.finish_reason if response is not None else None,
                "response_metadata": response.metadata if response is not None else None,
                "error": error,
            },
        )

    def reconcile_call(
        self, call_id: str, cost_usd: float, *, evidence: str, response_id: str | None = None
    ) -> None:
        """Attach an explicitly supplied provider-ledger charge to an uncertain call."""
        import math  # noqa: PLC0415

        calls = _journal_calls(self.path / "calls.jsonl")
        if (
            call_id not in calls
            or not evidence.strip()
            or not math.isfinite(cost_usd)
            or cost_usd < 0
        ):
            msg = (
                "reconciliation needs an existing call, finite nonnegative cost "
                "and billing evidence"
            )
            raise ValueError(msg)
        previous = calls[call_id].get("usage")
        if previous is not None and previous.get("cost_usd") is not None:
            msg = "call already has a known charge"
            raise ValueError(msg)
        _repair_journal_tail(self.path / "calls.jsonl")
        self._append_json(
            "calls.jsonl",
            {
                "call_id": call_id,
                "event": "reconciled",
                "evidence": evidence,
                "usage": {
                    **(previous or {}),
                    "cost_usd": cost_usd,
                    "outcome": (previous or {}).get("outcome", "provider_error"),
                },
                "response_metadata": {"response_id": response_id},
            },
        )

    def _append_json(self, name: str, value: Mapping[str, Any]) -> None:
        self.path.mkdir(parents=True, exist_ok=True)
        with (self.path / name).open("ab") as handle:
            handle.write(
                orjson.dumps(
                    {"at": datetime.now(tz=UTC).isoformat(), **value}, option=_JSON_OPTIONS
                )
                + b"\n"
            )
            handle.flush()
            os.fsync(handle.fileno())

    def _write_manifest(self, manifest: Mapping[str, Any]) -> None:
        value = {
            **manifest,
            "attempt_id": self.attempt_id,
            "origin_manifest": self._origin_manifest,
        }
        temporary = self.path / "manifest.json.tmp"
        with temporary.open("wb") as handle:
            handle.write(orjson.dumps(value, option=orjson.OPT_INDENT_2 | _JSON_OPTIONS))
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(self.path / "manifest.json")


def _journal_calls(path: Path) -> dict[str, dict[str, Any]]:
    """Merge call lifecycle events, retaining admissions without known responses."""
    calls: dict[str, dict[str, Any]] = {}
    entries, _ = _read_records(path)
    for entry in entries:
        call_id = str(entry["call_id"])
        calls[call_id] = {**calls.get(call_id, {}), **entry}
    return calls


def _repair_journal_tail(path: Path) -> None:
    if not path.exists():
        return
    records, torn = _read_records(path)
    if torn:
        with path.open("wb") as handle:
            for record in records:
                handle.write(orjson.dumps(record, option=_JSON_OPTIONS) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
    elif path.stat().st_size and not path.read_bytes().endswith(b"\n"):
        with path.open("ab") as handle:
            handle.write(b"\n")
            handle.flush()
            os.fsync(handle.fileno())


def _call_accounting(
    records: Sequence[Mapping[str, Any]],
    journal: Mapping[str, Mapping[str, Any]],
    *,
    include_journal: bool = True,
) -> tuple[float, int, int, int, int]:
    """Count each call once; retain known subtotals from mixed-cost games."""
    usages = [
        decision["usage"]
        for record in records
        for decision in record.get("decisions", ())
        if decision.get("usage") is not None
        and (decision.get("metadata") or {}).get("call_id") not in journal
    ]
    unresolved = 0
    if include_journal:
        unresolved = sum(call.get("usage") is None for call in journal.values())
        usages.extend(call.get("usage") or {"cost_usd": None} for call in journal.values())
    known = [float(usage["cost_usd"]) for usage in usages if usage.get("cost_usd") is not None]
    partial = (
        sum(
            float((call.get("response_metadata") or {}).get("known_final_attempt_cost_usd") or 0)
            for call in journal.values()
            if (call.get("usage") or {}).get("cost_usd") is None
        )
        if include_journal
        else 0.0
    )
    return sum(known) + partial, len(usages), len(known), len(usages) - len(known), unresolved


def write_run(outcome: RunOutcome, directory: str | Path) -> Path:
    """Write every artefact for an in-memory run in one go.

    The CLI writes incrementally through :class:`RunWriter`; this is the same output for
    callers that already hold a finished :class:`RunOutcome`.

    Returns:
        The run directory.
    """
    writer = RunWriter(directory)
    writer.start(outcome.manifest())
    plans = {plan.game_id: plan for plan in outcome.plans}
    for result in outcome.results:
        writer.game_finished(result, plans.get(result.game_id))
    return writer.finalize(outcome.manifest())


def _write_table(rows: Sequence[dict[str, Any]], path: Path) -> None:
    """Write rows to Parquet, tolerating an empty run."""
    frame = pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame()
    frame.write_parquet(path)


def write_provider_diagnostics(directory: str | Path) -> None:
    """Regenerate provider-health CSVs, retaining archived and unfinished calls."""
    path = Path(directory)
    frame = pl.DataFrame(load_call_records(path), infer_schema_length=None)
    _write_provider_diagnostics(frame, path)


def load_call_records(directory: str | Path) -> list[dict[str, Any]]:
    """Join lifetime admissions to parsed decisions without losing earlier failures.

    The journal controls billing; stored decisions control semantic validity. A raw
    HTTP success without a stored parsed decision is unverified, never a usable call.
    Reconciliation changes billing only. Returned failures keep their original outcome.
    """
    path = Path(directory)
    journal = _journal_calls(path / "calls.jsonl")
    parsed: dict[str, dict[str, Any]] = {}
    legacy: list[dict[str, Any]] = []
    for name in ("games.jsonl", "void-games.jsonl"):
        records, _ = _read_records(path / name)
        for record in records:
            for row in decision_rows(record):
                if row["call_outcome"] is None:
                    continue
                metadata = orjson.loads(row["metadata"]) if row["metadata"] else {}
                call_id = metadata.get("call_id")
                if call_id in journal:
                    parsed[str(call_id)] = row
                else:
                    legacy.append(row)
    rows = legacy
    for call_id, call in journal.items():
        usage = call.get("usage") or {}
        decision = parsed.get(call_id)
        outcome = (
            decision["call_outcome"]
            if decision is not None
            else "unverified"
            if usage.get("outcome") in {"ok", "cached"}
            else usage.get("outcome", "uncertain")
        )
        rows.append(
            {
                "call_id": call_id,
                "game_id": call["game_id"],
                "player_id": call["player_id"],
                "call_outcome": outcome,
                "cost_usd": usage.get("cost_usd"),
                "wall_latency_ms": decision["wall_latency_ms"]
                if decision is not None
                else usage.get("latency_ms"),
                "input_tokens": usage.get("input_tokens", 0),
                "output_tokens": usage.get("output_tokens", 0),
                "reasoning_tokens": usage.get("reasoning_tokens", 0),
                "attempts": usage.get("attempts", 1),
                "failure": decision["failure"] if decision else call.get("error"),
            }
        )
    return rows


def _write_provider_diagnostics(frame: pl.DataFrame, path: Path) -> None:
    """Write compact provider-health tables beside the full decision log."""
    columns = [
        "player_id",
        "call_outcome",
        "calls",
        "input_tokens",
        "output_tokens",
        "reasoning_tokens",
        "cost_usd",
        "mean_latency_ms",
        "mean_attempts",
    ]
    outcome_schema = {
        "player_id": pl.String,
        "call_outcome": pl.String,
        "calls": pl.UInt32,
        "input_tokens": pl.Int64,
        "output_tokens": pl.Int64,
        "reasoning_tokens": pl.Int64,
        "cost_usd": pl.Float64,
        "mean_latency_ms": pl.Float64,
        "mean_attempts": pl.Float64,
    }
    if frame.is_empty():
        pl.DataFrame(schema=outcome_schema).write_csv(path / "provider-outcomes.csv")
        pl.DataFrame(
            schema={
                "player_id": pl.String,
                "call_outcome": pl.String,
                "failure": pl.String,
                "calls": pl.UInt32,
            }
        ).write_csv(path / "provider-errors.csv")
        return

    frame = frame.with_columns(pl.col("wall_latency_ms", "cost_usd").cast(pl.Float64))
    provider_calls = frame.filter(pl.col("call_outcome").is_not_null())
    if provider_calls.is_empty():
        outcomes = pl.DataFrame(schema=outcome_schema)
    else:
        outcomes = (
            provider_calls.group_by("player_id", "call_outcome")
            .agg(
                pl.len().alias("calls"),
                pl.col("input_tokens").sum(),
                pl.col("output_tokens").sum(),
                pl.col("reasoning_tokens").sum(),
                pl.when(pl.col("cost_usd").null_count() == 0)
                .then(pl.col("cost_usd").sum())
                .otherwise(None)
                .alias("cost_usd"),
                pl.col("wall_latency_ms").mean().round(1).alias("mean_latency_ms"),
                pl.col("attempts").cast(pl.Float64).mean().round(2).alias("mean_attempts"),
            )
            .select(columns)
            .sort("player_id", "call_outcome")
        )
    outcomes.write_csv(path / "provider-outcomes.csv")

    errors = (
        frame.filter(pl.col("failure").is_not_null())
        .group_by("player_id", "call_outcome", "failure")
        .len(name="calls")
        .sort("player_id", "call_outcome", "failure")
    )
    errors.write_csv(path / "provider-errors.csv")


def load_game_records(path: str | Path) -> Iterator[dict[str, Any]]:
    """Stream game records from a ``games.jsonl`` file or a run directory.

    A final line that does not parse -- a write cut off by a crash -- is skipped. An
    unparseable line anywhere else is corruption and raises.

    Raises:
        orjson.JSONDecodeError: On a corrupt line that is not the last one.
    """
    source = Path(path)
    if source.is_dir():
        source = source / "games.jsonl"
    with source.open("rb") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                yield orjson.loads(line)
            except orjson.JSONDecodeError:
                if handle.read().strip():
                    raise
                return


def _read_records(path: Path) -> tuple[list[dict[str, Any]], int]:
    """Read every parseable record, counting a torn final line instead of raising."""
    if not path.exists():
        return [], 0
    lines = [line for line in path.read_bytes().splitlines() if line.strip()]
    records: list[dict[str, Any]] = []
    torn = 0
    for index, line in enumerate(lines):
        try:
            records.append(orjson.loads(line))
        except orjson.JSONDecodeError:
            if index != len(lines) - 1:
                raise
            torn = 1
    return records, torn
