"""Replaying games from stored result files.

The published claim is that any result can be re-derived from ``config + seed + git
commit`` without calling a model again. This module is that claim made executable:
give it a line from ``games.jsonl`` and it reruns the round from the recorded actions
and checks the final balances.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from figgiebench.agents.replay import ReplayAgent, replay_game
from figgiebench.engine.game import GameEngine, GameResult
from figgiebench.engine.serde import action_from_dict
from figgiebench.runner.artifacts import load_game_records, read_deal, read_game_config

__all__ = ["find_record", "replay_record"]


def find_record(path: str | Path, game_id: str | None = None) -> dict[str, Any]:
    """Load one game record from a run directory or a ``games.jsonl`` file.

    Args:
        path: Run directory, ``games.jsonl`` file, or a single-game JSON line file.
        game_id: Which game to load; defaults to the first record in the file.

    Raises:
        LookupError: If the file holds no games, or none with that id.
    """
    for record in load_game_records(path):
        if game_id is None or record.get("game_id") == game_id:
            return record
    target = f" for game {game_id!r}" if game_id else ""
    msg = f"no game record found in {path}{target}"
    raise LookupError(msg)


async def replay_record(record: dict[str, Any], *, verify: bool = True) -> GameResult:
    """Replay a stored game record.

    Args:
        record: A game record as written by :func:`figgiebench.runner.artifacts.write_run`.
        verify: Check the replayed balances against the stored ones.

    Returns:
        The replayed result.

    Raises:
        ReplayMismatchError: If ``verify`` is set and the replay diverges.
    """
    config = read_game_config(record)
    deal = read_deal(record)
    by_player: dict[str, list[Any]] = {outcome["player_id"]: [] for outcome in record["outcomes"]}
    kinds = {outcome["player_id"]: outcome["agent_kind"] for outcome in record["outcomes"]}
    for decision in record["decisions"]:
        action = (
            decision["normalized_action"]
            if decision.get("metadata", {}).get("unapplied")
            else decision["requested_action"]
        )
        by_player[decision["player_id"]].append(action_from_dict(action))

    agents = [
        ReplayAgent(player_id, actions, source_kind=kinds[player_id])
        for player_id, actions in by_player.items()
    ]
    engine = GameEngine(
        game_id=record["game_id"],
        seed=record["seed"],
        agents=agents,
        config=config,
        deal=deal,
        benchmark_version=record.get("benchmark_version"),
    )
    replayed = await engine.run()
    if verify:
        _verify_against_record(record, replayed)
    return replayed


def _verify_against_record(record: dict[str, Any], replayed: GameResult) -> None:
    """Compare a replay against the stored outcome.

    Raises:
        ReplayMismatchError: On any divergence in settlement or holdings.
    """
    from figgiebench.agents.replay import ReplayMismatchError  # noqa: PLC0415 - narrow use

    problems: list[str] = []
    if record.get("goal_suit") != replayed.settlement.goal_suit.value:
        problems.append("goal_suit differs")
    if record.get("goal_size") != replayed.settlement.goal_size:
        problems.append("goal_size differs")
    for stored in record["outcomes"]:
        actual = replayed.outcome_for(stored["player_id"]).as_dict()
        # Replay agents have different telemetry. All settlement fields must agree,
        # including the net profit consumed directly by the evaluation reports.
        for field in sorted(actual.keys() - {"agent_kind", "stats", "usage", "player_id"}):
            if stored.get(field) != actual[field]:
                problems.append(
                    f"{stored['player_id']}: {field} {stored.get(field)} != {actual[field]}"
                )
    if problems:
        msg = f"replay of {record['game_id']} diverged: " + "; ".join(problems)
        raise ReplayMismatchError(msg)


async def replay_result(result: GameResult) -> GameResult:
    """Replay an in-memory result. Thin wrapper for symmetry with the file path."""
    return await replay_game(result, verify=True)
