"""Maintain numbered private operator notes without making any provider calls."""

import argparse
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from figgiebench.runner.artifacts import load_call_records
from figgiebench.runner.config import load_config


def run_key(workspace: Path, directory: Path, storage_root: Path | None = None) -> str:
    """Keep note IDs stable when a run is relocated to an explicit archive root."""
    logical = Path(os.path.abspath(directory))  # noqa: PTH100 - preserve junction names
    relative = logical.relative_to(workspace / "results")
    resolved = logical.resolve()
    if not resolved.is_relative_to(workspace / "results") and (
        storage_root is None or resolved != storage_root.resolve() / relative
    ):
        raise ValueError("External run must match its relative path under --storage-root")
    return logical.relative_to(workspace).as_posix()


def write_note(
    directory: Path,
    config_path: Path | None = None,
    purpose: str = "",
    date: str | None = None,
    command: str | None = None,
    *,
    storage_root: Path | None = None,
) -> None:
    workspace = Path(__file__).resolve().parents[1]
    key = run_key(workspace, directory, storage_root)
    directory = directory.resolve()
    notes = workspace / "results" / "run-notes"
    notes.mkdir(parents=True, exist_ok=True)
    index_path = notes / "index.json"
    index: dict[str, str] = (
        json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else {}
    )
    if key not in index:
        number = len(index) + 1
        stamp = date or datetime.now(UTC).date().isoformat()
        index[key] = f"RUN_{number:04d}_{stamp}.md"
        index_path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    target = notes / index[key]
    previous = target.read_text(encoding="utf-8") if target.exists() else ""
    operator = previous.split("## Operator notes\n", 1)[-1] if previous else ""
    if purpose and not operator:
        operator = purpose + "\n"
    manifest_path = directory / "manifest.json"
    manifest: dict[str, Any] = (
        json.loads(manifest_path.read_bytes()) if manifest_path.exists() else {"status": "planned"}
    )
    config = manifest.get("config")
    if config is None and config_path:
        parsed = load_config(config_path)
        config = parsed.model_dump(mode="json")
        manifest["config_hash"] = parsed.config_hash()
        manifest["planned_games"] = parsed.total_games
    rows = load_call_records(directory)
    unknown = sum(row["cost_usd"] is None for row in rows)
    known = sum(row["cost_usd"] or 0 for row in rows)
    settings = (config or {}).get("budget", {})
    journal = directory / "calls.jsonl"
    evidence = {
        "run_directory": key,
        "physical_directory": str(directory),
        "status": manifest.get("status", "legacy_unverified"),
        "config_hash": manifest.get("config_hash"),
        "git_sha": manifest.get("git_sha"),
        "git_dirty": manifest.get("git_dirty"),
        "source_provenance": manifest.get("provenance"),
        "planned_games": manifest.get("planned_games"),
        "completed_games": manifest.get("completed_games", 0),
        "scorable_games": manifest.get("scorable_games", 0),
        "void_games": manifest.get("void_games", 0),
        "phase_local_call_records": len(rows),
        "phase_local_usable_calls": sum(row["call_outcome"] == "ok" for row in rows),
        "phase_local_known_cost_usd": known,
        "phase_local_unknown_cost_calls": unknown,
        "phase_local_unknown_reserve_usd": unknown * settings["max_call_cost_usd"]
        if settings.get("max_call_cost_usd") is not None
        else None
        if unknown
        else 0,
        "budget_including_any_preflight_carryover": manifest.get("budget"),
        "preflight_carryover_do_not_count_twice": manifest.get("budget_carryover"),
        "call_journal_sha256": hashlib.sha256(journal.read_bytes()).hexdigest()
        if journal.exists()
        else None,
    }
    for name in ("quality", "cost-projection"):
        path = directory / f"{name}.json"
        if path.exists():
            evidence[name] = json.loads(path.read_bytes())
    frozen = target.with_suffix(".yaml")
    if config:
        frozen.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    command = (
        command
        or manifest.get("rerun_command")
        or (
            f".venv\\Scripts\\figgiebench.exe run {frozen.relative_to(workspace)} -o {key} -q"
            if config
            else "Use the frozen manifest config; do not resume after changing treatment or source."
        )
    )
    text = (
        f"# {target.stem}\n\nPrivate operator handoff; do not publish or commit.\n\n"
        f"Updated (UTC): {datetime.now(UTC).isoformat()}\n\n"
        f"## Command / phase\n\n`{command}`\n\n"
        "A finished run must not be launched again at the same output path. Resume only after\n"
        "checking source/config compatibility, known costs and remaining authorization.\n\n"
        f"## Evidence\n\n```json\n{json.dumps(evidence, indent=2)}\n```\n\n"
        f"## Frozen configuration\n\n```json\n{json.dumps(config, indent=2)}\n```\n\n"
        f"## Operator notes\n{operator}"
    )
    target.write_text(text, encoding="utf-8")
    index_text = "# Private run index\n\nRead the latest notes before spending.\n\n"
    for run, filename in index.items():
        index_text += f"- [{filename}]({filename}) — `{run}`\n"
    (notes / "INDEX.md").write_text(index_text, encoding="utf-8")
    print(target.relative_to(workspace))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--purpose", default="")
    parser.add_argument("--date")
    parser.add_argument("--command", help="Exact command for an alternate benchmark harness.")
    parser.add_argument(
        "--storage-root", type=Path, help="Allow a mirrored external results folder."
    )
    arguments = parser.parse_args()
    write_note(
        arguments.directory,
        arguments.config,
        arguments.purpose,
        arguments.date,
        arguments.command,
        storage_root=arguments.storage_root,
    )
