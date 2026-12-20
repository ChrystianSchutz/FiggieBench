"""Re-execute a deterministic subset of every study field and verify its stored outcomes."""

import argparse
import hashlib
import io
import json
import subprocess
import tarfile
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path
from typing import Any

from scripts import shark_search
from scripts.solver_native_challenge import native_game
from scripts.solver_study import PHASES, play, read_rows, write_json

from figgiebench.runner.config import load_config
from figgiebench.runner.rotation import build_plan


@cache
def committed_package(commit: str) -> str:
    """Rebuild the manifest's package fingerprint from immutable Git objects."""
    raw = subprocess.check_output(["git", "archive", "--format=tar", commit, "src/figgiebench"])
    digest = hashlib.sha256()
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        for item in sorted(archive, key=lambda m: Path(m.name)):
            path = Path(item.name).relative_to("src/figgiebench") if item.isfile() else None
            if path is not None and path.suffix in {".py", ".md", ".yaml", ".json"}:
                digest.update(path.as_posix().encode() + b"\0")
                member = archive.extractfile(item)
                if member is None:
                    raise ValueError(f"Unreadable package file in Git archive: {item.name}")
                content = member.read().replace(b"\r\n", b"\n")
                digest.update(content + b"\0")
    return digest.hexdigest()


def verify_source(manifest: dict[str, Any], script: str, hash_field: str = "script_sha256") -> None:
    sha = manifest["git_sha"]
    if committed_package(sha) != manifest["provenance"]["source_sha256"]:
        raise ValueError(f"Package differs from recorded Git commit {sha}")
    raw = subprocess.check_output(["git", "show", f"{sha}:scripts/{script}"])
    # The historical manifest recorded the working tree's literal line endings.
    lf = raw.replace(b"\r\n", b"\n")
    if manifest[hash_field] not in {
        hashlib.sha256(lf).hexdigest(),
        hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest(),
    }:
        raise ValueError(f"Study runner differs from {sha}:scripts/{script}")


def verify(directory: Path, pool: ProcessPoolExecutor) -> dict[str, Any]:
    rows = read_rows(directory)
    manifest = json.loads((directory / "manifest.json").read_bytes())
    verify_source(manifest, "solver_study.py")
    cfg = load_config(directory / "config.yaml")
    if cfg.config_hash() != manifest["config_hash"]:
        raise ValueError(f"Frozen config hash mismatch for {directory.name}")
    expected = {r["game"]: r for r in rows}
    # Use a result-independent choice. The config hash selects the same deal in every field.
    index = int(cfg.config_hash()[:8], 16) % cfg.deals
    fields = [(p.name, p.agents) for p in cfg.populations]
    plans = build_plan(
        populations=fields,
        deals=cfg.deals,
        seed_start=cfg.seed_start,
        rules=cfg.rules.to_engine(),
        deal_indices={p: [index] for p, _ in fields},
    )
    specs = {a.id: (a.type, a.params) for a in cfg.agents}
    actual = pool.map(play, ((p, specs, cfg.to_game_config()) for p in plans), chunksize=4)
    for row in actual:
        if row != expected[row["game"]]:
            raise ValueError(f"Replay mismatch for {row['game']}")
    return {
        "checked": len(plans),
        "seed": cfg.seed_start + index,
        "table_sha256": manifest["table_sha256"],
    }


def verify_shark(directory: Path, pool: ProcessPoolExecutor) -> dict[str, Any]:
    manifest = json.loads((directory / "manifest.json").read_bytes())
    cfg = manifest["config"]
    verify_source(manifest, "shark_search.py", "runner_sha256")
    verify_source(manifest, "solver_native_challenge.py", "native_runner_sha256")
    seed = cfg["seed_start"] + int(manifest["config_hash"][:8], 16) % cfg["deals"]
    saved = {
        (r["field"], r["candidate"], r["rotation"]): r
        for r in read_rows(directory)
        if r["seed"] == seed
    }
    jobs = [
        (seed, r, field, name, lineup) for field, name, lineup in cfg["lineups"] for r in range(4)
    ]
    for row in pool.map(shark_search.play, jobs):
        key = row["field"], row["candidate"], row["rotation"]
        if json.loads(json.dumps(row)) != saved[key]:
            raise ValueError(f"Shark search replay mismatch for {seed}, {key}")
    return {"checked": len(jobs), "seed": seed, "table_sha256": manifest["table_sha256"]}


def run(root: Path, workers: int) -> None:
    with ProcessPoolExecutor(workers) as pool:
        audit = {phase: verify(root / phase, pool) for phase in PHASES}
        directory = root / "native"
        stored = read_rows(directory)
        manifest = json.loads((directory / "manifest.json").read_bytes())
        verify_source(manifest, "solver_native_challenge.py")
        cfg = manifest["config"]
        seed = cfg["first_seed"] + int(manifest["config_hash"][:8], 16) % cfg["deals"]
        expected = {r["rotation"]: r for r in stored if r["seed"] == seed}
        for row in pool.map(native_game, [(seed, rotation) for rotation in range(4)]):
            if row != expected[row["rotation"]]:
                raise ValueError(f"Native replay mismatch for {seed}/{row['rotation']}")
        audit["native"] = {"checked": 4, "seed": seed, "table_sha256": manifest["table_sha256"]}
        for name in ("shark-dev", "shark-holdout"):
            audit[name] = verify_shark(root / name, pool)
    write_json(root / "replay-audit.json", audit)
    print(f"Verified {sum(p['checked'] for p in audit.values())} tables across {len(audit)} phases")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run(args.root, args.workers)
