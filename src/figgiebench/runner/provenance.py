"""Content identity for resumes, including source, prompts, prices and dependencies."""

from __future__ import annotations

import hashlib
import importlib.metadata
import sys
from pathlib import Path
from typing import Any

from figgiebench import BENCHMARK_VERSION, __version__


def implementation_provenance() -> dict[str, Any]:
    """Fingerprint the actual installed implementation, including dirty source edits."""
    package = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*")):
        if path.is_file() and path.suffix in {".py", ".md", ".yaml", ".json"}:
            digest.update(path.relative_to(package).as_posix().encode() + b"\0")
            digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    dependencies: dict[str, str] = {}
    for name in (
        "numpy",
        "scipy",
        "pyarrow",
        "polars",
        "pydantic",
        "httpx",
        "tenacity",
        "PyYAML",
        "orjson",
        "anthropic",
    ):
        try:
            dependencies[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            dependencies[name] = "not-installed"
    return {
        "source_sha256": digest.hexdigest(),
        "benchmark_version": BENCHMARK_VERSION,
        "package_version": __version__,
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "dependencies": dependencies,
        "prompt_files": {
            path.name: hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for path in sorted((package / "agents" / "llm" / "prompts").glob("*.md"))
        },
    }
