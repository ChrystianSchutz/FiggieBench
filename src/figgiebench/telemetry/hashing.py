"""Stable content hashes for configs, prompts and observations.

Reproducibility claims rest on these: a result row records the hash of the config that
produced it, the hash of the prompt that was sent, and the hash of the observation the
model saw. Hashes must therefore be stable across processes and platforms, which rules
out :func:`hash`.
"""

from __future__ import annotations

import hashlib
from typing import Any

import orjson

__all__ = ["canonical_json", "sha256_of", "sha256_text", "short_hash"]


def canonical_json(value: Any) -> bytes:  # noqa: ANN401
    """Serialise ``value`` to JSON with sorted keys and no insignificant whitespace."""
    return orjson.dumps(
        value,
        option=orjson.OPT_SORT_KEYS | orjson.OPT_NON_STR_KEYS | orjson.OPT_SERIALIZE_NUMPY,
    )


def sha256_of(value: Any) -> str:  # noqa: ANN401
    """SHA-256 of the canonical JSON encoding of ``value``."""
    return hashlib.sha256(canonical_json(value)).hexdigest()


def sha256_text(text: str) -> str:
    """SHA-256 of a UTF-8 string. Used for prompt versioning."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def short_hash(digest: str, length: int = 12) -> str:
    """Truncate a hex digest for display in tables and directory names."""
    return digest[:length]
