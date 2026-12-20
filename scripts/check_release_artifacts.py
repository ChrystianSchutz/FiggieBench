"""Reject private experiment files and provider keys in built release archives."""

import argparse
import json
import re
import tarfile
import zipfile
from collections.abc import Iterable
from pathlib import Path, PurePosixPath

PRIVATE_DIRECTORIES = {"results", ".git", ".venv", ".codex", ".agents"}
PROVIDER_KEY = re.compile(rb"(?:sk-or-v1-|sk-ant-api\d+-)[A-Za-z0-9_-]{40,}")
PRIVATE_ACCOUNT_FIELDS = {
    "ledger",
    "usage_delta",
    "key_usage",
    "key_usage_delta",
    "unassigned_key_delta",
    "baseline_usage",
    "ledger_delta_usd",
    "ledger_checked_at",
    "reported_minus_ledger_usd",
    "available_credits",
    "total_credits",
}


def private_path(name: str) -> bool:
    path = PurePosixPath(name.replace("\\", "/"))
    return (
        bool(PRIVATE_DIRECTORIES.intersection(path.parts))
        or (path.name.startswith("RUN_") and path.name.endswith(".md"))
        or (path.name.startswith(".env") and path.name != ".env.example")
        or path.name in {"calls.jsonl", "PROMPT.md", "DO_NOT_COMMIT_SCRATCHPAD.md"}
    )


def private_account_fields(value: object) -> bool:
    if isinstance(value, dict):
        return any(str(key).lower() in PRIVATE_ACCOUNT_FIELDS for key in value) or any(
            private_account_fields(child) for child in value.values()
        )
    if isinstance(value, list):
        return any(private_account_fields(child) for child in value)
    return False


def check_members(members: Iterable[tuple[str, bytes]]) -> int:
    count = 0
    for name, content in members:
        if private_path(name):
            raise ValueError(f"Private file in release archive: {name}")
        if PROVIDER_KEY.search(content):
            raise ValueError(f"Provider key pattern in release archive: {name}")
        if name.endswith(".json"):
            try:
                data = json.loads(content)
            except (json.JSONDecodeError, UnicodeDecodeError):
                data = None
            if private_account_fields(data):
                raise ValueError(f"Private account metadata in release archive: {name}")
        count += 1
    return count


def check_archive(path: Path) -> int:
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as archive:
            return check_members(
                (info.filename, archive.read(info))
                for info in archive.infolist()
                if not info.is_dir()
            )
    with tarfile.open(path) as source:
        members = []
        for info in source.getmembers():
            if info.isfile():
                handle = source.extractfile(info)
                if handle is None:
                    raise ValueError(f"Unreadable release member: {info.name}")
                with handle:
                    members.append((info.name, handle.read()))
        return check_members(members)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("dist"))
    directory = parser.parse_args().directory
    archives = sorted([*directory.glob("*.whl"), *directory.glob("*.tar.gz")])
    if not archives:
        raise ValueError("No release archives found")
    files = sum(check_archive(path) for path in archives)
    print(f"Release privacy check passed: {len(archives)} archives, {files} files")
