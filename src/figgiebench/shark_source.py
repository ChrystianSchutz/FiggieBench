"""Install the pinned optional Shark policy with python -m figgiebench.shark_source."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

COMMIT = "b4750bca9c1dd00f0c8c1232652ce764aa3d1126"
SOURCE_DIR = Path("results") / "external-shark" / COMMIT
BLOBS = {
    "LICENSE": "26eed67b675b82ccd0db3e3fa0f1fa47c6effb16",
    "figgie/engine.py": "cda5e2837aef5c87682279cd8509ba25ba9b4a65",
    "figgie/bots.py": "6d3fabc9ec8a5f15e03d92f3ebcea6f76d7250df",
    "figgie/model.py": "2514583a9eb53ecd1c27866ee2de47e26e95590d",
    "figgie/patterns.py": "63923460b7a41f4359635867eb1978da40dcd709",
    "figgie/shark.py": "df3ff6c456b749730b2ab381c6a2154cb03ebc88",
}


def source_directory(directory: Path | None = None) -> Path:
    """Return the precise checkout directory used for the license and policy modules."""
    selected = directory or Path(os.environ.get("FIGGIEBENCH_SHARK_DIR") or SOURCE_DIR)
    return selected.expanduser().resolve()


def verify_blob(path: str, data: bytes) -> None:
    """Verify the pinned Git blob identity, including its object header."""
    header = f"blob {len(data)}\0".encode("ascii")
    if hashlib.sha1(header + data, usedforsecurity=False).hexdigest() != BLOBS[path]:
        raise ValueError(f"Source hash differs from pinned upstream for {path}")


def fetch_source(directory: Path | None = None) -> Path:
    """Fetch missing files and verify the entire set before installing any additions."""
    root = source_directory(directory)
    missing = {}
    for path in BLOBS:
        target = root / path
        if target.is_file():
            data = target.read_bytes()
        else:
            url = f"https://raw.githubusercontent.com/RasmusCodes/figgie-bot/{COMMIT}/{path}"
            with urlopen(url, timeout=30) as response:
                data = response.read()
            missing[path] = data
        verify_blob(path, data)
    for path, data in missing.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as staging:
            temporary = Path(staging) / target.name
            temporary.write_bytes(data)
            temporary.replace(target)
    return root


def main() -> None:
    """Fetch the optional source into an explicit directory or the configured default."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, help="Destination for LICENSE and figgie/.")
    root = fetch_source(parser.parse_args().directory)
    print(f"Verified {len(BLOBS)} upstream files at {root}")


if __name__ == "__main__":
    main()
