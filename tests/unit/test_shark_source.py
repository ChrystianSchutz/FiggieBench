"""The installed opt-in downloader verifies all inputs before exposing new source files."""

import hashlib
from io import BytesIO

import pytest

from figgiebench import shark_source
from figgiebench.agents.algorithmic.external_shark import load_upstream


@pytest.fixture
def pinned_downloads(monkeypatch):
    files = {"LICENSE": b"fixture license", "figgie/model.py": b"fixture model"}
    pins = {
        name: hashlib.sha1(
            f"blob {len(content)}\0".encode() + content, usedforsecurity=False
        ).hexdigest()
        for name, content in files.items()
    }
    monkeypatch.setattr(shark_source, "BLOBS", pins)
    requests = []

    def open_pinned(url, timeout):
        origin = f"https://raw.githubusercontent.com/RasmusCodes/figgie-bot/{shark_source.COMMIT}/"
        assert url.startswith(origin)
        path = url.removeprefix(origin)
        requests.append(path)
        return BytesIO(files[path])

    monkeypatch.setattr(shark_source, "urlopen", open_pinned)
    return files, requests


def test_fetch_works_from_an_empty_directory_and_reuses_verified_files(
    tmp_path, monkeypatch, pinned_downloads
):
    files, requests = pinned_downloads
    default_cache = tmp_path / "configured"
    override = tmp_path / "explicit"
    monkeypatch.setenv("FIGGIEBENCH_SHARK_DIR", str(default_cache))
    assert shark_source.source_directory() == default_cache
    assert shark_source.fetch_source(override) == override
    assert {name: (override / name).read_bytes() for name in files} == files
    assert not default_cache.exists()
    assert requests == list(files)
    requests.clear()
    shark_source.fetch_source(override)
    assert requests == []
    (override / "LICENSE").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Source hash differs"):
        shark_source.fetch_source(override)
    assert requests == []


def test_corrupt_download_leaves_no_partial_install(tmp_path, pinned_downloads):
    files, _ = pinned_downloads
    files["figgie/model.py"] = b"unexpected bytes"
    with pytest.raises(ValueError, match="Source hash differs"):
        shark_source.fetch_source(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_switching_source_directory_checks_new_location(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FIGGIEBENCH_SHARK_DIR", raising=False)
    assert shark_source.source_directory() == tmp_path / shark_source.SOURCE_DIR
    monkeypatch.setenv("FIGGIEBENCH_SHARK_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match=r"figgiebench\.shark_source"):
        load_upstream()
