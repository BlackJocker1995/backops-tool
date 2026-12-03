"""Git blob reader tests: single reads, per-ref caching, batch reads."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from backops.core.git_blobs import RefBlobCache, read_blob, read_blobs_at_ref


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    )


@pytest.fixture()
def repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    (repo / "app").mkdir()
    (repo / "app" / "views.py").write_text("a = 1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    base = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return repo, base


def test_read_blob_returns_content_and_none_for_absent_or_unresolvable(
    repo: tuple[Path, str],
) -> None:
    repo_path, base = repo
    assert read_blob(repo_path, base, "app/views.py") == "a = 1\n"
    assert read_blob(repo_path, base, "app/absent.py") is None
    assert read_blob(repo_path, "not-a-commit", "app/views.py") is None


def test_ref_blob_cache_reads_each_path_once(
    repo: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_path, base = repo
    calls: list[str] = []

    def fake_read(project_path: Path, ref: str, path: str) -> str | None:
        calls.append(path)
        return None if path == "gone.py" else f"content:{path}"

    monkeypatch.setattr("backops.core.git_blobs.read_blob", fake_read)
    cache = RefBlobCache(repo_path, base)
    assert cache.read("a.py") == "content:a.py"
    assert cache.read("a.py") == "content:a.py"  # second read comes from the cache
    assert cache.read("gone.py") is None
    assert cache.read("gone.py") is None  # a None result is cached the same way
    assert cache.read("b.py") == "content:b.py"
    assert calls == ["a.py", "gone.py", "b.py"]


def test_ref_blob_cache_reads_at_frozen_ref_not_worktree(
    repo: tuple[Path, str],
) -> None:
    repo_path, base = repo
    (repo_path / "app" / "views.py").write_text("a = 2\n", encoding="utf-8")
    cache = RefBlobCache(repo_path, base)
    assert cache.read("app/views.py") == "a = 1\n"


def test_read_blobs_at_ref_skips_missing_paths_and_trees(
    repo: tuple[Path, str],
) -> None:
    repo_path, base = repo
    blobs = read_blobs_at_ref(repo_path, base, ["app", "app/views.py", "absent.py"])
    assert blobs == {"app/views.py": "a = 1\n"}
