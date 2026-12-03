"""Isolated 3-ref Git workspace builder shared across runners and adapters."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from pathlib import Path

from shared.runner.task_artifacts import task_dir

_PACK_CACHE_DIRNAME = "isolated-git-packs"


def git_clean_env() -> dict[str, str]:
    """Return an isolated environment for deterministic Git plumbing calls."""
    env = {
        key: value for key, value in os.environ.items() if not key.startswith("GIT_")
    }
    env.update(
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL="/dev/null",
        GIT_CONFIG_COUNT="1",
        GIT_CONFIG_KEY_0="gc.auto",
        GIT_CONFIG_VALUE_0="0",
        GIT_AUTHOR_NAME="backops",
        GIT_AUTHOR_EMAIL="backops@local",
        GIT_COMMITTER_NAME="backops",
        GIT_COMMITTER_EMAIL="backops@local",
    )
    return env


def run_git(
    repo: Path,
    *args: str,
    env: dict[str, str] | None = None,
    check: bool = True,
    input: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run ``git -C <repo> ...`` with isolated config and 300s timeout."""
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        env=git_clean_env() if env is None else env,
        check=check,
        input=input,
        capture_output=True,
        text=True,
        timeout=300,
    )


def resolve_object_stores(repo: Path) -> list[Path]:
    """Return the repo object directory and any configured alternates."""
    raw = run_git(repo, "rev-parse", "--git-path", "objects").stdout.strip()
    raw_path = Path(raw)
    objects_dir = raw_path if raw_path.is_absolute() else (repo / raw_path)
    objects_dir = objects_dir.resolve()
    stores = [objects_dir]
    alternates_file = objects_dir / "info" / "alternates"
    if alternates_file.is_file():
        for line in alternates_file.read_text(encoding="utf-8").splitlines():
            entry = line.strip()
            if not entry or entry.startswith("#"):
                continue
            alt_path = Path(entry)
            stores.append(
                alt_path.resolve()
                if alt_path.is_absolute()
                else (objects_dir / alt_path).resolve()
            )
    return stores


def resolve_source_trees(repo: Path, source_commit: str) -> tuple[str, str]:
    """Return ``(source_old_tree, source_new_tree)`` for an upstream commit."""
    source_new_tree = run_git(
        repo, "rev-parse", "--verify", f"{source_commit}^{{tree}}"
    ).stdout.strip()
    parent = run_git(
        repo,
        "rev-parse",
        "--verify",
        f"{source_commit}^1^{{tree}}",
        check=False,
    )
    if parent.returncode == 0:
        source_old_tree = parent.stdout.strip()
    else:
        source_old_tree = run_git(
            repo, "hash-object", "-t", "tree", "/dev/null"
        ).stdout.strip()
    return source_old_tree, source_new_tree


def _pack_cache_dir(trees: list[str]) -> Path | None:
    """Task-local directory holding the pack of exactly these trees.

    Every isolated workspace of one task (each FileAdapter invocation of one
    instance) names the same trees, so the pack is written once and
    hard-linked afterwards. Outside a task there is nothing to share with.
    """
    root = task_dir()
    if root is None:
        return None
    digest = hashlib.sha256("\n".join(trees).encode()).hexdigest()
    return root / _PACK_CACHE_DIRNAME / digest


def _pack_reachable_trees(
    work: Path, trees: list[str], object_stores: list[Path], output: Path
) -> None:
    """Write one pack of every object reachable from *trees* to ``<output>-*``.

    The objects are read through a temporary alternates file that is removed
    afterwards, whatever happens.
    """
    alternates_file = work / ".git" / "objects" / "info" / "alternates"
    alternates_file.parent.mkdir(parents=True, exist_ok=True)
    alternates_file.write_text(
        "\n".join(str(store) for store in object_stores) + "\n",
        encoding="utf-8",
    )
    try:
        run_git(
            work,
            "-c",
            "pack.threads=2",
            "pack-objects",
            "--revs",
            "--delta-base-offset",
            "--non-empty",
            "-q",
            str(output),
            input="\n".join(trees) + "\n",
        )
    finally:
        alternates_file.unlink(missing_ok=True)


def _link_pack_files(source: Path, pack_dir: Path) -> None:
    """Hard-link the pack files of *source* into *pack_dir*.

    Pack files are never modified in place, so links share them safely; a
    different filesystem copies instead.
    """
    for path in sorted(source.iterdir()):
        target = pack_dir / path.name
        try:
            os.link(path, target)
        except FileExistsError:
            continue
        except OSError:
            shutil.copyfile(path, target)


def _pack_trees_into(work: Path, trees: list[str], object_stores: list[Path]) -> None:
    """Give ``work/.git`` a self-contained pack of the objects of *trees*."""
    pack_dir = work / ".git" / "objects" / "pack"
    cache = _pack_cache_dir(trees)
    if cache is None:
        _pack_reachable_trees(work, trees, object_stores, pack_dir / "pack")
        return
    if not cache.is_dir():
        # The pack is assembled beside the cache entry and renamed into place,
        # so a task killed mid-pack never leaves a partial entry behind.
        staging = cache.with_name(f"{cache.name}.{os.getpid()}.in-progress")
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)
        try:
            _pack_reachable_trees(work, trees, object_stores, staging / "pack")
            try:
                os.rename(staging, cache)
            except OSError:
                # Another workspace of the task finished the same entry first.
                shutil.rmtree(staging, ignore_errors=True)
                if not cache.is_dir():
                    raise
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
    _link_pack_files(cache, pack_dir)


def init_isolated_git_workspace(
    repo: Path,
    work: Path,
    target_commit: str,
    *,
    source_commit: str | None = None,
    source_commit_message: str = "",
) -> tuple[str, ...]:
    """Populate ``work/.git`` with only ``target-now``, ``source-old``, and ``source-new``.

    Does not modify working-tree files in ``work``; updates ``HEAD`` and index
    to ``target-now`` so existing working-tree edits remain intact. Returns the
    created ref names.
    """
    target_tree = run_git(
        repo, "rev-parse", "--verify", f"{target_commit}^{{tree}}"
    ).stdout.strip()
    source_trees = resolve_source_trees(repo, source_commit) if source_commit else None
    object_stores = resolve_object_stores(repo)

    run_git(work, "init", "-q")
    # One pack of the objects reachable from the isolated refs; the object
    # stores are not consulted again afterwards.
    _pack_trees_into(work, [target_tree, *(source_trees or ())], object_stores)

    target_sha = run_git(
        work, "commit-tree", target_tree, "-m", "target-now"
    ).stdout.strip()
    run_git(work, "update-ref", "refs/heads/target-now", target_sha)
    run_git(work, "symbolic-ref", "HEAD", "refs/heads/target-now")
    refs: list[str] = ["target-now"]

    if source_trees is not None:
        source_old_tree, source_new_tree = source_trees
        source_old_sha = run_git(
            work, "commit-tree", source_old_tree, "-m", "source-old"
        ).stdout.strip()
        source_new_sha = run_git(
            work,
            "commit-tree",
            source_new_tree,
            "-p",
            source_old_sha,
            "-m",
            source_commit_message or "source-new",
        ).stdout.strip()
        run_git(work, "update-ref", "refs/heads/source-old", source_old_sha)
        run_git(work, "update-ref", "refs/heads/source-new", source_new_sha)
        refs.extend(["source-old", "source-new"])

    run_git(work, "read-tree", "HEAD")
    run_git(work, "update-index", "--refresh", "-q", check=False)
    return tuple(refs)


__all__ = [
    "git_clean_env",
    "init_isolated_git_workspace",
    "resolve_object_stores",
    "resolve_source_trees",
    "run_git",
]
