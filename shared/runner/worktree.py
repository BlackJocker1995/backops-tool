"""Shared git worktree management for runners.

The ``backops`` migration entry imports ``instance_worktree`` from here instead
of carrying its own copy of the worktree create/cleanup logic.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from loguru import logger

log = logger.bind(component="Worktree")


def rmdir_if_empty(path: Path) -> None:
    """Remove ``path`` only when empty; swallow not-empty / missing cases."""
    try:
        path.rmdir()
    except OSError:
        pass


@contextmanager
def instance_worktree(
    repo_path: Path,
    target_ref: str,
    *,
    worktree_root: Path | None = None,
    prefix: str = "backops-",
    keep: bool = False,
) -> Iterator[Path]:
    """Create a detached git worktree at ``target_ref`` for one instance.

    The worktree is created under ``worktree_root`` (default: the repo's parent
    dir, so it shares the object-store filesystem), used for the body of the
    ``with`` block, then removed in a ``finally`` — including the parent dir
    when it is left empty.

    Args:
        repo_path: Repository whose object store backs the worktree.
        target_ref: Git ref to detach the worktree at.
        worktree_root: Directory to create the worktree under; defaults to
            ``repo_path``'s parent so worktrees stay co-located with the
            object store (avoids cross-fs checkout penalties).
        prefix: ``tempfile.mkdtemp`` prefix for the worktree directory.
        keep: When ``True``, skip all cleanup (leave the worktree in place for
            debugging). The caller is then responsible for removing it.
    """
    base_dir = (
        Path(worktree_root) if worktree_root is not None else Path(repo_path).parent
    )
    base_dir.mkdir(parents=True, exist_ok=True)
    worktree_path = Path(tempfile.mkdtemp(prefix=prefix, dir=str(base_dir)))
    try:
        subprocess.run(
            [
                "git",
                "-C",
                str(repo_path),
                "worktree",
                "add",
                "--detach",
                str(worktree_path),
                target_ref,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        yield worktree_path
    finally:
        if keep:
            # Leave the worktree in place for debugging; caller cleans up.
            return
        try:
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(repo_path),
                    "worktree",
                    "remove",
                    "-f",
                    str(worktree_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        except Exception as exc:  # pragma: no cover - defensive
            log.debug("git worktree remove failed: {}", exc)
        shutil.rmtree(worktree_path, ignore_errors=True)
        rmdir_if_empty(worktree_path.parent)


__all__ = ["instance_worktree", "rmdir_if_empty"]
