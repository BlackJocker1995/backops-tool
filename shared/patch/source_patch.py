"""Resolve and filter the source patch for a backport target.

Prefers ``git show <commit>`` from the local object store (ground truth),
then strips test files and docs/config artifacts. Shared by the backops
pipeline and the baseline runners so that every runner resolves the same
input from an instance.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from shared.patch.patch_ops import (
    NON_SOURCE_DIR_SEGMENTS,
    NON_SOURCE_EXTENSIONS,
    NON_SOURCE_NAMES,
    is_test_path,
)


# Matches a git diff file header: "diff --git ...", "diff --cc ...", or "diff --combined ...".
_DIFF_HEADER_RE = re.compile(r"^diff --(?:git|cc|combined) ", re.MULTILINE)
_COMBINED_DIFF_RE = re.compile(r"^diff --(?:cc|combined) ", re.MULTILINE)
# Extracts the destination path from a "+++ b/path" line.
_PLUS_B_RE = re.compile(r"^\+\+\+ b/(.+?)\s*$", re.MULTILINE)
# Fallback destination path from "diff --git a/path b/path" or "diff --cc path".
_DIFF_DEST_RE = re.compile(
    r"^diff --(?:git a/.+? b/|cc |combined )([^\r\n]+?)[ \t]*$",
    re.MULTILINE,
)


def _is_under_dir(path: str, segments: frozenset[str]) -> bool:
    """Return True when any element of ``path`` (split on ``/``) is in ``segments``."""
    return any(part in segments for part in path.split("/"))


def is_test_file(path: str, ecosystem: str) -> bool:
    """Return whether *path* is a test file.

    The shared test-directory rule
    (:func:`shared.patch.patch_ops.is_test_path`) always applies: whatever
    the benchmark strips from a predicted patch must also be excluded from
    the extraction input. Ecosystem rules only add basename conventions the
    directory rule cannot see (a ``test_*.py`` at the repository root):

    - ``pypi``  — ``test_*.py`` / ``*_test.py`` / ``conftest.py`` / ``tests.py``
    - ``npm``   — ``*.spec.{js,jsx,ts,tsx}`` / ``*.test.{js,jsx,ts,tsx}``,
      plus ``__tests__`` and ``playground`` directories
    - ``maven`` — no extra rule; ``src/test/``, top-level ``test/`` and
      multi-module layouts are path segments the shared rule already covers
    - other     — the shared directory rule alone (no basename heuristics)
    """
    if is_test_path(path):
        return True
    name = path.rsplit("/", 1)[-1]
    if ecosystem == "pypi":
        return bool(
            re.match(r"(test_[^/]+\.py|[^/]+_test\.py|conftest\.py|tests\.py)$", name)
        )
    if ecosystem == "npm":
        # ``__tests__`` (Jest) and ``playground`` (Vite E2E test fixtures) do
        # not carry ``test``/``tests`` segments, so the shared rule misses them.
        dir_segments = path.split("/")[:-1]
        if "__tests__" in dir_segments or "playground" in dir_segments:
            return True
        return bool(re.match(r".*\.(spec|test)\.(js|jsx|ts|tsx)$", name))
    return False


def is_non_source_file(path: str, ecosystem: str) -> bool:
    """Return whether *path* is a documentation/config artifact.

    Uses a single ecosystem-agnostic blacklist (:data:`NON_SOURCE_EXTENSIONS`
    and :data:`NON_SOURCE_NAMES`): a file is dropped only when it is an
    unambiguous docs/config/metadata artifact — release notes, changelogs,
    READMEs, keystores. Runtime Spring XML is kept: benchmark evaluation
    applies it, and tasks like uaa_795 carry the real fix there.

    Every other file (including a pypi project's ``.js``/``.css`` source, an
    npm package's ``.d.ts`` declarations, etc.) is kept, because real-world
    backports routinely span more than one language and we must never drop
    genuine source. The ``ecosystem`` parameter is accepted for signature
    compatibility with :func:`is_test_file` and :func:`should_drop_file` but
    does not change classification: the docs/config blacklist is universal.
    """
    name = path.rsplit("/", 1)[-1]
    if name in NON_SOURCE_NAMES:
        return True
    if _is_under_dir(path, NON_SOURCE_DIR_SEGMENTS):
        return True
    return any(path.endswith(ext) for ext in NON_SOURCE_EXTENSIONS)


def should_drop_file(path: str, ecosystem: str) -> bool:
    """Return whether a diff block for *path* should be excluded.

    True for test files (per :func:`is_test_file`) and non-source files
    (per :func:`is_non_source_file`). Both categories are irrelevant to the
    semantic backport and would only add noise or fail to apply cleanly.
    """
    return is_test_file(path, ecosystem) or is_non_source_file(path, ecosystem)


def strip_commit_header(show_output: str) -> str:
    """Drop the commit message preamble produced by ``git show <commit>``.

    ``git show`` prints metadata (author/date/message) before the diff. We
    slice from the first ``diff --git`` / ``diff --cc`` / ``diff --combined``
    line; if none is found the input is already a bare diff (or empty) and
    returned unchanged.
    """
    match = _DIFF_HEADER_RE.search(show_output)
    if match is None:
        return show_output
    return show_output[match.start() :]


def filter_excluded_files(diff: str, ecosystem: str) -> str:
    """Remove test-file and non-source-file blocks from a multi-file diff.

    The diff is split on ``diff --git`` / ``diff --cc`` / ``diff --combined``
    boundaries; each block whose destination path should be dropped (per
    :func:`should_drop_file`) is removed. Remaining blocks are reassembled
    verbatim so their context is preserved.
    """
    matches = list(_DIFF_HEADER_RE.finditer(diff))
    if not matches:
        return ""
    out_blocks: list[str] = []
    for idx, match in enumerate(matches):
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(diff)
        full_block = diff[start:end]
        m = _PLUS_B_RE.search(full_block) or _DIFF_DEST_RE.match(full_block)
        if m is None:
            # Cannot determine path — keep it rather than risk dropping source.
            out_blocks.append(full_block)
            continue
        dest_path = m.group(1).strip()
        if not should_drop_file(dest_path, ecosystem):
            out_blocks.append(full_block)
    return "".join(out_blocks)


def _run_git_show(
    project_path: Path,
    source_commit: str,
    *,
    context_lines: int | None,
    extra_args: tuple[str, ...] = (),
) -> str | None:
    """Run ``git show`` for *source_commit*, returning stdout or ``None`` on failure."""
    cmd = ["git", "-C", str(project_path), "show", *extra_args]
    if context_lines is not None:
        cmd.append(f"-U{context_lines}")
    cmd.append(source_commit)
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except (subprocess.TimeoutExpired, OSError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout


def resolve_source_patch(
    source_patch: str,
    project_path: Path | None,
    source_commit: str | None = None,
    ecosystem: str = "",
    *,
    context_lines: int | None = None,
) -> tuple[str, str]:
    """Resolve the source patch, preferring the upstream commit when reachable.

    Tries ``git show <source_commit>`` against *project_path* (a worktree or
    the repo root — both share the object store), strips the commit header
    and test files, and returns the result. When plain ``git show`` returns
    commit metadata with no diff blocks and ``git show --remerge-diff`` is
    also empty (an automatic merge commit with no conflict resolution), it
    resolves against ``--first-parent``; a merge with a combined
    ``diff --cc`` / ``diff --combined`` is returned as-is rather than
    silently replaced by the entire merged branch or stale YAML fallback.
    On any failure (missing commit, git error, empty output) it falls back to
    *source_patch*, filtered the same way.
    Args:
        source_patch: Embedded fallback patch text.
        project_path: Path used for ``git -C``; a worktree shares the main
            repo's object store so the source commit is reachable from it.
        source_commit: Optional upstream commit SHA to resolve from git.
        ecosystem: Ecosystem identifier used to filter excluded/test files.
        context_lines: Optional unified-diff context lines (``-U<n>``) passed
            to ``git show`` when resolving from git. Defaults to git's default.

    Returns:
        A ``(patch, source_label)`` pair where *source_label* is
        ``"commit"`` when reconstructed from the commit, else ``"yaml"``.
    """
    if context_lines is not None and context_lines < 0:
        raise ValueError(f"context_lines must be non-negative, got {context_lines}")
    if source_commit and project_path:
        raw = _run_git_show(
            project_path, source_commit, context_lines=context_lines
        )
        if raw is not None and not _DIFF_HEADER_RE.search(raw) and raw.strip():
            # Plain ``git show`` also prints no diff when a merge conflict was
            # resolved by taking one parent verbatim (--ours/--theirs). Require
            # ``--remerge-diff`` to be empty before treating it as an automatic
            # clean merge.
            remerge = _run_git_show(
                project_path,
                source_commit,
                context_lines=None,
                extra_args=("--remerge-diff", "--format="),
            )
            if remerge is not None and not remerge.strip():
                raw = _run_git_show(
                    project_path,
                    source_commit,
                    context_lines=context_lines,
                    extra_args=("--first-parent",),
                )
        if raw and _DIFF_HEADER_RE.search(raw):
            diff = strip_commit_header(raw)
            filtered = filter_excluded_files(diff, ecosystem)
            if _COMBINED_DIFF_RE.search(diff) or filtered.strip():
                return filtered, "commit"
    filtered_fallback = filter_excluded_files(source_patch, ecosystem)
    if filtered_fallback.strip():
        return filtered_fallback, "yaml"
    return source_patch, "yaml"


__all__ = [
    "filter_excluded_files",
    "is_non_source_file",
    "is_test_file",
    "resolve_source_patch",
    "should_drop_file",
    "strip_commit_header",
]
