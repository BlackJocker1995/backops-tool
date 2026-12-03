"""Deterministic ``git grep`` helpers over working trees.

``grep_tree_lines`` runs fixed-string ``git grep --untracked`` for deterministic
operator failure context. ``grep_worktree`` provides case-insensitive extended
regex search over working-tree contents, including untracked files and local
edits, with optional path/suffix filters and bounded context.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from loguru import logger

from backops.core.agents.tools import MAX_LINE_CHARS, truncate_line

log = logger.bind(component="GitGrep")

GREP_TIMEOUT_S = 10.0
# Matches plus context lines plus separators, one screenful at most.
_MAX_OUTPUT_LINES = 120


def grep_tree_lines(
    project_path: Path,
    pattern: str,
    *,
    exclude_path: str | None = None,
    timeout_s: float = GREP_TIMEOUT_S,
) -> list[str] | None:
    """Raw ``path:line:content`` hits for a fixed-string pattern, or ``None``.

    ``[]`` means the tree was searched and nothing matched (a real absence);
    ``None`` means git was unusable (missing repo, failure, timeout) — a
    declared absence of evidence, never evidence of absence.  ``exclude_path``
    (repository-relative, forward slashes) drops hits from one file, e.g. the
    file under repair whose content the caller already holds.
    """
    try:
        result = subprocess.run(
            [
                "git",
                "grep",
                "--no-color",
                "--full-name",
                "-n",
                "-I",
                "--untracked",
                "-F",
                "-e",
                pattern,
            ],
            cwd=str(project_path),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        log.debug("worktree grep unavailable for {!r}: {}", pattern, exc)
        return None
    if result.returncode == 1:
        return []
    if result.returncode != 0:
        log.debug(
            "worktree grep failed for {!r}: {}",
            pattern,
            result.stderr.strip(),
        )
        return None
    lines = result.stdout.splitlines()
    if exclude_path is None:
        return lines
    skip = exclude_path.replace("\\", "/")
    return [line for line in lines if not line.startswith(f"{skip}:")]


def grep_worktree(
    project_path: Path | None,
    pattern: str,
    *,
    path: str = "",
    suffix: str = "",
    context: int = 0,
    timeout_s: float = GREP_TIMEOUT_S,
) -> str:
    """Agent-facing worktree grep: the full rendered tool response.

    One ``git grep --no-color --full-name -n -I --untracked -i -E`` over the
    working tree of *project_path*: on-disk contents of tracked files
    (uncommitted edits included) plus untracked files, gitignored paths
    excluded.  ``path`` restricts the search to one repository-relative file
    or directory; otherwise ``suffix`` restricts it to paths ending in that
    extension.  ``context`` adds up to 3 surrounding lines per hit.  Output
    is capped at ~120 lines; NO_MATCH when nothing matched; ERROR when the
    pattern is invalid, no worktree is bound, or git itself failed — never a
    fallback to a Python directory walk.
    """
    if project_path is None:
        return "ERROR: no worktree is bound to this session; grep is unavailable."
    if not pattern.strip():
        return "ERROR: pattern must not be empty"
    context = max(0, min(context, 3))
    args = [
        "git",
        "grep",
        "--no-color",
        "--full-name",
        "-n",
        "-I",
        "--untracked",
        "-i",
        "-E",
    ]
    if context:
        args.append(f"-C{context}")
    args += ["-e", pattern, "--"]
    if path.strip():
        args.append(path.strip())
    elif suffix.strip():
        args.append("*" + suffix.strip().lstrip("*"))
    try:
        result = subprocess.run(
            args,
            cwd=str(project_path),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        log.debug("worktree grep unavailable for {!r}: {}", pattern, exc)
        return f"ERROR: worktree grep failed: {exc}"
    if result.returncode == 1:
        return "NO_MATCH: no lines matched the pattern."
    if result.returncode != 0:
        return (
            f"ERROR: git grep failed: {result.stderr.strip()}. The pattern is a "
            "case-insensitive Git extended regex — escape special characters to "
            "search literal text, e.g. helper\\( for helper(, and use [0-9] not \\d."
        )
    lines = result.stdout.splitlines()
    if not lines:
        return "NO_MATCH: no lines matched the pattern."
    body = [truncate_line(line, MAX_LINE_CHARS) for line in lines[:_MAX_OUTPUT_LINES]]
    if len(lines) > _MAX_OUTPUT_LINES:
        body.append(
            "INFO: more matches omitted; narrow the pattern or add a path/suffix filter."
        )
    return "\n".join(body)
