"""Shared helpers for agent-facing file inspection and output budgeting."""

from __future__ import annotations

import os
from pathlib import Path

MAX_LINE_CHARS = 500
#: Default character budget for a single tool response: head and tail are kept,
#: the middle is dropped with a marker.
OUTPUT_CHAR_LIMIT = 8000


def safe_join(root: Path, rel: str) -> Path | None:
    """Resolve *rel* under *root*, or ``None`` if it is absolute or escapes *root*.

    Symlinks are resolved first, so a link pointing outside *root* is rejected.
    """
    if not rel or os.path.isabs(rel):
        return None
    full = (root / rel).resolve()
    try:
        full.relative_to(root.resolve())
    except ValueError:
        return None
    return full


def truncate_line(line: str, limit: int = MAX_LINE_CHARS) -> str:
    """Cut *line* to *limit* characters with a marker naming the dropped count."""
    if len(line) <= limit:
        return line
    return f"{line[:limit]} ... [line truncated: {len(line) - limit} more chars]"


def truncate_output(text: str, limit: int = OUTPUT_CHAR_LIMIT) -> str:
    """Bound *text* to *limit* characters by keeping head and tail."""
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    tail = limit - head
    return (
        text[:head]
        + f"\n... [output truncated, {len(text) - limit} chars dropped] ...\n"
        + (text[-tail:] if tail else "")
    )


def render_line_view(
    content: str,
    start_line: int,
    end_line: int,
    *,
    max_return_lines: int | None = None,
) -> str:
    """Render a stable line-range view used by toolkit inspection tools.

    Lines longer than ``MAX_LINE_CHARS`` are truncated with a marker.
    """

    lines = content.split("\n")
    if not lines:
        return "This file is empty.\n"

    if start_line > end_line:
        return "ERROR: invalid line range"

    line_count = len(lines)
    start_line = max(1, min(start_line, line_count))
    end_line = max(start_line, min(end_line, line_count))

    truncated = False
    if max_return_lines is not None and end_line - start_line + 1 > max_return_lines:
        end_line = start_line + max_return_lines - 1
        truncated = True

    selected_lines = lines[start_line - 1 : end_line]
    ret: list[str] = []
    if truncated and max_return_lines is not None:
        ret.append(
            "INFO: requested range is too large for one response; "
            f"returning the first {max_return_lines} lines only.\n"
        )
    ret.append(f"Here are lines {start_line} through {end_line}.\n")
    ret.extend(truncate_line(line) for line in selected_lines)
    result = "\n".join(ret)
    return result
