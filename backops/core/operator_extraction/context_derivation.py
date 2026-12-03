"""Context derivation — extract pre/post context from hunk context lines.

No source-file reading.  Context lines are the raw ``" "``-prefixed lines
bracketing the change in the diff, exactly what git emits.
"""

from __future__ import annotations

from backops.core.operator_extraction.diff_parser import (
    DiffHunk,
    is_change_or_blank_pm,
)


def hunk_context_around_change(
    hunk_lines: list[str],
) -> tuple[list[str], list[str]]:
    """Split hunk context into before-change and after-change.

    Returns ``(pre_context, post_context)`` from ``" "``-prefixed context
    lines. A blank ``+``/``-`` line is a change, so a blank context line
    next to the change stays part of the context it sits in.
    """
    change_positions = [
        i for i, ln in enumerate(hunk_lines) if is_change_or_blank_pm(ln)
    ]
    if not change_positions:
        return [], []
    first_change, last_change = change_positions[0], change_positions[-1]
    pre = [ln[1:] for ln in hunk_lines[:first_change] if ln.startswith(" ")]
    post = [ln[1:] for ln in hunk_lines[last_change + 1 :] if ln.startswith(" ")]
    return pre, post


def derive_context_from_diff(
    hunk: DiffHunk,
) -> tuple[str, str]:
    """Derive pre/post context directly from hunk context lines."""
    pre_context, post_context = hunk_context_around_change(hunk.lines)
    return "\n".join(pre_context), "\n".join(post_context)


__all__ = [
    "derive_context_from_diff",
    "hunk_context_around_change",
]
