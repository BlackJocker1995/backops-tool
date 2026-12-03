"""Shared helpers for structured, consistent logging across the pipeline.

Log snippets (context, code, LLM responses) must be bounded so a single log
line doesn't swallow the terminal.  The width constants below keep the same
conceptual field (e.g. ``pre_context``) truncated identically everywhere.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Truncation widths
# ---------------------------------------------------------------------------

#: ``stable_id`` / ``operator_id`` UUID prefix — not a text snippet, but
#: used often enough to deserve a named constant.
ID_PREFIX = 8

#: Short snippets — ``pre_context`` / ``post_context`` / short queries.
CONTEXT_WIDTH = 80

#: Failure-reason detail strings, diagnostic one-liners.
REASON_WIDTH = 120

#: Code snippets — ``old_code``, ``resolution_pre/post``, context excerpts.
SNIPPET_WIDTH = 200

#: Raw LLM responses and agent summaries.
RESPONSE_WIDTH = 500


def trunc(text: str, width: int = CONTEXT_WIDTH) -> str:
    """Truncate *text* to *width* characters, appending ``…`` if cut.

    ``None`` or empty input returns an empty string (so callers can pass
    optional values without guarding).
    """

    if not text:
        return ""
    if len(text) <= width:
        return text
    return text[:width] + "…"


def flat(text: str, width: int = CONTEXT_WIDTH) -> str:
    """Collapse *text* to a single line for ``key=value`` log fields.

    Runs of whitespace (newlines and tabs included) become single spaces,
    leading/trailing whitespace is stripped, and the result is truncated to
    *width* with a trailing ``…``.  ``None``/empty → ``""``.

    Unlike :func:`trunc`, the output is guaranteed to contain no newline, so
    it never breaks a single-line, columnar log record.  Prefer it over
    :func:`trunc` for any value rendered in a ``key=value`` field whose
    source may be multi-line code or a context.
    """

    if not text:
        return ""
    collapsed = " ".join(text.split())
    if len(collapsed) <= width:
        return collapsed
    return collapsed[:width] + "…"


def op_id(operator: object) -> str:
    """Short ``stable_id`` prefix for an operator, for logs and prompts."""

    return str(getattr(operator, "stable_id", ""))[:ID_PREFIX]


__all__ = [
    "CONTEXT_WIDTH",
    "ID_PREFIX",
    "REASON_WIDTH",
    "RESPONSE_WIDTH",
    "SNIPPET_WIDTH",
    "flat",
    "op_id",
    "trunc",
]
