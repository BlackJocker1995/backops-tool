"""Bounded replace/delete span helpers.

This module resolves exact or semantic text spans inside bounded regions.
File mutation stays in ``Executor`` so replace/delete share the same
text-apply and syntax-preservation path.
"""

from __future__ import annotations

import re
from collections import Counter

from loguru import logger

from backops.core.execution.match_normalization import (
    line_end,
    line_start,
    mask_comments,
    next_line_start,
)
from backops.core.languages import profile_for_path
from backops.core.logging import REASON_WIDTH, trunc

log_executor = logger.bind(component="Executor.trace")


def _semantic_lines_with_offsets(
    text: str,
    *,
    style: str,
    base_offset: int = 0,
) -> list[tuple[str, int, int]]:
    """Return non-comment semantic lines with absolute offsets.

    Comments are masked over the whole text, so a line inside a multi-line
    comment counts as comment and ``//`` inside a string is kept.
    """
    semantic: list[tuple[str, int, int]] = []
    offset = base_offset
    masked = mask_comments(text, style=style)
    for masked_line in masked.splitlines(keepends=True):
        start = offset
        offset += len(masked_line)
        normalized = masked_line.strip()
        if normalized:
            semantic.append((normalized, start, offset))
    return semantic


def _collapse_for_match(text: str) -> str:
    """Collapse whitespace and normalize quote style for fuzzy matching.

    Normalizes both ``'..'`` and ``".."`` to ``".."`` and removes spaces
    around punctuation so that formatting differences don't prevent a match.
    """
    collapsed = re.sub(r"\s+", " ", text).strip()
    # Normalize single-quoted strings to double-quoted
    collapsed = re.sub(r"'([^']*)'", r'"\1"', collapsed)
    # Remove spaces around punctuation characters commonly affected by
    # line-wrapping reformatting: ( ) [ ] { } : , .
    collapsed = re.sub(r"\s*([()\[\]{}:,])\s*", r"\1", collapsed)
    return collapsed


def _match_semantic_line_block(
    file_content: str,
    *,
    region_start: int,
    region_end: int,
    old_code: str,
    file_path: str,
    allow_collapsed: bool = True,
) -> tuple[int, int] | None:
    """Match a semantic line block while ignoring standalone comments.

    Tries exact line-by-line matching first.  When that fails (e.g. the
    same logical code is wrapped across a different number of lines),
    falls back to whitespace-collapsed substring matching unless
    ``allow_collapsed`` is off.
    """

    style = _comment_style(file_path)
    pattern_lines = [
        normalized
        for normalized, _, _ in _semantic_lines_with_offsets(
            old_code,
            style=style,
        )
    ]
    if not pattern_lines:
        return None

    region_lines = _semantic_lines_with_offsets(
        file_content[region_start:region_end],
        style=style,
        base_offset=region_start,
    )
    if len(region_lines) < len(pattern_lines):
        # Line count mismatch — try whitespace-collapsed fallback before
        # giving up, because the same code may span a different number of
        # lines in the target file.
        return (
            _match_collapsed_substring(
                file_content,
                region_start=region_start,
                region_end=region_end,
                old_code=old_code,
                style=style,
            )
            if allow_collapsed
            else None
        )

    matches: list[tuple[int, int]] = []
    window_size = len(pattern_lines)
    for index in range(len(region_lines) - window_size + 1):
        window = region_lines[index : index + window_size]
        if [normalized for normalized, _, _ in window] != pattern_lines:
            continue
        matches.append((window[0][1], window[-1][2]))

    if len(matches) == 1:
        return matches[0]

    # Exact line-by-line failed (ambiguous or no hit) — try collapsed fallback.
    if not allow_collapsed:
        return None
    return _match_collapsed_substring(
        file_content,
        region_start=region_start,
        region_end=region_end,
        old_code=old_code,
        style=style,
    )


def _match_collapsed_substring(
    file_content: str,
    *,
    region_start: int,
    region_end: int,
    old_code: str,
    style: str,
) -> tuple[int, int] | None:
    """Whitespace-collapsed substring match inside the bounded region.

    Collapses all runs of whitespace (including newlines) in both the
    pattern and the region, then looks for a unique substring occurrence.
    Returns the *byte* span in the original ``file_content`` on success.

    Because the collapsed normalization (whitespace, quotes, punctuation)
    makes precise byte-offset reverse-mapping unreliable, a successful
    match simply returns the whole bounded region span.  This is correct
    because the region is bounded by pre/post context that surround the
    exact code to be deleted or replaced.
    """
    region_text = file_content[region_start:region_end]

    # Strip comments from both sides before collapsing, so comment-only
    # differences don't pollute the match.
    def _strip(text: str) -> str:
        masked = mask_comments(text, style=style)
        return "\n".join(line.strip() for line in masked.splitlines())

    pattern_collapsed = _collapse_for_match(_strip(old_code))
    region_collapsed = _collapse_for_match(_strip(region_text))
    if not pattern_collapsed or not region_collapsed:
        return None

    count = region_collapsed.count(pattern_collapsed)
    if count != 1:
        return None

    # Content confirmed — return the whole bounded region.
    return (region_start, region_end)


def _comment_style(file_path: str) -> str:
    profile = profile_for_path(file_path)
    return profile.comment_style if profile is not None else "c_style"


def _comment_only_lines(text: str, style: str) -> list[str]:
    """Stripped text of every line of *text* that holds only comment."""
    masked = mask_comments(text, style=style)
    return [
        raw.strip()
        for raw, kept in zip(text.splitlines(), masked.splitlines())
        if raw.strip() and not kept.strip()
    ]


def _expand_span_over_comments(
    content: str,
    start: int,
    end: int,
    *,
    region_start: int,
    region_end: int,
    old_code: str,
    file_path: str,
) -> tuple[int, int]:
    """Absorb adjacent standalone comment lines that ``old_code`` itself contains.

    The semantic matcher ignores standalone comments, so a comment at the edge
    of old_code would otherwise stay behind; a target-only comment is kept.
    Blank lines stop the expansion.  ``start``/``end`` must be line boundaries.
    """
    style = _comment_style(file_path)
    wanted = Counter(_comment_only_lines(old_code, style))
    wanted.subtract(_comment_only_lines(content[start:end], style))
    masked = mask_comments(content[region_start:region_end], style=style)

    def take(line_start: int, line_end: int) -> bool:
        key = content[line_start:line_end].strip()
        is_comment = (
            key
            and not masked[line_start - region_start : line_end - region_start].strip()
        )
        if not is_comment or wanted[key] <= 0:
            return False
        wanted[key] -= 1
        return True

    while start > region_start:
        prev_newline = content.rfind("\n", region_start, start - 1)
        line_start = region_start if prev_newline == -1 else prev_newline + 1
        if not take(line_start, start - 1):
            break
        start = line_start
    while end < region_end:
        line_end = content.find("\n", end)
        if line_end == -1 or line_end >= region_end:
            break
        if not take(end, line_end):
            break
        end = line_end + 1
    return start, end


def _normalize_delete_span(content: str, start: int, end: int) -> tuple[int, int]:
    span_start = line_start(content, start)
    span_end = line_end(content, end)
    after_line_end = next_line_start(content, end)
    leading = content[span_start:start]
    trailing = content[end:span_end]
    if not leading.strip() and not trailing.strip():
        return span_start, after_line_end
    return start, end


def _trace_mismatch(old_code: str, region_text: str, label: str) -> None:
    """Log a compact mismatch reason at TRACE level."""
    old_lines = old_code.splitlines()
    region_lines = region_text.splitlines()
    for i in range(min(len(old_lines), len(region_lines))):
        if old_lines[i].rstrip() != region_lines[i].rstrip():
            log_executor.trace(
                "{} first diff at line {}: region='{}' | old_code='{}'",
                label,
                i + 1,
                trunc(region_lines[i].rstrip(), REASON_WIDTH),
                trunc(old_lines[i].rstrip(), REASON_WIDTH),
            )
            return
    log_executor.trace(
        "{} content matches but line count differs: region={} old_code={}",
        label,
        len(region_lines),
        len(old_lines),
    )


def resolve_exact_bounded_delete_span(
    file_content: str,
    *,
    region_start: int,
    region_end: int,
    old_code: str,
    file_path: str,
    allow_collapsed: bool = True,
) -> tuple[int, int] | None:
    """Resolve a unique exact delete span inside a bounded region.

    Args:
        file_content: Full target file text.
        region_start: Inclusive bounded-region start offset.
        region_end: Exclusive bounded-region end offset.
        old_code: Exact text that must be deleted.
        file_path: Language profile lookup for comment masking.
        allow_collapsed: Accept a whitespace-collapsed match of the whole region.

    Returns:
        Normalized delete span when exactly one exact match exists in the
        bounded region; otherwise None.
    """

    if region_start < 0 or region_end < region_start:
        return None

    bounded_text = file_content[region_start:region_end]
    if not bounded_text or not old_code:
        return None

    semantic_match = _match_semantic_line_block(
        file_content,
        region_start=region_start,
        region_end=region_end,
        old_code=old_code,
        file_path=file_path,
        allow_collapsed=allow_collapsed,
    )
    if semantic_match is not None:
        start, end = _expand_span_over_comments(
            file_content,
            semantic_match[0],
            semantic_match[1],
            region_start=region_start,
            region_end=region_end,
            old_code=old_code,
            file_path=file_path,
        )
        return _normalize_delete_span(file_content, start, end)

    matches = list(re.finditer(re.escape(old_code), bounded_text))
    if len(matches) != 1:
        _trace_mismatch(old_code, bounded_text, "delete-span")
        return None

    match = matches[0]
    start = region_start + match.start()
    end = region_start + match.end()
    return _normalize_delete_span(file_content, start, end)


def resolve_exact_bounded_replace_span(
    file_content: str,
    *,
    region_start: int,
    region_end: int,
    old_code: str,
    file_path: str,
    allow_collapsed: bool = True,
) -> tuple[int, int] | None:
    """Resolve a unique replace span inside a bounded region.

    Uses exact text matching only.  Returns the byte span of
    ``old_code`` within the bounded region, or ``None`` when the
    match is ambiguous or missing.
    """

    if region_start < 0 or region_end < region_start:
        return None

    bounded_text = file_content[region_start:region_end]
    if not bounded_text or not old_code:
        return None

    exact = old_code.strip()
    if not exact:
        return None

    semantic_match = _match_semantic_line_block(
        file_content,
        region_start=region_start,
        region_end=region_end,
        old_code=old_code,
        file_path=file_path,
        allow_collapsed=allow_collapsed,
    )
    if semantic_match is not None:
        return semantic_match

    matches = list(re.finditer(re.escape(exact), bounded_text))
    if len(matches) == 1:
        return region_start + matches[0].start(), region_start + matches[0].end()

    _trace_mismatch(exact, bounded_text, "replace-span")
    return None
