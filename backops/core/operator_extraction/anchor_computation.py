"""Extraction-time line-range anchor computation for semantic operators.

The anchor's source-region line numbers are derived from the hunk structure
(``@@`` header line numbers plus ``" "``/``"-"`` line advance), never from text
matching, so a context-growth seam cannot invalidate them.
"""

from __future__ import annotations

from loguru import logger

from backops.core.operator_extraction.diff_parser import is_change_or_blank_pm
from backops.core.execution.match_normalization import line_byte_span, line_offsets
from backops.core.execution.tree_sitter_scope import _load_parser
from backops.core.models import OperatorAnchor

log = logger.bind(component="OperatorExtraction.Anchor")


def _region_bounds(old_start: int, segment_lines: list[str]) -> tuple[int, int] | None:
    """Pre-image line range (1-based, inclusive) of a segment's changed region.

    ``old_start`` is the segment's ``DiffHunk.old_start``. The region runs
    from the first to the last ``+``/``-`` line (a blank one counts) and
    covers every pre-image line inside it: ``-`` lines and the context
    lines between changes. For a pure insert the range is the empty
    position between the last pre-side context line and the first post-side
    context line (start == end). ``None`` for a segment without a change.
    """
    change_positions = [
        i for i, line in enumerate(segment_lines) if is_change_or_blank_pm(line)
    ]
    if not change_positions:
        return None
    lo, hi = change_positions[0], change_positions[-1]

    def old_index(position: int) -> int:
        """0-based pre-image line of the segment line at *position*."""
        return sum(1 for line in segment_lines[:position] if line[0] in {" ", "-"})

    old_lines = [i for i in range(lo, hi + 1) if segment_lines[i][0] in {" ", "-"}]
    if not old_lines:
        return old_start + old_index(lo), old_start + old_index(lo)
    return old_start + old_index(old_lines[0]), old_start + old_index(old_lines[-1])


def compute_segment_anchor(
    file_path: str,
    preimage: str | None,
    old_start: int,
    segment_lines: list[str],
) -> OperatorAnchor | None:
    """Line-range anchor for one segment; ``None`` when no parser or unreadable."""
    if preimage is None or not preimage.strip():
        return None
    if _load_parser(file_path) is None:
        return None

    bounds = _region_bounds(old_start, segment_lines)
    if bounds is None:
        return None
    first_line, last_line = bounds

    offsets = line_offsets(preimage)
    span = line_byte_span(preimage, offsets, first_line, max(last_line, first_line))
    if span is None:
        return None

    anchor = OperatorAnchor(
        old_line_start=first_line,
        old_line_end=max(last_line, first_line),
    )
    log.trace(
        "segment anchor file={} lines={}-{}",
        file_path,
        anchor.old_line_start,
        anchor.old_line_end,
    )
    return anchor


def combine_anchors(
    a: OperatorAnchor,
    b: OperatorAnchor,
) -> OperatorAnchor:
    """Anchor for two welded segments: union line range."""
    return OperatorAnchor(
        old_line_start=min(a.old_line_start, b.old_line_start),
        old_line_end=max(a.old_line_end, b.old_line_end),
    )
