"""Unified-diff parsing and segment classification.

Pure diff-line -> hunk -> segment logic with no dependency on
SemanticOperator or operator extraction orchestration.  Segment context growth
(``split_hunk_segments``) optionally takes the pre-image source file to seek
a uniquely-identifying context, comparing lines without their surrounding
whitespace; the diff itself is still the only required input.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from shared.patch.diff_hunks import scan_hunks


# Context lines per side when no pre-image source is available.
_FIXED_CONTEXT_CAP = 3
_COMBINED_DIFF_RE = re.compile(r"^diff --(?:cc|combined) ", re.M)


@dataclass
class DiffHunk:
    """A single hunk extracted from a unified diff."""

    file_path: str
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    lines: list[str] = field(default_factory=list)
    file_deleted: bool = False
    file_created: bool = False
    # Pre-image path from the ``---`` header; differs from ``file_path`` only
    # on a rename.  Empty means "same as file_path" — read the pre-image path
    # as ``old_file_path or file_path``.
    old_file_path: str = ""

    @property
    def is_whole_file_delete(self) -> bool:
        """True for a ``git rm`` hunk (``+++ /dev/null``, ``@@ -1,N +0,0 @@``).

        Emptying a file emits the same geometry but keeps ``+++ b/<path>``,
        so the header flag is what separates the two.
        """
        return (
            self.file_deleted
            and self.old_start == 1
            and self.new_start == 0
            and self.new_count == 0
        )

    @property
    def is_whole_file_create(self) -> bool:
        """True for a new-file hunk (``--- /dev/null``, ``@@ -0,0 +1,N @@``).

        Appending to an existing empty file has the same geometry but no
        ``--- /dev/null`` header.
        """
        return (
            self.file_created
            and self.old_start == 0
            and self.old_count == 0
            and self.new_start == 1
        )


def parse_hunks(diff: str, log=None) -> list[DiffHunk]:
    """Split a unified diff into per-file DiffHunk objects."""
    if _COMBINED_DIFF_RE.search(diff):
        raise PatchStructureError(
            "source patch is the combined diff of a merge commit (diff --cc / diff --combined), "
            "which has no single-parent unified pre-image for operator extraction"
        )
    hunks = [
        DiffHunk(
            file_path=h.old_path if h.new_path == "/dev/null" else h.new_path,
            old_start=h.old_start,
            old_count=h.old_count,
            new_start=h.new_start,
            new_count=h.new_count,
            lines=h.lines,
            file_deleted=h.new_path == "/dev/null",
            file_created=h.old_path == "/dev/null",
            old_file_path="" if h.old_path == "/dev/null" else h.old_path,
        )
        for h in scan_hunks(diff)
    ]
    if not hunks and log:
        log.debug("parse_hunks: no hunks found in diff")
    return hunks


def segment_lines(lines: list[str]) -> tuple[list[str], list[str]]:
    """Old and new lines of a segment's changed region, blank lines kept.

    The region runs from the first to the last ``+``/``-`` line (a blank
    one counts). Inside it a context line belongs to both sides, a ``-``
    line to the old text and a ``+`` line to the new text; trailing
    whitespace is stripped per line. Lines outside the region are context.
    """
    change_positions = [
        i for i, line in enumerate(lines) if is_change_or_blank_pm(line)
    ]
    if not change_positions:
        return [], []
    lo, hi = change_positions[0], change_positions[-1] + 1
    old_lines = [line[1:].rstrip() for line in lines[lo:hi] if line[0] in {" ", "-"}]
    new_lines = [line[1:].rstrip() for line in lines[lo:hi] if line[0] in {" ", "+"}]
    return old_lines, new_lines


def segment_text(lines: list[str]) -> tuple[str, str]:
    """:func:`segment_lines` joined into two texts; a single blank line is ``""``."""
    old_lines, new_lines = segment_lines(lines)
    return "\n".join(old_lines), "\n".join(new_lines)


def is_semantic_change_line(line: str) -> bool:
    """Return True for +/- lines that carry non-blank code text."""
    return bool(line) and line[0] in {"+", "-"} and bool(line[1:].strip())


def is_change_or_blank_pm(line: str) -> bool:
    """Return True for any +/- line (semantic or blank)."""
    return bool(line) and line[0] in {"+", "-"}


def infer_semantic_op_type(
    hunk: DiffHunk,
) -> Literal["replace", "insert", "delete"] | None:
    """Op type of a segment from its old and new lines; ``None`` when they
    are equal (nothing changes) or both empty.

    Lines on both sides is a replace — blank lines included, so a deletion
    that leaves a blank line behind is one — lines on the old side only a
    delete, on the new side only an insert.
    """
    old_lines, new_lines = segment_lines(hunk.lines)
    if not old_lines and not new_lines:
        return None
    if old_lines == new_lines:
        return None
    if old_lines and new_lines:
        return "replace"
    return "delete" if old_lines else "insert"


def _grow_pre(lines: list[str], pre_start: int) -> tuple[int, bool]:
    """Absorb one more context line on the pre side.

    Returns ``(new_pre_start, grew)``; ``grew=False`` means the start of
    ``lines`` or another edit's +/- line blocks further growth.
    """
    candidate = pre_start - 1
    if candidate < 0 or is_change_or_blank_pm(lines[candidate]):
        return pre_start, False
    return candidate, True


def _grow_post(lines: list[str], post_end: int) -> tuple[int, bool]:
    """Absorb one more context line on the post side. See ``_grow_pre``."""
    if post_end >= len(lines) or is_change_or_blank_pm(lines[post_end]):
        return post_end, False
    return post_end + 1, True


def _context_run(lines: list[str], start: int, end: int) -> list[str]:
    return [ln[1:] for ln in lines[start:end] if ln.startswith(" ")]


def _index_source_lines(source_lines: list[str]) -> dict[str, list[int]]:
    """Map each distinct source line, without its surrounding whitespace, to
    the sorted positions where it occurs.

    Source lines that differ only in indentation share one key, so indentation
    alone never makes a context line unique.  Built once per
    ``split_hunk_segments`` call so each growth step tests uniqueness without
    rescanning the whole file.
    """
    index: dict[str, list[int]] = {}
    for i, ln in enumerate(source_lines):
        index.setdefault(ln.strip(), []).append(i)
    return index


def _find_line_run_positions(
    source_lines: list[str], index: dict[str, list[int]], run: list[str]
) -> list[int]:
    """Return every 0-based start index where ``run`` occurs contiguously.

    A line of ``run`` and a source line are equal when they are equal without
    their surrounding whitespace.
    """
    n = len(run)
    if n == 0:
        return []
    candidates = index.get(run[0].strip(), [])
    if n == 1:
        return candidates
    return [
        i
        for i in candidates
        if i + n <= len(source_lines)
        and all(source_lines[i + k].strip() == run[k].strip() for k in range(1, n))
    ]


def _context_pair_unique(
    pre_run: list[str],
    post_run: list[str],
    source_lines: list[str],
    index: dict[str, list[int]],
) -> bool:
    """True when neither side of the (pre, post) context pair occurs more
    than once in the source, indentation ignored.

    A side with no context lines is trivially non-ambiguous.
    """
    pre_ok = (
        not pre_run or len(_find_line_run_positions(source_lines, index, pre_run)) == 1
    )
    post_ok = (
        not post_run
        or len(_find_line_run_positions(source_lines, index, post_run)) == 1
    )
    return pre_ok and post_ok


def _grow_segment_context_by_cap(
    lines: list[str], gs: int, ge: int, cap: int
) -> tuple[int, int]:
    """Grow each side up to ``cap`` context lines or a boundary."""
    pre_start = gs
    for j in range(gs - 1, max(gs - cap - 1, -1), -1):
        if is_change_or_blank_pm(lines[j]):
            break
        pre_start = j

    post_end = ge
    while post_end < len(lines) and post_end - ge < cap:
        if is_change_or_blank_pm(lines[post_end]):
            break
        post_end += 1

    return pre_start, post_end


def _grow_segment_context(
    lines: list[str],
    gs: int,
    ge: int,
    source_lines: list[str] | None,
    source_index: dict[str, list[int]] | None,
) -> tuple[int, int]:
    """Grow pre/post context around the change group ``lines[gs:ge]``.

    With the pre-image source: both sides start at one context line and grow
    by strict alternation (pre first) until the (pre, post) pair is unique in
    the source, indentation ignored.  A side stops at a neighbouring edit or
    the hunk edge while the other keeps growing; if neither can grow the
    max-expanded context is accepted and disambiguation is left to the
    executor.

    Without the source (unreadable or no reader), each side takes a fixed
    ``_FIXED_CONTEXT_CAP`` lines.
    """
    if source_lines is None or source_index is None:
        return _grow_segment_context_by_cap(lines, gs, ge, cap=_FIXED_CONTEXT_CAP)

    pre_start, pre_can_grow = _grow_pre(lines, gs)
    post_end, post_can_grow = _grow_post(lines, ge)

    grow_pre_next = True
    while (pre_can_grow or post_can_grow) and not _context_pair_unique(
        _context_run(lines, pre_start, gs),
        _context_run(lines, ge, post_end),
        source_lines,
        source_index,
    ):
        if grow_pre_next and pre_can_grow:
            pre_start, pre_can_grow = _grow_pre(lines, pre_start)
        elif post_can_grow:
            post_end, post_can_grow = _grow_post(lines, post_end)
        else:
            pre_start, pre_can_grow = _grow_pre(lines, pre_start)
        grow_pre_next = not grow_pre_next

    return pre_start, post_end


def split_hunk_segments(
    lines: list[str],
    source_lines: list[str] | None = None,
) -> list[tuple[list[str], int]]:
    """Split hunk body lines into context-wrapped change segments.

    Returns ``(segment_lines, parent_start_index)`` tuples.  ``source_lines``
    is the full pre-image file, driving uniqueness-seeking context growth
    (see ``_grow_segment_context``).
    """
    groups: list[tuple[int, int]] = []
    i = 0

    while i < len(lines):
        if not is_change_or_blank_pm(lines[i]):
            i += 1
            continue

        start = i
        while i < len(lines):
            if lines[i].startswith(" ") and lines[i].strip():
                break
            i += 1
        groups.append((start, i))

    if not groups:
        return [(lines, 0)]

    source_index = (
        _index_source_lines(source_lines) if source_lines is not None else None
    )

    results: list[tuple[list[str], int]] = []
    for gs, ge in groups:
        pre_start, post_end = _grow_segment_context(
            lines, gs, ge, source_lines, source_index
        )
        results.append((lines[pre_start:post_end], pre_start))

    return results


def render_hunk_fragment(hunk: DiffHunk) -> str:
    """Render a DiffHunk back as ``@@ -a,b +c,d @@`` plus all body lines."""
    header = (
        f"@@ -{hunk.old_start},{hunk.old_count} +{hunk.new_start},{hunk.new_count} @@"
    )
    return "\n".join([header, *hunk.lines])


@dataclass(frozen=True)
class MovePair:
    """A detected move: a removed block content-equal to an added block.

    ``block`` is the removed text of the origin (leading whitespace kept,
    trailing stripped per line).  ``origin_idx`` / ``dest_idx`` index into
    the hunk (or segment) list passed to the detector; they are equal for a
    single-hunk move.
    """

    file_path: str
    block: str
    origin_idx: int
    dest_idx: int
    single_hunk: bool = False


class PatchStructureError(RuntimeError):
    """The patch cannot be extracted faithfully (unparsable, or inconsistent with its commit)."""


_CODE_CHAR = re.compile(r"[A-Za-z0-9_$]")


def _has_code(block: str) -> bool:
    """Whether a block carries an identifier or literal; ``*`` / ``}`` alone is not a move."""
    return bool(_CODE_CHAR.search(block))


def normalized_content_lines(text: str) -> list[str]:
    """Content-level normalization: strip each line, drop blank lines."""
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


def _content_equal(a: str, b: str) -> bool:
    return normalized_content_lines(a) == normalized_content_lines(b)


def _changed_lines(lines: list[str], prefix: str) -> str:
    """The ``prefix`` lines of *lines* in order, blank ones included.

    Move pairing compares a removed block with an added one; the context
    lines between changes are not part of either block.
    """
    return "\n".join(line[1:].rstrip() for line in lines if line.startswith(prefix))


def _old_ranges_overlap(a: DiffHunk, b: DiffHunk) -> bool:
    """True when two hunks' old-file regions intersect (not a clean move)."""
    a_end = a.old_start + a.old_count
    b_end = b.old_start + b.old_count
    return not (a_end <= b.old_start or b_end <= a.old_start)


def _block_line_positions(
    hunk: DiffHunk, removed_idx: int, added_idx: int
) -> tuple[int, int]:
    """Old/new-file line of the first removed / first added line."""
    old_line = hunk.old_start + sum(
        1 for ln in hunk.lines[:removed_idx] if ln.startswith((" ", "-"))
    )
    new_line = hunk.new_start + sum(
        1 for ln in hunk.lines[:added_idx] if ln.startswith((" ", "+"))
    )
    return old_line, new_line


def _first_semantic_index(lines: list[str], prefix: str) -> int:
    return next(
        (j for j, ln in enumerate(lines) if ln.startswith(prefix) and ln[1:].strip()),
        -1,
    )


def _pair_delete_insert(
    items: list[DiffHunk],
    used: set[int],
    *,
    check_old_overlap: bool,
) -> list[MovePair]:
    """Greedily pair pure-delete items with content-equal pure-insert items."""
    pairs: list[MovePair] = []
    for i in range(len(items)):
        if i in used:
            continue
        for j in range(i + 1, len(items)):
            if j in used:
                continue
            a, b = items[i], items[j]
            if a.file_path != b.file_path:
                continue
            if check_old_overlap and _old_ranges_overlap(a, b):
                continue
            a_type = infer_semantic_op_type(a)
            b_type = infer_semantic_op_type(b)
            if {a_type, b_type} != {"delete", "insert"}:
                continue
            if a_type == "delete":
                origin_idx, dest_idx = i, j
            else:
                origin_idx, dest_idx = j, i
            removed = _changed_lines(items[origin_idx].lines, "-")
            added = _changed_lines(items[dest_idx].lines, "+")
            if not _has_code(removed) or not _content_equal(removed, added):
                continue
            pairs.append(
                MovePair(
                    file_path=a.file_path,
                    block=removed,
                    origin_idx=origin_idx,
                    dest_idx=dest_idx,
                )
            )
            used.add(origin_idx)
            used.add(dest_idx)
            break
    return pairs


def detect_move_pairs(hunks: list[DiffHunk]) -> list[MovePair]:
    """Pair removed hunk blocks with content-equal added blocks — pure moves.

    Two shapes, both requiring content-level equality:

    * single-hunk: one hunk whose removed and added text are equal but start
      at different file lines (git merges nearby move halves into one hunk);
    * cross-hunk: a pure-delete hunk plus a pure-insert hunk of the same file
      with non-overlapping old ranges.

    Each hunk joins at most one pair (greedy, diff order): a delete shared by
    two identical inserts is a delete-plus-duplicate, not a move.
    """
    pairs: list[MovePair] = []
    used: set[int] = set()

    for i, hunk in enumerate(hunks):
        removed = _changed_lines(hunk.lines, "-")
        added = _changed_lines(hunk.lines, "+")
        if not _has_code(removed) or not added or not _content_equal(removed, added):
            continue
        removed_idx = _first_semantic_index(hunk.lines, "-")
        added_idx = _first_semantic_index(hunk.lines, "+")
        old_line, new_line = _block_line_positions(hunk, removed_idx, added_idx)
        if old_line == new_line:
            continue  # same-position replace, not a move
        pairs.append(
            MovePair(
                file_path=hunk.file_path,
                block=removed,
                origin_idx=i,
                dest_idx=i,
                single_hunk=True,
            )
        )
        used.add(i)

    pairs.extend(_pair_delete_insert(hunks, used, check_old_overlap=True))
    return pairs


def detect_segment_move_pairs(segments: list[DiffHunk]) -> list[MovePair]:
    """Pair pure-delete segments with content-equal pure-insert segments.

    The extractor's move pairing, at segment granularity: a hunk that also
    carries unrelated edits beside the relocation still fuses, and
    interleaved non-contiguous blocks never fuse into one object.  Same
    contract as ``detect_move_pairs`` (content equality, greedy, each segment
    in at most one pair) but without the old-range overlap guard: segments
    inherit the parent hunk's ``old_count`` and adjacent segments share
    context, so that guard would reject valid same-hunk moves.
    """
    return _pair_delete_insert(segments, set(), check_old_overlap=False)


__all__ = [
    "DiffHunk",
    "PatchStructureError",
    "MovePair",
    "detect_move_pairs",
    "detect_segment_move_pairs",
    "infer_semantic_op_type",
    "is_change_or_blank_pm",
    "is_semantic_change_line",
    "normalized_content_lines",
    "parse_hunks",
    "render_hunk_fragment",
    "segment_lines",
    "segment_text",
    "split_hunk_segments",
]
