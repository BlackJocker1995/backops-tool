"""Deterministic text-level operator extraction from unified diffs.

Each hunk is split into segments and mapped to semantic operators (replace /
insert / delete / move, plus delete_file / create_file for whole-file
lifecycle hunks); the text fields (context, old_code, new_code) drive the
executor's bounded-region matching.  No LLM and no AST parse are involved.
"""

from __future__ import annotations

from typing import Callable

from loguru import logger

from backops.core.operator_extraction.anchor_computation import (
    combine_anchors,
    compute_segment_anchor,
)
from backops.core.operator_extraction.context_derivation import derive_context_from_diff
from backops.core.operator_extraction.diff_parser import (
    DiffHunk,
    segment_text,
    detect_segment_move_pairs,
    infer_semantic_op_type,
    parse_hunks,
    render_hunk_fragment,
    split_hunk_segments,
)
from backops.core.models import (
    SemanticOperator,
    TextLevel,
    make_operator,
)
from backops.core.logging import CONTEXT_WIDTH, flat

log = logger.bind(component="OperatorExtraction")
log_context = logger.bind(component="OperatorExtraction.Context")
log_text = logger.bind(component="OperatorExtraction.Text")
log_move = logger.bind(component="OperatorExtraction.Move")


def _extract_text_from_hunk(hunk: DiffHunk) -> TextLevel:
    """Build the text payload of one segment from its diff lines.

    Blank lines of the changed region are kept (:func:`segment_text`): a
    backport that drops them differs from the reference tree.
    """
    old_code, new_code = segment_text(hunk.lines)
    pre_context, post_context = derive_context_from_diff(hunk)
    return TextLevel(
        old_code=old_code,
        new_code=new_code,
        pre_context=pre_context,
        post_context=post_context,
    )


def _extract_operator_from_hunk(hunk: DiffHunk) -> SemanticOperator | None:
    """Map one segment to an operator; ``None`` for a segment without a
    change, or whose blank ``-`` and ``+`` lines cancel out.

    A segment without context lines still yields its operator, with empty
    context: the executor reports it unresolved and repair places it.
    """
    op_type = infer_semantic_op_type(hunk)
    if op_type is None:
        log_text.trace("segment skipped: no text change file={}", hunk.file_path)
        return None

    text = _extract_text_from_hunk(hunk)
    if not text.pre_context and not text.post_context:
        log_context.debug(
            "segment without context file={} line={}", hunk.file_path, hunk.new_start
        )

    return make_operator(
        op_type,
        file_path=hunk.file_path,
        text=text,
    )


def _op_type_from_lines(old_lines: list[str], new_lines: list[str]) -> str:
    """Replace when both sides have lines, delete when only the old side has."""
    if old_lines and new_lines:
        return "replace"
    if old_lines:
        return "delete"
    return "insert"


def _combine_two_ops(
    a: SemanticOperator,
    b: SemanticOperator,
    source_text: str | None = None,
) -> SemanticOperator | None:
    """Weld two operators whose boundary context is identical into one.

    The caller guarantees ``a.text.post_context == b.text.pre_context`` and
    that the apply-time indent rebase will not shift that shared text (see
    ``_merge_shifts_shared_text``).  The shared text is unchanged code between
    the two change blocks; it goes into both ``old_code`` and ``new_code`` so
    the merged ``old_code`` is a contiguous slice of the source region.
    Segment anchors combine into the union region; without source text the
    merged operator carries no anchor. ``None`` when the welded operator
    would change nothing, so the caller keeps the two apart.
    """
    shared = a.text.post_context
    # An empty payload is "no line" for a delete's new text or an insert's
    # old text, and "one blank line" for a blank-only delete's old text or
    # blank-only insert's new text: the op type tells the two apart.
    old_lines = [] if a.op_type == "insert" else a.text.old_code.split("\n")
    new_lines = [] if a.op_type == "delete" else a.text.new_code.split("\n")
    if shared:
        old_lines += shared.split("\n")
        new_lines += shared.split("\n")
    if b.op_type != "insert":
        old_lines += b.text.old_code.split("\n")
    if b.op_type != "delete":
        new_lines += b.text.new_code.split("\n")
    old_code = "\n".join(old_lines)
    new_code = "\n".join(new_lines)
    if old_code == new_code:
        return None
    combined = TextLevel(
        old_code=old_code,
        new_code=new_code,
        pre_context=a.text.pre_context,
        post_context=b.text.post_context,
    )
    anchor = None
    if source_text is not None and a.anchor is not None and b.anchor is not None:
        anchor = combine_anchors(a.anchor, b.anchor)
    return make_operator(
        _op_type_from_lines(old_lines, new_lines),
        file_path=a.file_path,
        text=combined,
        source_hunk=a.source_hunk,
        anchor=anchor,
    )


def _leading_whitespace(line: str) -> str:
    """The leading spaces and tabs of one line."""
    return line[: len(line) - len(line.lstrip(" \t"))]


def _merge_shifts_shared_text(a: SemanticOperator) -> bool:
    """Whether welding *a* with its successor would shift the shared text.

    The applier rebases a replace payload from its first line's indentation
    onto the first replaced line's, moving every payload line by that
    difference.  A merged operator's payload starts with *a*'s new_code, or
    with the shared boundary text when *a* deletes; either way the shared
    text must not move, which holds exactly while the payload's first line
    and the first old line are indented alike.
    """
    old_lines = a.text.old_code.splitlines()
    payload = a.text.new_code if a.text.new_code else a.text.post_context
    payload_lines = payload.splitlines()
    if not old_lines or not payload_lines:
        return False
    return _leading_whitespace(old_lines[0]) != _leading_whitespace(payload_lines[0])


def _merge_adjacent_ops(
    ops: list[SemanticOperator], source_text: str | None = None
) -> list[SemanticOperator]:
    """Merge adjacent operators whose extracted ``post_context == pre_context``.

    The criterion is applied after extraction: segments carry grown context,
    but only strictly equal surviving context guarantee the shared boundary
    belongs to both sides and no intermediate code is lost.  Pairs whose
    shared text the apply-time indent rebase would shift stay split (see
    ``_merge_shifts_shared_text``).
    """
    if len(ops) <= 1:
        return ops
    merged: list[SemanticOperator] = [ops[0]]
    for curr in ops[1:]:
        prev = merged[-1]
        combined = None
        if (
            prev.text.post_context
            and prev.text.post_context == curr.text.pre_context
            and not _merge_shifts_shared_text(prev)
        ):
            combined = _combine_two_ops(prev, curr, source_text)
            if combined is not None:
                log.debug(
                    "merged adjacent ops: shared_context='{}'",
                    flat(prev.text.post_context, CONTEXT_WIDTH),
                )
        if combined is None:
            merged.append(curr)
        else:
            merged[-1] = combined
    return merged


def _segment_hunk(
    hunk: DiffHunk, segment_lines: list[str], parent_start: int
) -> DiffHunk:
    """Build a segment DiffHunk whose starts are offset into the parent hunk."""
    new_offset = sum(1 for ln in hunk.lines[:parent_start] if ln.startswith((" ", "+")))
    old_offset = sum(1 for ln in hunk.lines[:parent_start] if ln.startswith((" ", "-")))
    return DiffHunk(
        file_path=hunk.file_path,
        old_start=hunk.old_start + old_offset,
        old_count=hunk.old_count,
        new_start=hunk.new_start + new_offset,
        new_count=hunk.new_count,
        lines=segment_lines,
    )


_MAX_FULL_SOURCE_HUNK_LINES = 80
_COMPACT_SOURCE_HUNK_CONTEXT = 8


def _compact_source_hunk(
    hunk: DiffHunk,
    parent_hunk_text: str,
    segment_hunk: DiffHunk,
) -> str:
    """Keep ``source_hunk`` compact when *hunk* is a whole-file diff."""
    if len(hunk.lines) <= _MAX_FULL_SOURCE_HUNK_LINES:
        return parent_hunk_text
    lines = segment_hunk.lines
    first_pm = next(
        (i for i, ln in enumerate(lines) if ln.startswith(("+", "-"))), None
    )
    if first_pm is None:
        return render_hunk_fragment(segment_hunk)
    last_pm = max(i for i, ln in enumerate(lines) if ln.startswith(("+", "-")))
    lo = max(0, first_pm - _COMPACT_SOURCE_HUNK_CONTEXT)
    hi = min(len(lines), last_pm + _COMPACT_SOURCE_HUNK_CONTEXT + 1)
    trimmed = lines[lo:hi]
    old_count = sum(1 for ln in trimmed if ln.startswith((" ", "-")))
    new_count = sum(1 for ln in trimmed if ln.startswith((" ", "+")))
    old_start = segment_hunk.old_start + lo
    new_start = segment_hunk.new_start + lo
    header = f"@@ -{old_start},{old_count} +{new_start},{new_count} @@"
    return "\n".join([header, *trimmed])


def _extract_operators_from_hunk(
    hunk: DiffHunk,
    segment_tuples: list[tuple[list[str], int]],
    skip_segments: frozenset[int] | set[int] = frozenset(),
    source_text: str | None = None,
) -> list[SemanticOperator]:
    """Extract and merge operators from a hunk's segments not fused into a move.

    Every operator carries the complete parent hunk as ``source_hunk`` so the
    repair agent sees sibling edits and context.  With source text available,
    each operator also gets its extraction-time structural anchor (region
    lines derived from the hunk structure, not text matching).
    """
    parent_hunk_text = render_hunk_fragment(hunk)
    ops: list[SemanticOperator] = []
    for idx, (segment_lines, parent_start) in enumerate(segment_tuples):
        if idx in skip_segments:
            continue
        segment_hunk = _segment_hunk(hunk, segment_lines, parent_start)
        operator = _extract_operator_from_hunk(segment_hunk)
        if operator is not None:
            operator.source_hunk = _compact_source_hunk(
                hunk, parent_hunk_text, segment_hunk
            )
            if source_text is not None:
                operator.anchor = compute_segment_anchor(
                    hunk.old_file_path or hunk.file_path,
                    source_text,
                    segment_hunk.old_start,
                    segment_lines,
                )
            ops.append(operator)
    return _merge_adjacent_ops(ops, source_text)


def _build_move_operator(origin: DiffHunk, dest: DiffHunk) -> SemanticOperator | None:
    """Fuse a delete+insert segment pair into one MoveOperator.

    ``old_code == new_code == block``; ``pre/post`` context bracket the origin
    region, ``dest_pre/dest_post`` the destination.  ``None`` when any of the
    four context is blank — the caller then keeps the delete+insert split.
    """
    block = "".join(ln[1:].rstrip() + "\n" for ln in origin.lines if ln.startswith("-"))
    if not block.strip():
        return None

    origin_pre, origin_post = derive_context_from_diff(origin)
    dest_pre, dest_post = derive_context_from_diff(dest)
    if not all(a.strip() for a in (origin_pre, origin_post, dest_pre, dest_post)):
        return None

    op = make_operator(
        "move",
        file_path=origin.file_path,
        text=TextLevel(
            old_code=block,
            new_code=block,
            pre_context=origin_pre,
            post_context=origin_post,
        ),
        dest_pre_context=dest_pre,
        dest_post_context=dest_post,
        source_hunk="\n".join(
            [render_hunk_fragment(origin), render_hunk_fragment(dest)]
        ),
    )
    log_move.debug(
        "fused move op file={} block_lines={} origin_line={} dest_line={}",
        origin.file_path,
        len(block.splitlines()),
        origin.old_start,
        dest.new_start,
    )
    return op


def _created_file_content(hunk: DiffHunk) -> str:
    """The new file's content: every ``+`` line verbatim, newline-terminated.

    ``\\ No newline at end of file`` after the last line drops the final newline.
    """
    content = "".join(ln[1:] + "\n" for ln in hunk.lines if ln.startswith("+"))
    if content and any(ln.startswith("\\") for ln in hunk.lines):
        content = content[:-1]
    return content


def _lifecycle_operator(hunk: DiffHunk) -> SemanticOperator | None:
    """delete_file / create_file operator for a whole-file hunk.

    ``None`` for a created file whose content is blank, which the operator
    model cannot carry.
    """
    if hunk.is_whole_file_delete:
        return make_operator(
            "delete_file",
            file_path=hunk.file_path,
            text=TextLevel(),
            source_hunk=render_hunk_fragment(hunk),
        )
    content = _created_file_content(hunk)
    if not content.strip():
        log_text.debug("skipped blank created file={}", hunk.file_path)
        return None
    return make_operator(
        "create_file",
        file_path=hunk.file_path,
        text=TextLevel(new_code=content),
        source_hunk=render_hunk_fragment(hunk),
    )


def build_operators(
    diff: str,
    instance_id: str,
    source_file_reader: Callable[[str], str | None] | None = None,
) -> list[SemanticOperator]:
    """Extract operators from a unified diff.

    Args:
        diff: Full unified diff text.
        instance_id: Instance identifier for extraction logs.
        source_file_reader: Resolves a pre-image path to its full content
            (``None`` if unreadable).  With content, segment contexts grow
            only until unique in that file, lines compared without their
            surrounding whitespace; without, each side takes a fixed
            3-line cap (see ``split_hunk_segments``).

    Returns:
        SemanticOperator list in diff order, with fused moves appended.  Empty
        when the diff has no hunks.
    """
    log.debug("start: instance={} diff_lines={}", instance_id, diff.count("\n"))

    hunks = parse_hunks(diff, log=log)
    log.debug("parsed {} hunk(s)", len(hunks))

    source_text_cache: dict[str, str | None] = {}
    source_lines_cache: dict[str, list[str] | None] = {}

    def _source_text_for(path: str) -> str | None:
        if path not in source_text_cache:
            source_text_cache[path] = (
                source_file_reader(path) if source_file_reader else None
            )
        return source_text_cache[path]

    def _source_lines_for(path: str) -> list[str] | None:
        if path not in source_lines_cache:
            content = _source_text_for(path)
            source_lines_cache[path] = (
                content.splitlines() if content is not None else None
            )
        return source_lines_cache[path]

    # Move pairing runs on the raw segments, before the op-level merge, so a
    # relocation's two halves are still visible as a delete+insert pair; the
    # fused segments are then excluded from extraction.
    raw_by_hunk: dict[int, list[tuple[list[str], int]]] = {}
    flat_segments: list[tuple[int, int, DiffHunk]] = []
    for i, hunk in enumerate(hunks):
        if hunk.is_whole_file_delete or hunk.is_whole_file_create:
            continue
        raw = split_hunk_segments(
            hunk.lines,
            source_lines=_source_lines_for(hunk.old_file_path or hunk.file_path),
        )
        raw_by_hunk[i] = raw
        for seg_idx, (seg_lines, parent_start) in enumerate(raw):
            flat_segments.append(
                (i, seg_idx, _segment_hunk(hunk, seg_lines, parent_start))
            )

    move_ops: list[tuple[SemanticOperator, int, int]] = []
    fused_segments: dict[int, set[int]] = {}
    for pair in detect_segment_move_pairs([seg for _, _, seg in flat_segments]):
        origin_hunk, origin_seg, origin = flat_segments[pair.origin_idx]
        dest_hunk, dest_seg, dest = flat_segments[pair.dest_idx]
        op = _build_move_operator(origin, dest)
        if op is None:
            continue
        move_ops.append((op, origin_hunk, dest_hunk))
        fused_segments.setdefault(origin_hunk, set()).add(origin_seg)
        fused_segments.setdefault(dest_hunk, set()).add(dest_seg)

    operators: list[SemanticOperator] = []
    for i, hunk in enumerate(hunks):
        log.trace(
            "hunk {}/{}: file={} old={}-{} new={}-{}",
            i + 1,
            len(hunks),
            hunk.file_path,
            hunk.old_start,
            hunk.old_start + hunk.old_count,
            hunk.new_start,
            hunk.new_start + hunk.new_count,
        )

        # A whole-file hunk is a lifecycle event, not a bounded-region edit:
        # no context can exist, so it never goes through segment extraction.
        if hunk.is_whole_file_delete or hunk.is_whole_file_create:
            op = _lifecycle_operator(hunk)
            ops = [op] if op is not None else []
        else:
            ops = _extract_operators_from_hunk(
                hunk,
                raw_by_hunk[i],
                skip_segments=fused_segments.get(i, frozenset()),
                source_text=_source_text_for(hunk.old_file_path or hunk.file_path),
            )
        operators.extend(ops)

    operators.extend(op for op, _origin_hunk, _dest_hunk in move_ops)

    log.debug("extracted {} operator(s)", len(operators))
    return operators


__all__ = ["build_operators"]
