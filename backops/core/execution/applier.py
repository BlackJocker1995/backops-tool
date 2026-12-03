"""Resolve an operator to text edits: where they land and what text they write."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from loguru import logger

from backops.core.execution.context_resolver import (
    ContextResolver,
    _Match,
    effective_post_context,
    effective_pre_context,
)
from backops.core.execution.span_matching import (
    resolve_exact_bounded_delete_span,
    resolve_exact_bounded_replace_span,
)
from backops.core.execution.match_normalization import (
    base_indent,
    destination_indent,
    first_line_indent,
    insert_payload_line_at,
    rebase_line,
    rebase_to_indent,
)
from backops.core.logging import CONTEXT_WIDTH, SNIPPET_WIDTH, flat

if TYPE_CHECKING:
    from backops.core.models import SemanticOperator

log = logger.bind(component="Executor.Applier")


@dataclass(frozen=True)
class Edit:
    """``content[start:end]`` becomes ``text``.

    ``deduplicated`` marks an insert whose payload already exists near its
    context; such an edit is empty.
    """

    start: int
    end: int
    text: str
    deduplicated: bool = False

    def apply(self, content: str) -> str:
        return content[: self.start] + self.text + content[self.end :]


MoveFailure = Literal["origin", "dest_context", "dest_inside_origin"]

#: Idempotent-replay locality: a replayed insert sits directly at its context;
#: allow a couple of lines of blank-line jitter, nothing more.
_DEDUP_LOCALITY_LINES = 2


@dataclass(frozen=True)
class MoveResolution:
    """Outcome of :meth:`Applier.resolve_move`.

    ``edits`` delete the block at its origin, then insert it at the
    destination (offsets of the second edit are post-delete); empty when
    ``failure`` is set.  ``origin`` (the deleted span) and ``insert_at`` are
    base-content offsets, filled once resolved.
    """

    edits: tuple[Edit, ...] = ()
    failure: MoveFailure | None = None
    origin: tuple[int, int] | None = None
    insert_at: int | None = None
    deduplicated: bool = False


def _edge_blank_counts(lines: list[str]) -> tuple[int, int]:
    lead = next((i for i, line in enumerate(lines) if line.strip()), len(lines))
    trail = next(
        (i for i, line in enumerate(reversed(lines)) if line.strip()), len(lines)
    )
    return lead, trail


def _fit_blank_edges(content: str, start: int, end: int, block: str) -> tuple[int, int]:
    """Give a whole-line span exactly the leading/trailing blank lines *block* has.

    A move carries the blank lines its diff moved, and no others.
    """
    if (start and content[start - 1] != "\n") or (end and content[end - 1] != "\n"):
        return start, end
    want_lead, want_trail = _edge_blank_counts(block.splitlines())
    span = content[start:end].splitlines(keepends=True)
    have_lead, have_trail = _edge_blank_counts(span)
    if have_lead == len(span):
        return start, end

    extra_trail = max(have_trail - want_trail, 0)
    end -= sum(len(line) for line in span[len(span) - extra_trail :])
    start += sum(len(line) for line in span[: max(have_lead - want_lead, 0)])

    for _ in range(want_trail - have_trail):
        stop = content.find("\n", end)
        if stop == -1 or content[end:stop].strip():
            break
        end = stop + 1
    for _ in range(want_lead - have_lead):
        if not start:
            break
        prev = content.rfind("\n", 0, start - 1) + 1
        if content[prev : start - 1].strip():
            break
        start = prev
    return start, end


def _step_past_leading_blanks(content: str, start: int, end: int) -> int:
    """Advance *start* past the blank lines that open ``content[start:end]``."""
    at = start
    while at < end:
        line_end = content.find("\n", at)
        if line_end == -1 or line_end >= end or content[at:line_end].strip():
            break
        at = line_end + 1
    return at


def _trailing_blank_lines(text: str) -> int:
    """Number of blank lines that end *text* (``0`` when its last line has text)."""
    count = 0
    for line in reversed(text.split("\n")):
        if line.strip():
            break
        count += 1
    return count


def _blank_lines_at(content: str, at: int) -> int:
    """Number of blank lines that start at line start *at*."""
    count = 0
    while at < len(content):
        line_end = content.find("\n", at)
        if line_end == -1 or content[at:line_end].strip():
            break
        count += 1
        at = line_end + 1
    return count


def _extend_over_edge_blanks(
    content: str, start: int, end: int, old_code: str
) -> tuple[int, int]:
    """Grow a matched span over the blank lines that begin and end *old_code*.

    Matching works on text lines, so a blank first or last line of the old
    text lies just outside the span; it is part of what the edit replaces.
    The span is left alone where the content has no blank line to add.
    """
    lines = old_code.split("\n")
    text_lines = [i for i, line in enumerate(lines) if line.strip()]
    if not text_lines:
        return start, end
    leading = text_lines[0]
    trailing = len(lines) - 1 - text_lines[-1]
    for _ in range(leading):
        if start == 0 or content[start - 1] != "\n":
            break
        previous = content.rfind("\n", 0, start - 1) + 1
        if content[previous : start - 1].strip():
            break
        start = previous
    if (
        trailing
        and end < len(content)
        and content[end] == "\n"
        and not (start < end and content[end - 1] == "\n")
    ):
        # The span stops before its last line's terminator; take it in.
        end += 1
    for _ in range(trailing):
        line_end = content.find("\n", end)
        if line_end == -1 or content[end:line_end].strip():
            break
        end = line_end + 1
    return start, end


def _line_terminated(text: str) -> str:
    """*text* with every line ended by a newline, a trailing blank line included.

    ``"a\\n"`` names two lines (``a`` and a blank one); written before another
    line they take ``"a\\n\\n"``, or the blank line would have no end.
    """
    return "".join(line + "\n" for line in text.split("\n"))


def _insert_text(content: str, at: int, payload: str) -> str:
    """Text that writes *payload*'s lines at the line start *at* of *content*.

    Before another line every payload line ends with a newline of its own,
    so a blank line that follows is kept. At the end of a file without a
    final newline the last payload line takes its place: no newline after it.
    """
    if at == len(content) and content and not content.endswith("\n"):
        return "\n" + payload
    return _line_terminated(payload)


class Applier:
    """Compute the edits an operator makes to file content."""

    def __init__(
        self,
        context_resolver: ContextResolver,
        *,
        trace: Callable[..., None] | None = None,
    ) -> None:
        self._context_resolver = context_resolver
        self._trace = trace if trace is not None else (lambda *a, **k: None)

    def resolve_and_apply(
        self,
        content: str,
        operator: SemanticOperator,
    ) -> Edit | None:
        """Resolve a replace/delete/insert from its two-sided context and compute its edit.

        ``None`` means the span did not resolve uniquely.
        """
        pre, post = self._context_resolver.resolution_context_pair(operator)
        if operator.op_type == "insert":
            return self._resolve_insert(content, operator, pre, post)
        if operator.op_type not in ("replace", "delete"):
            raise ValueError(f"resolve_and_apply does not handle {operator.op_type!r}")
        if not operator.text.old_code.strip():
            # A blank-only old side names blank lines between the contexts:
            # deleted by a delete, swapped for the new text by a replace.
            if operator.op_type == "delete":
                return self._resolve_blank_delete(content, operator, pre, post)
            return self._resolve_blank_replace(content, operator, pre, post)
        if not (pre and post):
            self._trace(
                "resolve-region op={} single-sided context not accepted",
                operator.op_type,
            )
            return None

        bounded = self._context_resolver.locate_bounded_region(
            content,
            operator,
            pre_context=pre,
            post_context=post,
        )
        if bounded is None:
            self._trace(
                "resolve-region op={} bounded failed (no context pair)",
                operator.op_type,
            )
            return None
        self._trace(
            "resolve-region op={} bounded region_bytes={}-{}",
            operator.op_type,
            bounded[0],
            bounded[1],
        )
        match = self.match_from_bounded_region(content, operator, bounded)
        if match is None:
            return None
        replacement = self.replacement_text_for_match(content, match, operator)
        return Edit(match.start, match.end, replacement)

    def _insert_point(
        self, content: str, operator: SemanticOperator, pre: str, post: str
    ) -> int | None:
        """Byte offset between the pre and post contexts where an edit lands.

        The context pair is matched without its blank lines; the raw pre
        context says how many blank lines sit between its last text line and
        the edit, so the point moves past exactly that many blank lines.
        ``None`` when the pair does not resolve uniquely.
        """
        match = self._context_resolver.locate_insert_context(
            content,
            pre_context=pre,
            post_context=post,
        )
        self._trace(
            "resolve-region op=insert start={} pre='{}' post='{}'",
            None if match is None else match.start,
            flat(pre, CONTEXT_WIDTH),
            flat(post, CONTEXT_WIDTH),
        )
        if match is None:
            return None
        start = match.start
        for _ in range(_trailing_blank_lines(operator.text.pre_context)):
            line_end = content.find("\n", start)
            if line_end == -1 or content[start:line_end].strip():
                break
            start = line_end + 1
        return start

    def _resolve_insert(
        self, content: str, operator: SemanticOperator, pre: str, post: str
    ) -> Edit | None:
        start = self._insert_point(content, operator, pre, post)
        if start is None:
            return None
        match = _Match(start=start, end=start)
        payload = operator.text.new_code
        if not payload.strip():
            return self._blank_line_edit(content, start, payload.count("\n") + 1)
        replacement = self.sanitize_insert_code(payload, operator)
        replacement = self.dedup_insert_lines(content, match, replacement)
        if not replacement:
            return Edit(match.start, match.start, "", deduplicated=True)
        return Edit(match.start, match.end, _insert_text(content, start, replacement))

    def _blank_span_end(self, content: str, start: int, count: int) -> int:
        """End of up to *count* blank lines that start at the line start *start*."""
        end = start
        for _ in range(count):
            if not _blank_lines_at(content, end):
                break
            end = content.find("\n", end) + 1
        return end

    def _resolve_blank_delete(
        self, content: str, operator: SemanticOperator, pre: str, post: str
    ) -> Edit | None:
        """Remove the blank lines a blank-only delete names, between its contexts."""
        start = self._insert_point(content, operator, pre, post)
        if start is None:
            return None
        end = self._blank_span_end(
            content, start, operator.text.old_code.count("\n") + 1
        )
        if end == start:
            return Edit(start, start, "", deduplicated=True)
        return Edit(start, end, "")

    def _resolve_blank_replace(
        self, content: str, operator: SemanticOperator, pre: str, post: str
    ) -> Edit | None:
        """Put a replace's new text where its blank-only old side sat, between
        its contexts."""
        start = self._insert_point(content, operator, pre, post)
        if start is None:
            return None
        end = self._blank_span_end(
            content, start, operator.text.old_code.count("\n") + 1
        )
        replacement = self.sanitize_insert_code(operator.text.new_code, operator)
        if not replacement:
            return Edit(start, end, "")
        replacement = self.normalize_edit_boundaries(
            content, _Match(start, end), _line_terminated(replacement)
        )
        return Edit(start, end, replacement)

    @staticmethod
    def _blank_line_edit(content: str, at: int, count: int) -> Edit:
        """Insert *count* blank lines at *at*, or none when blank lines sit there.

        The point already lies past the pre context's own blank lines, so a
        blank line at ``at`` is the one this edit would add: the edit was
        applied before and deduplicates.
        """
        if _blank_lines_at(content, at):
            return Edit(at, at, "", deduplicated=True)
        return Edit(at, at, "\n" * count)

    def resolve_move(
        self,
        content: str,
        operator: SemanticOperator,
    ) -> MoveResolution:
        """Resolve both regions of a move against *content* and build its two edits.

        The origin span is the block's exact delete span inside the origin
        region; the insertion point opens the destination region, past its
        leading blank lines.  The moved text is the deleted span rebased onto
        the destination indent, judged on the content with the origin removed.
        """
        pre, post = self._context_resolver.resolution_context_pair(operator)
        origin_region = self._context_resolver.locate_bounded_region(
            content,
            operator,
            pre_context=pre,
            post_context=post,
        )
        origin = None
        if origin_region is not None:
            origin = resolve_exact_bounded_delete_span(
                content,
                region_start=origin_region[0],
                region_end=origin_region[1],
                old_code=operator.text.old_code,
                file_path=operator.file_path,
                allow_collapsed=True,
            )
        if origin is None:
            dest_pre, dest_post = self._context_resolver.dest_resolution_context_pair(
                operator
            )
            dest_region = self._context_resolver.locate_bounded_region(
                content,
                operator,
                pre_context=dest_pre,
                post_context=dest_post,
                match_old_code=False,
            )
            if dest_region is not None:
                insert_at = _step_past_leading_blanks(
                    content, dest_region[0], dest_region[1]
                )
                payload = [
                    ln.strip()
                    for ln in operator.text.old_code.splitlines()
                    if ln.strip()
                ]
                if payload:
                    dest_lines = content[insert_at : dest_region[1]].splitlines()
                    stripped_dest = [ln.strip() for ln in dest_lines if ln.strip()]
                    if (
                        len(stripped_dest) >= len(payload)
                        and stripped_dest[: len(payload)] == payload
                    ):
                        self._trace(
                            "move dedup: payload already present at destination"
                        )
                        return MoveResolution(deduplicated=True)
            self._trace(
                "move block not located in origin region: '{}'",
                flat(operator.text.old_code, SNIPPET_WIDTH),
            )
            return MoveResolution(failure="origin")
        origin = _fit_blank_edges(content, origin[0], origin[1], operator.text.old_code)

        dest_pre, dest_post = self._context_resolver.dest_resolution_context_pair(
            operator
        )
        dest_region = self._context_resolver.locate_bounded_region(
            content,
            operator,
            pre_context=dest_pre,
            post_context=dest_post,
            match_old_code=False,
        )
        if dest_region is None:
            self._trace("move destination region not found")
            return MoveResolution(failure="dest_context", origin=origin)

        insert_at = _step_past_leading_blanks(content, dest_region[0], dest_region[1])
        origin_start, origin_end = origin
        if origin_start < insert_at < origin_end:
            self._trace(
                "move rejected: destination {} inside origin {}", insert_at, origin
            )
            return MoveResolution(
                failure="dest_inside_origin", origin=origin, insert_at=insert_at
            )

        remaining = content[:origin_start] + content[origin_end:]
        at = (
            insert_at
            if insert_at <= origin_start
            else insert_at - (origin_end - origin_start)
        )
        block = self._render_moved_block(
            remaining, at, content[origin_start:origin_end], operator.file_path
        )
        return MoveResolution(
            edits=(Edit(origin_start, origin_end, ""), Edit(at, at, block)),
            origin=origin,
            insert_at=insert_at,
        )

    @staticmethod
    def _render_moved_block(
        content: str, at: int, span_text: str, file_path: str
    ) -> str:
        """Rebase *span_text* onto the indent at *at*, keeping its trailing blank lines."""
        line_start = content.rfind("\n", 0, at) + 1
        if at == line_start:
            target_indent = destination_indent(content, line_start, file_path)
            prefix = ""
        else:
            target_indent = base_indent(content, at)
            prefix = "\n"
        source_indent = first_line_indent(span_text)
        rendered = [
            "" if not line.strip() else rebase_line(line, source_indent, target_indent)
            for line in span_text.splitlines()
        ]
        return prefix + "\n".join(rendered) + "\n"

    def match_from_bounded_region(
        self,
        content: str,
        operator: SemanticOperator,
        bounded: tuple[int, int],
    ) -> _Match | None:
        """Locate the operator's old_code span inside a bounded region.

        The old text line for line is tried first: such a span covers every
        line the edit names, blank and comment lines at its edges included.
        Otherwise the semantic match covers the text lines only (standalone
        comments and blank lines are not matched), and the span grows over
        the blank lines at the old text's edges.
        """
        old_code = operator.text.old_code
        region_text = content[bounded[0] : bounded[1]]
        # A verbatim match must hold whole lines: one that starts inside a
        # line (another indentation) leaves the line match to the resolver.
        verbatim = (
            [
                found
                for found in re.finditer(
                    re.escape(_line_terminated(old_code)), region_text
                )
                if found.start() == 0 or region_text[found.start() - 1] == "\n"
            ]
            if old_code
            else []
        )
        if len(verbatim) == 1:
            found = verbatim[0]
            return _Match(
                start=bounded[0] + found.start(), end=bounded[0] + found.end()
            )
        resolve = (
            resolve_exact_bounded_delete_span
            if operator.op_type == "delete"
            else resolve_exact_bounded_replace_span
        )
        span = resolve(
            content,
            region_start=bounded[0],
            region_end=bounded[1],
            old_code=old_code,
            file_path=operator.file_path,
            allow_collapsed=True,
        )
        if span is None:
            self._trace(
                "match failed: {} old_code not located in region: '{}'",
                operator.op_type,
                flat(old_code, SNIPPET_WIDTH),
            )
            return None
        start, end = _extend_over_edge_blanks(content, span[0], span[1], old_code)
        return _Match(start=start, end=end)

    def replacement_text_for_match(
        self,
        content: str,
        match: _Match,
        operator: SemanticOperator,
    ) -> str:
        if operator.op_type == "delete":
            return ""
        new_code = operator.text.new_code
        if not new_code.strip():
            # A blank-only new side: the matched text gives way to blank
            # lines. A span that kept its line terminator needs one more than
            # one that did not.
            count = new_code.count("\n") + 1
            if not content[match.start : match.end].endswith(("\n", "\r")):
                count -= 1
            return "\n" * count
        replacement = self.normalize_replace_indent(content, match, new_code)
        # A span that kept its line terminator takes lines that each end
        # with one; otherwise the terminator left in place ends the last line.
        if content[match.start : match.end].endswith(("\n", "\r")):
            replacement = _line_terminated(replacement)
        return self.normalize_edit_boundaries(content, match, replacement)

    @staticmethod
    def normalize_replace_indent(content: str, match: _Match, replacement: str) -> str:
        """Rebase the payload from its first text line's indent onto the
        indent of the span's first text line (a span may open with blank
        lines, which carry none)."""
        if not replacement:
            return replacement

        line_start = content.rfind("\n", 0, match.start) + 1
        if match.start != line_start:
            return rebase_to_indent(replacement, "")
        at = match.start
        for line in content[match.start : match.end].split("\n"):
            if line.strip():
                break
            at += len(line) + 1
        target_indent = base_indent(content, at) if at < match.end else ""
        return rebase_to_indent(replacement, target_indent)

    def normalize_edit_boundaries(
        self,
        content: str,
        match: _Match,
        replacement: str,
    ) -> str:
        """Ensure replacement payload does not merge with neighboring lines."""
        if not replacement:
            return replacement

        normalized = replacement
        matched_text = content[match.start : match.end]
        prev_char = content[match.start - 1] if match.start > 0 else ""
        next_char = content[match.end] if match.end < len(content) else ""

        # A matched span that consumed its line terminator must keep one, or the
        # following line joins the payload.
        if matched_text.endswith(("\n", "\r")) and not normalized.endswith(
            ("\n", "\r")
        ):
            normalized = normalized + "\n"

        if (
            prev_char
            and prev_char not in {"\n", "\r"}
            and not normalized.startswith("\n")
        ):
            normalized = "\n" + normalized
        if (
            next_char
            and next_char not in {"\n", "\r"}
            and not normalized.endswith("\n")
        ):
            normalized = normalized + "\n"
        return normalized

    def sanitize_insert_code(self, text: str, operator: SemanticOperator) -> str:
        """Strip duplicated context lines from insert payloads.

        LLM-generated inserts sometimes echo surrounding context before the real
        payload. Removing matching prefix/suffix context keeps the inserted block
        focused and avoids duplicated lines that break syntax.
        """
        # Leading and trailing blank lines are part of the payload (the
        # source hunk adds them); only a literal ``\\n`` escape is undone.
        normalized = text
        if "\n" not in normalized and "\\n" in normalized:
            # Single-line payload carrying literal escape sequences.
            normalized = normalized.replace("\\n", "\n")
        if not normalized:
            return ""

        sanitized_pre = effective_pre_context(
            operator.text.pre_context, operator.text.new_code
        )
        sanitized_post = effective_post_context(
            operator.text.post_context, operator.text.new_code
        )

        def _indent_of(s: str) -> int:
            return len(s) - len(s.lstrip())

        lines = normalized.split("\n")
        pre_raw = [ln for ln in sanitized_pre.splitlines() if ln.strip()]
        post_raw = [ln for ln in sanitized_post.splitlines() if ln.strip()]

        start = 0
        pi = 0
        while start < len(lines) and pi < len(pre_raw):
            cl, al = lines[start], pre_raw[pi]
            if cl.strip() == al.strip() and _indent_of(cl) == _indent_of(al):
                start += 1
                pi += 1
            else:
                break

        end = len(lines)
        qi = len(post_raw) - 1
        while end > start and qi >= 0:
            cl, al = lines[end - 1], post_raw[qi]
            if cl.strip() == al.strip() and _indent_of(cl) == _indent_of(al):
                end -= 1
                qi -= 1
            else:
                break

        cleaned = "\n".join(lines[start:end])
        # A payload made only of echoed context is kept whole.
        if not cleaned.strip():
            return normalized
        return cleaned

    def dedup_insert_lines(
        self,
        content: str,
        match: _Match,
        new_code: str,
    ) -> str:
        """Return "" when the payload block already sits at the insertion point.

        Idempotent-replay guard: the payload must occur as one CONTIGUOUS
        non-blank whitespace-stripped block at/within ``_DEDUP_LOCALITY_LINES``
        non-blank lines after the insert point, or ending immediately before it.
        Statements separated by other code do not dedup — two legitimate inserts
        of the same line at nearby context must both land.
        """
        if not new_code.strip():
            return new_code

        dup_line = insert_payload_line_at(
            content, match.start, new_code, locality=_DEDUP_LOCALITY_LINES
        )
        if dup_line is not None:
            self._trace(
                "insert dedup: payload already at the insertion point (L{})",
                dup_line,
            )
            return ""
        return new_code
