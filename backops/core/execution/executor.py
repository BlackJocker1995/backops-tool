"""Chain-apply one file's operators and check the merged result."""

from __future__ import annotations

import difflib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from loguru import logger
from backops.core.execution.gumtree_locate import AnchorResolution, GumTreeLocator
from backops.core.execution.match_normalization import (
    insert_payload_line_at,
    rebase_to_indent,
)

from backops.core.execution.context_resolver import ContextResolver
from backops.core.execution.applier import (
    Applier,
    Edit,
    _blank_lines_at,
    _extend_over_edge_blanks,
    _insert_text,
    _line_terminated,
    _trailing_blank_lines,
)
from backops.core.execution.diagnostics import DiagnosticsReporter, excerpt_text
from backops.core.execution.existence import ExistenceCheck
from backops.core.execution.checks import (
    CheckChain,
    CheckContext,
    SyntaxCheck,
    build_check_chain,
)
from backops.core.execution.tree_sitter_scope import tree_sitter_syntax_error
from backops.core.models import FailureReason, NoopEvidence, SemanticOperator

log = logger.bind(component="Executor")

Violation = tuple[str, int, str]
LineRange = tuple[int, int]
GroupCheckStatus = Literal["not_run", "not_required", "passed", "failed"]


@dataclass
class OperatorApplication:
    """Observed application, not validation; record only the method that resolved."""

    location_method: (
        Literal["context_match", "gumtree_mapping", "file_operation"] | None
    ) = None
    status: Literal["not_applied", "applied_to_candidate", "no_op"] = "not_applied"
    # Set with status "no_op": "file_state" when the file's absence, its
    # byte-identical content, or an edit that left it unchanged was checked;
    # "text_match" when a whitespace-insensitive payload match near the
    # context or anchor was the only grounds.
    noop_evidence: NoopEvidence | None = None


@dataclass
class ChainState:
    """Pure chain-apply outcome, no checks (:meth:`Executor.apply_chain`).

    ``running`` is the content after the last operator: failed and no-op
    operators leave it unchanged for their successors; ``None`` means the
    file is absent at that point (never existed, or a ``delete_file`` removed
    it).  ``failures``/``noop_indices`` are keyed/indexed by operator position;
    ``applications`` is keyed by stable ID and describes this candidate only.
    """

    running: str | None
    failures: dict[int, list[FailureReason]] = field(default_factory=dict)
    noop_indices: list[int] = field(default_factory=list)
    added_ranges: list[list[LineRange]] = field(default_factory=list)
    applications: dict[str, OperatorApplication] = field(default_factory=dict)


@dataclass
class GroupApplyResult:
    """Outcome of :meth:`Executor.check_operator_group`.

    Non-empty ``failures`` means the check did not run and ``final_content`` is
    ``None``.  Otherwise ``final_content`` is the merged file: ``""`` when a
    ``delete_file`` removed a file that existed, ``None`` when the file was
    absent and still is.  ``noop_indices`` operators left the file unchanged
    and never fail the group.  ``added_ranges`` are 1-based inclusive lines of
    the final file; ``per_op_violations[-1]`` holds violations no operator's
    added lines contain. ``applications`` records candidate application, never
    individual validation; ``check_status`` describes configured static group
    checks, independently of submission and benchmark verification.
    """

    ok: bool
    final_content: str | None
    added_ranges: list[list[LineRange]]
    failures: dict[int, list[FailureReason]] = field(default_factory=dict)
    noop_indices: list[int] = field(default_factory=list)
    violations: list[Violation] = field(default_factory=list)
    per_op_violations: dict[int, list[Violation]] = field(default_factory=dict)
    applications: dict[str, OperatorApplication] = field(default_factory=dict)
    check_status: GroupCheckStatus = "not_run"


def _line_aligned(text: str, index: int) -> bool:
    return index == 0 or index == len(text) or text[index - 1] == "\n"


def _split_lines(text: str) -> list[str]:
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    return lines


@dataclass(frozen=True)
class _LineHunk:
    """Whole-line window an edit touched: lines ``first+1 .. first+len(old)``
    of the file before become ``first+1 .. first+len(new)`` after."""

    first: int
    old_count: int
    new_count: int
    opcodes: list[tuple[str, int, int, int, int]]

    @classmethod
    def of(cls, before: str, after: str, edit: Edit) -> _LineHunk:
        start = before.rfind("\n", 0, edit.start) + 1
        old_end = edit.end
        new_end = edit.start + len(edit.text)
        # before[old_end:] == after[new_end:], so one step past the next
        # newline of the shared suffix aligns both windows.
        if not (_line_aligned(before, old_end) and _line_aligned(after, new_end)):
            newline = before.find("\n", old_end)
            step = (len(before) if newline == -1 else newline + 1) - old_end
            old_end += step
            new_end += step
        old_lines = _split_lines(before[start:old_end])
        new_lines = _split_lines(after[start:new_end])
        opcodes = difflib.SequenceMatcher(
            None, old_lines, new_lines, autojunk=False
        ).get_opcodes()
        return cls(
            before.count("\n", 0, start), len(old_lines), len(new_lines), opcodes
        )

    def added(self) -> list[LineRange]:
        return [
            (self.first + j1 + 1, self.first + j2)
            for tag, _i1, _i2, j1, j2 in self.opcodes
            if tag in ("insert", "replace")
        ]

    def carry(self, ranges: list[LineRange]) -> list[LineRange]:
        """Map earlier ranges across this hunk; lines it replaced or deleted drop out."""
        out: list[LineRange] = []

        def emit(lo: int, hi: int) -> None:
            if out and out[-1][1] + 1 == lo:
                out[-1] = (out[-1][0], hi)
            else:
                out.append((lo, hi))

        window_lo = self.first + 1
        window_hi = self.first + self.old_count
        delta = self.new_count - self.old_count
        for lo, hi in ranges:
            if lo < window_lo:
                emit(lo, min(hi, window_lo - 1))
            for tag, i1, i2, j1, _j2 in self.opcodes:
                if tag != "equal":
                    continue
                a = max(lo, self.first + i1 + 1)
                b = min(hi, self.first + i2)
                if a <= b:
                    emit(a + j1 - i1, b + j1 - i1)
            if hi > window_hi:
                emit(max(lo, window_hi + 1) + delta, hi + delta)
        return out


def violations_to_reasons(violations: list[Violation]) -> list[FailureReason]:
    """Fold check violations into one reason per class (syntax / existence /
    compile)."""
    by_reason: dict[str, list[Violation]] = {}
    for violation in violations:
        kind = violation[0]
        reason_type = {
            "syntax_error": "syntax_error",
            "compile_error": "compile_error",
        }.get(kind, "existence_violation")
        by_reason.setdefault(reason_type, []).append(violation)
    reasons: list[FailureReason] = []
    for reason_type, entries in by_reason.items():
        if not entries:
            continue
        reasons.append(
            FailureReason(
                reason_type=reason_type,
                detail="; ".join(text for _kind, _line, text in entries[:5]),
                items=[
                    {"kind": kind, "line": line, "text": text}
                    for kind, line, text in entries
                ],
            )
        )
    return reasons


def _noop(
    detail: str, evidence: NoopEvidence, application: OperatorApplication
) -> list[FailureReason]:
    application.noop_evidence = evidence
    return [FailureReason(reason_type="noop_apply", detail=detail)]


def _translate_span_through_edits(
    span: tuple[int, int], edits: Sequence[Edit]
) -> tuple[int, int] | None:
    """Map a span in the initial file across *edits* to current coordinates.

    Returns ``None`` if any edit overlaps or inserts strictly inside *span*.
    """
    start, end = span
    for edit in edits:
        if end <= edit.start:
            continue
        if start >= edit.end:
            delta = len(edit.text) - (edit.end - edit.start)
            start += delta
            end += delta
            continue
        return None
    return start, end


class Executor:
    """Resolve and judge semantic operators against in-memory file content."""

    def __init__(
        self,
        project_path: Path | None = None,
        existence_check: ExistenceCheck | None = None,
        *,
        check_chain: CheckChain | None = None,
        source_commit: str | None = None,
    ) -> None:
        self._project_path = project_path
        self._check_chain = (
            check_chain
            if check_chain is not None
            else build_check_chain(existence_check)
        )
        self._context_resolver = ContextResolver(trace=self._trace)
        self._diagnostics = DiagnosticsReporter(self._context_resolver)
        self._applier = Applier(self._context_resolver, trace=self._trace)
        gumtree_locator = GumTreeLocator(project_path, source_commit)
        self._gumtree_locator = gumtree_locator if gumtree_locator.available else None

    @property
    def project_path(self) -> Path | None:
        return self._project_path

    def _trace(self, message: str, *args: object) -> None:
        log.bind(component="Executor.trace").trace(message, *args)

    def check_operator(
        self,
        file_content: str | None,
        operator: SemanticOperator,
    ) -> GroupApplyResult:
        """Judge one operator — a group of one."""
        return self.check_operator_group(file_content, [operator])

    def check_syntax(
        self, file_path: str, base_content: str, updated_content: str
    ) -> tuple[str, list[Violation]]:
        """Run differential syntax checking between *base_content* and *updated_content*.

        Returns ``(status, violations)`` where *status* is one of
        ``"unsupported"``, ``"unparseable_base"``, ``"error"``, or ``"ok"``.
        """
        if not any(isinstance(c, SyntaxCheck) for c in self._check_chain.checks):
            return "unsupported", []
        check = SyntaxCheck(root=self._project_path)
        if not check.supports(file_path):
            return "unsupported", []
        if (
            base_content.strip()
            and tree_sitter_syntax_error(file_path, base_content) is not None
        ):
            return "unparseable_base", []
        errors = check.violations(
            CheckContext(file_path, base_content, updated_content)
        )
        if errors:
            return "error", errors
        return "ok", []

    def apply_chain(
        self, file_content: str | None, operators: list[SemanticOperator]
    ) -> ChainState:
        """Chain-apply operators to *file_content* and return the running state.

        Pure application — no checks ever run.  The scan never stops at the
        first unresolved operator: a failed or no-op operator leaves the
        running content unchanged for its successors, so the result is the
        exact content the next operator would apply against.  Consumers that
        need the check verdict on top use :meth:`check_operator_group`.
        """
        running = file_content
        ranges: list[list[LineRange]] = []
        applied_edits: list[Edit] = []
        failures: dict[int, list[FailureReason]] = {}
        noop_indices: list[int] = []
        applications: dict[str, OperatorApplication] = {}
        for i, operator in enumerate(operators):
            application = OperatorApplication()
            applications[str(operator.stable_id)] = application
            edits, reasons = self._resolve_apply(
                running,
                operator,
                application=application,
                baseline_content=file_content,
                prior_edits=applied_edits,
            )
            if edits is None:
                if reasons[0].reason_type == "noop_apply":
                    log.debug(
                        "op {} is a no-op: {}",
                        i + 1,
                        operator.file_path,
                        reasons[0].detail,
                    )
                    noop_indices.append(i)
                    application.status = "no_op"
                else:
                    failures[i] = reasons
                ranges.append([])
                continue
            text = "" if running is None else running
            op_ranges: list[LineRange] = []
            for edit in edits:
                updated = edit.apply(text)
                applied_edits.append(edit)
                hunk = _LineHunk.of(text, updated, edit)
                ranges = [hunk.carry(r) for r in ranges]
                op_ranges = sorted(hunk.carry(op_ranges) + hunk.added())
                text = updated
            ranges.append(op_ranges)
            running = None if operator.op_type == "delete_file" else text
            application.status = "applied_to_candidate"
            log.debug(
                "operator {} on {}: location method={}, applied to candidate; group checks not run",
                operator.stable_id,
                operator.file_path,
                application.location_method,
            )
        return ChainState(
            running=running,
            failures=failures,
            noop_indices=noop_indices,
            added_ranges=ranges,
            applications=applications,
        )

    def check_operator_group(
        self,
        file_content: str | None,
        operators: list[SemanticOperator],
    ) -> GroupApplyResult:
        """Chain-apply same-file operators, then check the merged result once.

        *file_content* ``None`` means the file does not exist.  The scan never
        stops at the first unresolved operator: a failed or no-op operator
        leaves the running content unchanged for its successors, so one pass
        surfaces every problem in the group.
        """
        if not operators:
            return GroupApplyResult(
                ok=True,
                final_content=file_content,
                added_ranges=[],
                check_status="not_required",
            )

        chain = self.apply_chain(file_content, operators)
        failures = chain.failures
        if failures:
            log.debug(
                "chain-apply on {}: {} of {} op(s) did not resolve at {} — check not run",
                operators[0].file_path,
                len(failures),
                len(operators),
                sorted(i + 1 for i in failures),
            )
            return GroupApplyResult(
                ok=False,
                final_content=None,
                added_ranges=chain.added_ranges,
                failures=failures,
                noop_indices=chain.noop_indices,
                applications=chain.applications,
            )

        running = chain.running
        if running is None:
            return GroupApplyResult(
                ok=True,
                final_content=None if file_content is None else "",
                added_ranges=chain.added_ranges,
                noop_indices=chain.noop_indices,
                applications=chain.applications,
                check_status="not_required",
            )

        ranges = chain.added_ranges
        violations = self._check_chain.violations(
            CheckContext(
                file_path=operators[0].file_path,
                base_content=file_content or "",
                updated_content=running,
                operators=tuple(operators),
            )
        )
        per_op: dict[int, list[Violation]] = {}
        for violation in violations:
            line = violation[1]
            owner = next(
                (
                    i
                    for i, op_ranges in enumerate(ranges)
                    if any(lo <= line <= hi for lo, hi in op_ranges)
                ),
                -1,
            )
            per_op.setdefault(owner, []).append(violation)

        log.debug(
            "group check {} on {}: {} op(s) applied, {} no-op, {} violation(s)",
            "PASS" if not violations else "FAIL",
            operators[0].file_path,
            len(operators) - len(chain.noop_indices),
            len(chain.noop_indices),
            len(violations),
        )
        return GroupApplyResult(
            ok=not violations,
            final_content=running,
            added_ranges=ranges,
            noop_indices=chain.noop_indices,
            violations=violations,
            per_op_violations=per_op,
            applications=chain.applications,
            check_status="failed" if violations else "passed",
        )

    def _resolve_apply(
        self,
        content: str | None,
        operator: SemanticOperator,
        *,
        application: OperatorApplication,
        baseline_content: str | None = None,
        prior_edits: Sequence[Edit] = (),
    ) -> tuple[list[Edit] | None, list[FailureReason]]:
        """Resolve the operator's edits against *content* (``None`` = absent file); no check.

        Returns ``(edits, [])`` when the operator changes the file — the edits
        apply in order to the running text (``""`` for an absent file) —
        otherwise ``(None, reasons)``, a single ``noop_apply`` reason when the
        operator resolves but changes nothing. ``application`` records the location
        method; the caller records whether the edits were applied.
        """
        op_type = operator.op_type
        if op_type == "delete_file":
            application.location_method = "file_operation"
            if content is None:
                return None, _noop("file already absent", "file_state", application)
            return [Edit(0, len(content), "")], []
        if op_type == "create_file":
            new_code = operator.text.new_code
            if content is None:
                application.location_method = "file_operation"
                return [Edit(0, 0, new_code)], []
            if content == new_code:
                application.location_method = "file_operation"
                return None, _noop(
                    "file already exists with identical content",
                    "file_state",
                    application,
                )
            return None, [
                FailureReason(
                    reason_type="file_exists",
                    detail=f"create_file target already exists with different content: {operator.file_path}",
                    region_content=excerpt_text(content, 10),
                )
            ]
        if content is None:
            return None, [
                FailureReason(
                    reason_type="file_missing",
                    detail=f"target file missing: {operator.file_path}",
                )
            ]

        if op_type == "move":
            resolution = self._applier.resolve_move(content, operator)
            if resolution.deduplicated:
                application.location_method = "context_match"
                return None, _noop(
                    "move payload already present at destination; deduplicated",
                    "text_match",
                    application,
                )
            if resolution.failure == "dest_context":
                return None, [
                    self._diagnostics.check_dest_context_failure(content, operator)
                ]
            if resolution.failure == "dest_inside_origin":
                assert (
                    resolution.origin is not None and resolution.insert_at is not None
                )
                return None, [
                    self._diagnostics.dest_inside_origin_reason(
                        content, resolution.origin, resolution.insert_at
                    )
                ]
            edits = list(resolution.edits)
            if edits:
                application.location_method = "context_match"
        else:
            edit = self._applier.resolve_and_apply(content, operator)
            if edit is not None:
                application.location_method = "context_match"
            if edit is not None and edit.deduplicated:
                return None, _noop(
                    "insert payload already present near the context; deduplicated",
                    "text_match",
                    application,
                )
            if edit is None:
                edit, anchor_noop = self._anchor_fallback(
                    content,
                    operator,
                    application=application,
                    baseline_content=baseline_content,
                    prior_edits=prior_edits,
                )
                if edit is None and anchor_noop is not None:
                    return None, _noop(anchor_noop, "text_match", application)
            edits = [] if edit is None else [edit]

        if not edits:
            reasons = self._diagnostics.collect_failure_reasons(operator, content)
            if not reasons:
                reasons = [
                    FailureReason(
                        reason_type="context_not_found",
                        detail=f"{op_type} could not be applied at the resolved region",
                    )
                ]
            return None, reasons

        updated = content
        for edit in edits:
            updated = edit.apply(updated)
        if updated == content:
            return None, _noop(
                "apply left the file unchanged", "file_state", application
            )
        return edits, []

    def _anchor_fallback(
        self,
        content: str,
        operator: SemanticOperator,
        *,
        application: OperatorApplication,
        baseline_content: str | None = None,
        prior_edits: Sequence[Edit] = (),
    ) -> tuple[Edit | None, str | None]:
        """Structural locate via GumTree node mapping when context matching finds nothing.

        Returns ``(edit, None)`` on success, ``(None, noop_detail)`` when the
        payload is already present at the anchor, ``(None, None)`` when it
        abstains.
        """
        if self._gumtree_locator is None:
            return None, None
        use_baseline = (
            operator.op_type in ("delete", "replace")
            and baseline_content is not None
            and bool(prior_edits)
        )
        locate_target = baseline_content if use_baseline else content
        assert locate_target is not None
        try:
            resolution = self._gumtree_locator.resolve(operator, locate_target)
        except Exception:  # noqa: BLE001 - locate layers must never break apply
            log.debug("gumtree locator errored on {}", operator.file_path)
            return None, None
        if resolution is None:
            return None, None
        if use_baseline:
            if resolution.span is None:
                return None, None
            base_start, base_end = _extend_over_edge_blanks(
                locate_target,
                resolution.span[0],
                resolution.span[1],
                operator.text.old_code,
            )
            translated = _translate_span_through_edits(
                (base_start, base_end), prior_edits
            )
            if translated is None:
                log.debug(
                    "gumtree locator span overlapped prior edit on {}",
                    operator.file_path,
                )
                return None, None
            resolution = AnchorResolution(
                span=translated,
                insert_at=None,
                indent=resolution.indent,
            )
        edit, noop_detail = self._edit_from_resolution(
            content, operator, resolution, extend_blanks=not use_baseline
        )
        if edit is not None or noop_detail is not None:
            application.location_method = "gumtree_mapping"
            log.debug(
                "gumtree locator located {} on {}",
                operator.op_type,
                operator.file_path,
            )
            return edit, noop_detail
        return None, None

    @staticmethod
    def _edit_from_resolution(
        content: str,
        operator: SemanticOperator,
        resolution,
        *,
        extend_blanks: bool = True,
    ) -> tuple[Edit | None, str | None]:
        """Convert one anchor resolution into an edit (or a dedup no-op)."""
        if resolution.span is not None:
            start, end = (
                _extend_over_edge_blanks(
                    content,
                    resolution.span[0],
                    resolution.span[1],
                    operator.text.old_code,
                )
                if extend_blanks
                else resolution.span
            )
            if operator.op_type == "delete":
                log.debug("anchor fallback located delete on {}", operator.file_path)
                return Edit(start, end, ""), None
            text = rebase_to_indent(operator.text.new_code, resolution.indent)
            matched = content[start:end]
            # A span that kept its line terminator takes lines that each end
            # with one; otherwise the terminator left in place ends the last.
            if matched.endswith(("\n", "\r")):
                text = _line_terminated(text)
            log.debug("anchor fallback located replace on {}", operator.file_path)
            return Edit(start, end, text), None
        at = resolution.insert_at
        assert at is not None
        # As with the context pair: the raw pre context says how many blank
        # lines lie between its last text line and the insertion point.
        for _ in range(_trailing_blank_lines(operator.text.pre_context)):
            line_end = content.find("\n", at)
            if line_end == -1 or content[at:line_end].strip():
                break
            at = line_end + 1
        if not operator.text.new_code.strip():
            # A blank-only payload has no text to find; a blank line at the
            # anchor is the one this insert would add.
            if _blank_lines_at(content, at):
                return (
                    None,
                    "insert payload already present at the anchor; deduplicated",
                )
            return Edit(at, at, "\n" * (operator.text.new_code.count("\n") + 1)), None
        if _payload_lines_present(content, at, operator.text.new_code):
            return None, "insert payload already present at the anchor; deduplicated"
        text = _insert_text(
            content,
            at,
            rebase_to_indent(operator.text.new_code, resolution.indent),
        )
        log.debug(
            "anchor fallback located insert on {} (indent {!r})",
            operator.file_path,
            resolution.indent,
        )
        return Edit(at, at, text), None


def _payload_lines_present(
    content: str, at: int, payload: str, locality: int = 2
) -> bool:
    """Whether the payload's stripped non-blank line run already sits at *at*."""
    if not payload.strip():
        return True
    return insert_payload_line_at(content, at, payload, locality=locality) is not None


__all__ = [
    "Executor",
    "GroupApplyResult",
    "violations_to_reasons",
]
