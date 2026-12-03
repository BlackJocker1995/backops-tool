"""Rendering helpers shared by the repair prompt and the repair toolkit."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from backops.core.models import (
    FailureReason,
    MoveOperator,
    SemanticOperator,
)
from backops.core.agents.tools import truncate_line
from backops.core.execution.executor import GroupCheckStatus, OperatorApplication
from backops.core.logging import op_id

_CHECK_HEADERS = {
    "existence_violation": "references the target tree does not have (post-apply):",
    "syntax_error": "syntax errors (post-apply):",
}

_REASON_HINTS = {
    "dest_context_not_found": (
        "the move's destination context do not resolve — update dest_pre_context "
        "and dest_post_context with edit_operator."
    ),
    "dest_inside_origin": (
        "the move's destination lies inside its origin region — choose "
        "dest_pre/dest_post context outside the block being moved."
    ),
    "file_exists": (
        "create_file targets a file that already exists with different content; "
        "no repair tool can overwrite or convert it into edits."
    ),
    "file_missing": (
        "the operator needs a file that does not exist in the target; no repair "
        "tool can create it."
    ),
}


def render_reason_lines(reason: FailureReason) -> list[str]:
    """Structured detail lines for one failure reason."""
    lines: list[str] = []
    header = _CHECK_HEADERS.get(reason.reason_type)
    if header is not None:
        lines.append(f"  {header}")
        for item in reason.items:
            lines.append(
                f"    line {item.get('line')}: [{item.get('kind')}] {item.get('text', '?')}"
            )
        return lines
    hint = _REASON_HINTS.get(reason.reason_type)
    if hint is not None:
        lines.append(f"  hint: {hint}")
    if reason.ast_diff_tokens:
        lines.append(f"  AST diff tokens: {reason.ast_diff_tokens}")
    if reason.region_content:
        lines.append("  region content:")
        lines.extend(
            f"  {truncate_line(ln)}" for ln in reason.region_content.splitlines()
        )
    return lines


# Guidance text restated by both the toolkit's finish_task failure output and
# the group-repair user prompt; one source of truth so wording cannot drift.
UNATTRIBUTED_LINES_NOTE = (
    "the line(s) above are not inside any operator's added "
    "lines — no operator payload edits them directly"
)
EXISTENCE_MISMATCH_GUIDANCE = (
    "inspect the target definition and imports first. Within "
    "an existing edit region, an operator's new_code may give the name a "
    "definition or use a verified equivalent target reference. "
    "If the required fix is outside those regions, report blocked; "
    "do not change behavior merely to clear this diagnostic."
)


def merged_line_quote(merged_content: str | None, line_number: int) -> str | None:
    """The merged line a check-violation line number refers to, or None.

    Renders ``line N reads: <text>`` from the failed merge the violation
    line numbers are counted against.
    """
    if merged_content is None:
        return None
    lines = merged_content.splitlines()
    if not 1 <= line_number <= len(lines):
        return None
    return f"line {line_number} reads: {lines[line_number - 1].rstrip()}"


def _context_region(
    pre_context: str, post_context: str, file_content: str
) -> tuple[int, int]:
    pre_lines = pre_context.strip().splitlines()
    post_lines = post_context.strip().splitlines()
    if not pre_lines or not post_lines:
        return 0, 0
    lines = file_content.splitlines()
    pre_line = next(
        (i + 1 for i, line in enumerate(lines) if pre_lines[0].strip() in line), 0
    )
    if pre_line == 0:
        return 0, 0
    post_line = next(
        (
            i + 1
            for i in range(pre_line, len(lines))
            if post_lines[-1].strip() in lines[i]
        ),
        0,
    )
    if post_line == 0:
        return 0, 0
    return pre_line, post_line


def compute_bounded_region(
    operator: SemanticOperator,
    file_content: str,
    *,
    destination: bool = False,
) -> tuple[int, int]:
    """1-based (start, end) lines between the operator's context, or (0, 0).

    ``destination=True`` uses a move's dest context; other operators then have
    no region.

    This is the repair prompt's display-only region hint, deliberately kept
    separate from ``ContextResolver.locate_bounded_region`` (the applier's
    exact resolution): it matches single context lines as substrings, so a
    region still shows when whitespace drift would fail exact matching.
    """
    if destination:
        if not isinstance(operator, MoveOperator):
            return 0, 0
        return _context_region(
            operator.dest_pre_context, operator.dest_post_context, file_content
        )
    return _context_region(
        operator.text.pre_context, operator.text.post_context, file_content
    )


def coverage_regressions(
    original_ops: Sequence[SemanticOperator],
    updated_ops: Sequence[SemanticOperator],
    noop_indices: Sequence[int],
) -> list[str]:
    """Edited operators that became no-ops while their extracted form added content.

    An unedited no-op is a legitimate vacuous hunk on this target
    (``skipped_noop``, never a failure).  An operator the repair agent EDITED
    into a no-op silently deletes a file_list hunk — the coverage check only
    sees file-level change, so this check reports edited no-ops per operator.
    """
    out: list[str] = []
    for i in noop_indices:
        if i >= len(original_ops) or i >= len(updated_ops):
            continue
        orig, cur = original_ops[i], updated_ops[i]
        if orig == cur:
            continue  # unedited: the upstream hunk is vacuous on this target
        extracted = (orig.text.new_code or "").strip()
        if not extracted:
            continue  # the extracted form carried no added content either
        out.append(
            f"operator #{i} (id={orig.stable_id}): your edits left it a no-op "
            f"while its extracted form added {len(orig.text.new_code.splitlines())} "
            f"line(s) — a file_list hunk disappears from the patch"
        )
    return out


def render_execution_status(
    operators: Sequence[SemanticOperator],
    applications: Mapping[str, OperatorApplication],
    check_status: GroupCheckStatus,
) -> str:
    """Use stable IDs so filtering no-ops cannot attach another op's result."""
    checks = {
        "not_run": "not run; the candidate has not passed group validation",
        "not_required": "not required (empty group or absent resulting file)",
        "passed": "passed the configured static checks",
        "failed": "failed; the candidate has not passed group validation",
    }
    locations = {
        "context_match": "context match (exact text)",
        "gumtree_mapping": "GumTree AST mapping",
        "file_operation": "file operation (no text location required)",
        None: "none recorded",
    }
    states = {
        "not_applied": "not applied to candidate",
        "applied_to_candidate": "applied to candidate",
        "no_op": "no-op; candidate unchanged",
    }
    lines = [
        "## Execution Status",
        f"Group static checks: {checks[check_status]}.",
        "Location and candidate application are not individual validation verdicts. "
        "The candidate remains uncommitted until the group is accepted.",
    ]
    for index, operator in enumerate(operators):
        record = applications.get(str(operator.stable_id))
        label = f"Operator {index} (id={op_id(operator)})"
        if record is None:
            lines.append(f"- {label}: execution status not recorded.")
        else:
            lines.append(
                f"- {label}: location method: {locations[record.location_method]}; "
                f"{states[record.status]}."
            )
    return "\n".join(lines)


__all__ = [
    "EXISTENCE_MISMATCH_GUIDANCE",
    "UNATTRIBUTED_LINES_NOTE",
    "compute_bounded_region",
    "coverage_regressions",
    "merged_line_quote",
    "render_reason_lines",
    "render_execution_status",
]
