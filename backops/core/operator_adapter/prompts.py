"""Prompts for the group repair agent."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from backops.core.operator_adapter._utils import (
    EXISTENCE_MISMATCH_GUIDANCE,
    UNATTRIBUTED_LINES_NOTE,
    merged_line_quote,
    render_execution_status,
    render_reason_lines,
)
from backops.core.operator_adapter.triage import render_locate_guidance
from backops.core.execution.executor import GroupApplyResult
from backops.core.execution.existence.classify import EXISTENCE_CATEGORIES
from backops.core.models import FailureReason, SemanticOperator
from backops.core.agents.prompts import (
    EVIDENCE_RULE,
    commit_message_block,
    format_fenced_field,
    operator_payload_fields,
    shows_source_hunk,
)
from backops.core.agents.tools import truncate_line
from backops.core.logging import op_id

GROUP_REPAIR_SYSTEM_PROMPT = f"""\
Adapt this file's operators to the target while preserving upstream intent,
unrelated behavior, and already applied changes. {EVIDENCE_RULE}

Inspect failing operators with viewcode, grep, and view_diff; leave
already-applying operators untouched unless a diagnostic points to them. Only
adapt what the upstream patch requests; version differences in surrounding
context are not extra change requirements.

Call finish_task(status="blocked", summary=..., adaptation_findings=...)
promptly when the change cannot be expressed within the existing operators
(for example, edits are needed outside their regions, the target lacks a
symbol or code they depend on, or the operator type/context cannot match the
target). Do not work around missing APIs by rewriting implementations inside
an operator; briefly note the blocked op_index and observed cause in
adaptation_findings.

If edit_operator or checks fail twice on the same operator without resolving
the cause, stop retrying and call finish_task(status="blocked", ...).
"""


def _field(label: str, text: str) -> list[str]:
    return format_fenced_field(f"- {label}:", text)


def _render_operator(index: int, op: SemanticOperator) -> list[str]:
    parts = [
        f"### Operator {index} (id={op_id(op)})",
        f"- op_type: {op.op_type}",
        f"- file_path: {op.file_path}",
    ]
    for label, body in operator_payload_fields(op):
        parts.extend(_field(label, body))
    parts.append("")
    return parts


def _mark_hunk(
    hunk: str, owners: list[tuple[int, SemanticOperator]], *, label: bool
) -> list[str]:
    """Hunk lines, those matching an owner's old_code (``-``) / new_code (``+``) marked ``>>``.

    Payloads compare as ``line[1:].rstrip()`` against the owner's non-blank
    lines; with ``label`` the marker names the owning operator indices.
    """
    payloads = [
        (
            index,
            {ln.rstrip() for ln in op.text.old_code.splitlines() if ln.strip()},
            {ln.rstrip() for ln in op.text.new_code.splitlines() if ln.strip()},
        )
        for index, op in owners
    ]
    rows: list[tuple[str, str]] = []
    for raw in hunk.splitlines():
        payload = raw[1:].rstrip()
        if raw.startswith("-"):
            owned = [str(i) for i, old, _ in payloads if payload in old]
        elif raw.startswith("+"):
            owned = [str(i) for i, _, new in payloads if payload in new]
        else:
            owned = []
        marker = (">>" + ",".join(owned) if label else ">>") if owned else ""
        rows.append((marker, raw))
    width = max(2, *(len(marker) for marker, _ in rows))
    return [f"{marker:<{width}} {truncate_line(raw)}" for marker, raw in rows]


def _render_source_hunks(operators: list[SemanticOperator]) -> list[str]:
    hunks: dict[str, list[int]] = {}
    for i, op in enumerate(operators):
        if shows_source_hunk(op):
            hunks.setdefault(op.source_hunk.strip("\n"), []).append(i)
    if not hunks:
        return []
    grouped = len(operators) > 1
    parts = [
        "## Source Hunks (upstream hunks the operators were extracted from)",
        (
            "Each distinct hunk is shown once. Lines marked ``>>N`` are operator N's "
            "own old_code (``-``) / new_code (``+``) lines; unmarked lines are "
            "context or edits outside these operators."
            if grouped
            else "Lines marked ``>>`` are this operator's own old_code (``-``) / "
            "new_code (``+``) lines; unmarked lines are context or edits split "
            "into other operators."
        ),
        "",
    ]
    for hunk, indices in hunks.items():
        if grouped:
            parts.append(f"Hunk of operator(s) {', '.join(str(i) for i in indices)}:")
        parts.append("```diff")
        parts.extend(
            _mark_hunk(hunk, [(i, operators[i]) for i in indices], label=grouped)
        )
        parts.append("```")
        parts.append("")
    return parts


def _violation_source_lines(
    reason: FailureReason, merged_content: str | None
) -> list[str]:
    """Quote each violation line from the failed merge the line numbers refer to."""
    if merged_content is None or not reason.items:
        return []
    lines = []
    for item in reason.items:
        ln = item.get("line")
        if isinstance(ln, int):
            quote = merged_line_quote(merged_content, ln)
            if quote is not None:
                lines.append(f"    {quote}")
    return lines


def build_group_repair_user_prompt(
    operators: list[SemanticOperator],
    file_content: str | None,
    per_op_reasons: dict[str, list[FailureReason]],
    commit_message: str = "",
    regions: Sequence[tuple[str, int, int]] = (),
    failure_context: str = "",
    reason_category: Callable[[FailureReason], str] | None = None,
    merged_content: str | None = None,
    execution_result: GroupApplyResult | None = None,
) -> str:
    """Build the user prompt for one round of the group repair agent.

    *per_op_reasons* is keyed by operator stable id; ``"-1"`` holds
    group-level (unattributed) violations.  *regions* are ``(label, start,
    end)`` 1-based line ranges to show instead of the file head; ``None``
    *file_content* means the file does not exist.  *failure_context* is the
    structured context block (``context_builder``); *reason_category* labels
    each reason line with its diagnostic category.  *merged_content* is the
    failed merge the check violation line numbers refer to (``None`` when the
    group failed to apply); violation lines are quoted from it. ``execution_result``
    carries observed application and check states; missing records are not inferred
    from the absence of a failure reason.
    """
    parts: list[str] = []
    n = len(operators)
    parts.append(f"## Group Repair ({n} operator{'s' if n != 1 else ''})")
    parts.append("")

    parts.extend(
        commit_message_block(
            commit_message, header="## Source Intent (upstream commit message)"
        )
    )
    parts.extend(_render_source_hunks(operators))

    parts.append("## Operator List")
    parts.append(
        "Each operator's index (0-based) below is the op_index to pass to "
        "edit_operator."
    )
    parts.append("")
    for i, op in enumerate(operators):
        parts.extend(_render_operator(i, op))

    if execution_result is not None:
        parts.append(
            render_execution_status(
                operators, execution_result.applications, execution_result.check_status
            )
        )
        parts.append("")

    failed_ops = {k: v for k, v in per_op_reasons.items() if k != "-1" and v}
    group_level = per_op_reasons.get("-1", [])
    if failed_ops or group_level:
        parts.append("## Group Check Result")
        parts.append("")

        def reason_line(reason: FailureReason) -> str:
            label = (
                f"{reason_category(reason)} | {reason.reason_type}"
                if reason_category
                else reason.reason_type
            )
            return f"- [{label}] {reason.detail}"

        id_to_idx = {str(op.stable_id): i for i, op in enumerate(operators)}
        for key, reasons in failed_ops.items():
            idx = id_to_idx.get(key)
            label = f"{idx} (id={op_id(operators[idx])})" if idx is not None else key
            parts.append(f"### Operator {label}")
            for reason in reasons:
                parts.append(reason_line(reason))
                parts.extend(f"  {line}" for line in render_reason_lines(reason))
                parts.extend(_violation_source_lines(reason, merged_content))
            parts.append("")
        if group_level:
            parts.append("### group-level (unattributed) violations")
            for reason in group_level:
                parts.append(reason_line(reason))
                parts.extend(f"  {line}" for line in render_reason_lines(reason))
                parts.extend(_violation_source_lines(reason, merged_content))
            parts.append(f"  {UNATTRIBUTED_LINES_NOTE}")
            if any(
                item.get("kind") in EXISTENCE_CATEGORIES
                for reason in group_level
                for item in reason.items
            ):
                parts.append(f"  {EXISTENCE_MISMATCH_GUIDANCE}")
            parts.append("")
    if failure_context.strip():
        parts.append(failure_context.strip())
        parts.append("")

    locate_guidance = render_locate_guidance(operators, per_op_reasons, file_content)
    if locate_guidance:
        parts.append(locate_guidance)
        parts.append("")

    if file_content is None:
        parts.append("## Target File")
        parts.append("  (the file does not exist in the target tree)")
    else:
        lines = file_content.splitlines()
        shown = [
            (label, start, end)
            for label, start, end in regions
            if start > 0 and end > 0
        ]
        if shown:
            for label, start, end in shown:
                title = (
                    f"## Target File Region — {label}"
                    if label
                    else "## Target File Region"
                )
                parts.append(f"{title} (lines {start}-{end})")
                for i in range(max(0, start - 1), min(len(lines), end)):
                    parts.append(f"  {i + 1:4d}: {truncate_line(lines[i])}")
                parts.append("")
        else:
            parts.append("## Target File (first 60 lines)")
            for i, line in enumerate(lines[:60], 1):
                parts.append(f"  {i:4d}: {truncate_line(line)}")
    parts.append("")

    return "\n".join(parts)


_COLLAPSIBLE_HEADERS: tuple[str, ...] = (
    "## Source Intent",
    "## Source Hunks",
    "## Target File",
)


def collapse_prompt_for_log(prompt: str) -> str:
    """Echo copy of a repair prompt with round-invariant section bodies elided."""
    out: list[str] = []
    skipping = False
    omitted = 0
    for line in prompt.splitlines():
        if skipping and not line.startswith("## "):
            omitted += len(line)
            continue
        if skipping:
            out.append(f"[{omitted} chars omitted]")
            skipping, omitted = False, 0
        out.append(line)
        if line.startswith(_COLLAPSIBLE_HEADERS):
            skipping = True
    if skipping:
        out.append(f"[{omitted} chars omitted]")
    return "\n".join(out)


__all__ = [
    "GROUP_REPAIR_SYSTEM_PROMPT",
    "build_group_repair_user_prompt",
    "collapse_prompt_for_log",
]
