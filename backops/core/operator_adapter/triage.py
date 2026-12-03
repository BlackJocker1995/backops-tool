"""Deterministic locate-failure guidance for the repair agent.

For each operator that failed with a location-class reason, classify the
failure from the target content itself and deliver concrete candidate regions:

* ``context_repoint`` — the payload (or, for inserts, one context side) is
  present in the target; only the context lines are stale.  Candidates are
  the payload's occurrence regions with surrounding target lines.
* ``payload_rewrite`` — the payload is absent from the target; the change
  must be rewritten for the target's version of the code.

The candidate list is never empty: when no in-file region exists, the file
boundaries are delivered as structural candidates (append at end / insert
at top).  This is the measured failure mode behind multi-round blind
retries: a repair request without an actionable candidate invites the model
to surrender (both context sides emptied), which can never resolve.
"""

from __future__ import annotations

from backops.core.execution.match_normalization import run_occurrences, stripped_lines
from backops.core.models import FailureReason, SemanticOperator

#: Reason types that mean "the operator could not be positioned".
LOCATION_REASON_TYPES = frozenset(
    {
        "context_not_found",
        "context_mismatch",
        "context_ambiguous",
        "old_code_mismatch",
        "old_code_ast_mismatch",
        "delete_target_absent",
        "dest_context_not_found",
        "dest_inside_origin",
    }
)

_MAX_REGIONS = 3
_REGION_WINDOW = 6


def classify_locate_failure(op: SemanticOperator, target: str) -> str | None:
    """``context_repoint`` / ``payload_rewrite`` for locate failures; ``None`` otherwise."""
    if op.op_type in ("create_file", "delete_file", "move"):
        return None
    target_stripped = stripped_lines(target.splitlines())
    if op.op_type == "insert":
        sides = [
            stripped_lines(op.text.pre_context.splitlines()),
            stripped_lines(op.text.post_context.splitlines()),
        ]
        if any(run_occurrences(side, target_stripped) for side in sides):
            return "context_repoint"
        return "payload_rewrite"
    old = stripped_lines(op.text.old_code.splitlines())
    if not any(old):
        return None
    return (
        "context_repoint"
        if run_occurrences(old, target_stripped)
        else "payload_rewrite"
    )


def candidate_regions(
    op: SemanticOperator, target: str, *, max_regions: int = _MAX_REGIONS
) -> list[str]:
    """Rendered candidate regions; file boundaries when no in-file region exists."""
    lines = target.splitlines()
    stripped = stripped_lines(lines)
    rendered: list[str] = []

    def add_region(header: str, start: int, run_len: int) -> None:
        lo = max(0, start - _REGION_WINDOW)
        hi = min(len(lines), start + run_len + _REGION_WINDOW)
        body = "\n".join(f"  {i + 1:5d} | {lines[i]}" for i in range(lo, hi))
        rendered.append(f"{header}:\n{body}")

    if op.op_type == "insert":
        for side_name, run in (
            ("pre_context", stripped_lines(op.text.pre_context.splitlines())),
            ("post_context", stripped_lines(op.text.post_context.splitlines())),
        ):
            for start in run_occurrences(run, stripped)[:max_regions]:
                add_region(
                    f"{side_name} occurrence at lines {start + 1}-{start + len(run)}",
                    start,
                    len(run),
                )
    else:
        old = stripped_lines(op.text.old_code.splitlines())
        for start in run_occurrences(old, stripped)[:max_regions]:
            add_region(
                f"old_code occurrence at lines {start + 1}-{start + len(old)}",
                start,
                len(old),
            )

    rendered = rendered[: _MAX_REGIONS * 2]
    if rendered:
        return rendered
    # No in-file region: deliver the structural candidates, never an empty list.
    return [
        f"FILE_EOF — append at the end of the file (target has {len(lines)} line(s)); "
        "set post_context to the file's final line(s) after inspecting them",
        "FILE_TOP — insert before the first line; set pre_context to the file's "
        "first line(s) after inspecting them",
    ]


_CLASS_INSTRUCTIONS = {
    "context_repoint": (
        "The payload is positionable in the target (regions below); only the "
        "context lines are stale. Re-point pre_context/post_context to non-empty "
        "lines copied verbatim from a region below."
    ),
    "payload_rewrite": (
        "The code this operator's old_code describes does not exist in the "
        "target in this form. Rewrite old_code as exact contiguous target "
        "lines (the code that should receive the change) and new_code as the "
        "equivalent change for the target's version, preserving upstream intent."
    ),
}


def render_locate_guidance(
    operators: list[SemanticOperator],
    per_op_reasons: dict[str, list[FailureReason]],
    file_content: str | None,
) -> str:
    """Prompt section: per-operator locate classification and candidate regions."""
    if file_content is None:
        return ""
    id_to_index = {str(op.stable_id): i for i, op in enumerate(operators)}
    sections: list[str] = []
    for key, reasons in per_op_reasons.items():
        if key == "-1" or not reasons:
            continue
        if not any(r.reason_type in LOCATION_REASON_TYPES for r in reasons):
            continue
        index = id_to_index.get(key)
        if index is None:
            continue
        op = operators[index]
        verdict = classify_locate_failure(op, file_content)
        if verdict is None:
            continue
        parts = [
            f"### Operator {index} ({op.op_type}) — {verdict}",
            _CLASS_INSTRUCTIONS[verdict],
            "Candidate regions (verbatim target lines, 1-based):",
        ]
        parts.extend(candidate_regions(op, file_content))
        sections.append("\n".join(parts))
    if not sections:
        return ""
    return (
        "## Locate Guidance (deterministic, computed from the target)\n\n"
        + "\n\n".join(sections)
    )


__all__ = [
    "LOCATION_REASON_TYPES",
    "candidate_regions",
    "classify_locate_failure",
    "render_locate_guidance",
]
