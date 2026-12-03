"""Pre-repair routing: bypass OperatorAdapter when action space is incompatible.

Bypasses OperatorAdapter directly to FileAdapter when any of the following hold:
- the group has an unattributed CheckChain failure (``"-1"`` in
  ``per_op_reasons``, i.e. ``existence_violation``, ``syntax_error`` or
  ``compile_error`` outside every operator's edited lines), which requires
  edits outside operator fields;
- any failing operator in ``per_op_reasons`` cannot be deterministically
  located in ``file_content`` (neither applied with only CheckChain failures,
  nor bracketed with ``region_content``, nor ``context_repoint`` with an
  in-file verbatim target/context match); or
- when ``per_op_reasons`` is absent, every operator's edit target has no
  presence in the target file.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import re
from dataclasses import dataclass

from loguru import logger

from backops.core.execution.signatures import defined_names
from backops.core.languages import profile_for_path
from backops.core.models import FailureReason, SemanticOperator
from backops.core.operator_adapter.triage import (
    LOCATION_REASON_TYPES,
    classify_locate_failure,
)

log = logger.bind(component="RepairRouting")

_TOKEN_RE = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*")
_CHECK_CHAIN_REASON_TYPES = frozenset(
    {"existence_violation", "syntax_error", "compile_error"}
)


def _carries_identity(line: str, keywords: frozenset[str]) -> bool:
    """Whether a source line carries an identifier or literal.

    Comment lines and lines whose only tokens are keywords of the operator's
    language (``return``, ``try:``, ``do``, ``}``) carry no identity — the
    keyword list is the language profile's reference keyword set.  A file
    whose language is unknown gets an empty keyword set, so every identifier
    token counts — the stricter direction for the checks below.
    """
    stripped = line.strip()
    if not stripped or stripped.startswith(("#", "//", "*")):
        return False
    if any(c.isdigit() for c in stripped) or any(q in stripped for q in "'\"`"):
        return True  # a numeric or string literal
    return any(token not in keywords for token in _TOKEN_RE.findall(stripped))


@dataclass(frozen=True)
class RepairRoutingDecision:
    """Routing decision for one operator group, made before the OperatorAdapter runs."""

    bypass: bool
    reason: str = ""


def _substantive_lines_absent(
    file_path: str,
    text: str,
    content: str,
) -> bool:
    """True when at least one identity-carrying line exists and none appear in ``content``."""
    profile = profile_for_path(file_path)
    keywords = profile.keywords if profile is not None else frozenset()
    target_lines = {line.strip() for line in content.splitlines() if line.strip()}
    substantive = [
        line for line in text.splitlines() if _carries_identity(line, keywords)
    ]
    return bool(substantive) and all(
        line.strip() not in target_lines for line in substantive
    )


def _insert_context_absent(op: SemanticOperator, content: str) -> bool:
    """True when an insert operator's context anchors are absent from ``content``."""
    sides = [
        side
        for side in (op.text.pre_context.strip(), op.text.post_context.strip())
        if side
    ]
    if not sides or any(side in content for side in sides):
        return False

    combined = "\n".join(sides)
    ctx_defs = defined_names(op.file_path, combined)
    if ctx_defs and any(
        re.search(
            rf"(?<![A-Za-z0-9_$]){re.escape(name)}(?![A-Za-z0-9_$])",
            content,
        )
        is not None
        for name in ctx_defs
    ):
        return False

    return _substantive_lines_absent(op.file_path, combined, content)


def _edit_target_absent(op: SemanticOperator, content: str) -> bool:
    """True when an operator's edit target has no presence in this file.

    For replace/delete, its pre-context is absent AND every name old_code
    defines AND every identity-carrying line of old_code appears nowhere in
    the file. For insert, both declared context sides are absent, none of
    their defined symbols appear in the file, and all identity-carrying
    context lines are absent.
    """
    if op.op_type == "insert":
        return _insert_context_absent(op, content)
    if op.op_type not in ("replace", "delete"):
        return False

    old_text = op.text.old_code.strip()
    if not old_text:
        return False

    pre_clean = op.text.pre_context.strip()
    pre_absent = (pre_clean not in content) if pre_clean else True
    if not pre_absent:
        return False

    # Check 1: If old_code defines a local variable/function, is it completely absent?
    old_defs = defined_names(op.file_path, op.text.old_code)
    if old_defs and all(content.count(name) == 0 for name in old_defs):
        return True

    # Check 2: Identity-carrying lines (no comments, no keyword-only lines)
    # appear nowhere in the file.
    return _substantive_lines_absent(op.file_path, old_text, content)


def _check_chain_failure_types(
    per_op_reasons: Mapping[str, Sequence[FailureReason]],
) -> list[str]:
    """Sorted distinct CheckChain reason types outside every operator (``"-1"``)."""
    return sorted(
        {
            reason.reason_type
            for reason in per_op_reasons.get("-1", ())
            if reason.reason_type in _CHECK_CHAIN_REASON_TYPES
        }
    )


def _failing_operator_located(
    op: SemanticOperator,
    reasons: Sequence[FailureReason],
    file_content: str,
) -> bool:
    """Whether a failing operator has a deterministic target location in ``file_content``."""
    active_reasons = [r for r in reasons if r.detail != "executor stage disabled"]
    if not active_reasons:
        return True
    if not any(r.reason_type in LOCATION_REASON_TYPES for r in active_reasons):
        return True
    if any(r.region_content for r in active_reasons):
        return True
    return classify_locate_failure(op, file_content) == "context_repoint"


def _unlocated_failing_indices(
    operators: Sequence[SemanticOperator],
    file_content: str,
    per_op_reasons: Mapping[str, Sequence[FailureReason]],
) -> list[int]:
    """Zero-based indices of failing operators without a deterministic target location."""
    unlocated: list[int] = []
    for idx, op in enumerate(operators):
        reasons = per_op_reasons.get(str(op.stable_id), ())
        if not reasons:
            continue
        if not _failing_operator_located(op, reasons, file_content):
            unlocated.append(idx)
    return unlocated


def should_bypass_operator_adapter(
    operators: list[SemanticOperator],
    file_content: str | None,
    per_op_reasons: Mapping[str, Sequence[FailureReason]] | None = None,
) -> RepairRoutingDecision:
    """Bypass OperatorAdapter to FileAdapter on unattributed CheckChain failures or unlocated targets."""
    if not operators:
        return RepairRoutingDecision(bypass=False)

    if per_op_reasons:
        check_types = _check_chain_failure_types(per_op_reasons)
        if check_types:
            reason = (
                f"unattributed check-chain failure ({', '.join(check_types)}): "
                "violation lies outside every operator's edited lines"
            )
            log.info("routing bypass: {}", reason)
            return RepairRoutingDecision(bypass=True, reason=reason)

    if not file_content:
        return RepairRoutingDecision(bypass=False)

    if per_op_reasons:
        unlocated = _unlocated_failing_indices(operators, file_content, per_op_reasons)
        if unlocated:
            labels = ", ".join(f"#{idx}" for idx in unlocated)
            reason = (
                f"unlocated failing operator(s) ({labels}): no deterministic "
                "target region or verbatim context/payload match"
            )
            log.info("routing bypass: {}", reason)
            return RepairRoutingDecision(bypass=True, reason=reason)

    if all(_edit_target_absent(op, file_content) for op in operators):
        reason = (
            "edit target absent: every operator's target or context has no "
            "presence in this file (context, defined names, and "
            "identity-carrying lines all absent)"
        )
        log.info("routing bypass: {}", reason)
        return RepairRoutingDecision(bypass=True, reason=reason)

    return RepairRoutingDecision(bypass=False)


__all__ = [
    "RepairRoutingDecision",
    "should_bypass_operator_adapter",
]
