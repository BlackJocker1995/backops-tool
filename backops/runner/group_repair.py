"""Per-file-group execution, repair, and FileAdapter fallback for the Backops pipeline.

Every function here is a moved ``BackopsPipeline`` method body; the class keeps
thin delegates so call sites and tests are unchanged. Dependencies are passed
as explicit parameters; run state is mutated through ``RunState``.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import re
import subprocess

from loguru import logger

from backops.core.execution.checks import CheckChain
from backops.core.execution.existence import ExistenceCheck, ProjectOverlay
from backops.core.execution.executor import (
    Executor,
    GroupApplyResult,
    OperatorApplication,
    Violation,
    violations_to_reasons,
)
from backops.core.execution.repair_routing import (
    should_bypass_operator_adapter,
)
from backops.core.file_adapter.agent import FileAdapter
from backops.core.locator.file_remapper import FilePathRemapper
from backops.core.logging import SNIPPET_WIDTH, op_id, trunc
from backops.core.models import (
    CodeSnapshot,
    FailureReason,
    FileAdapterContext,
    FileAdapterResult,
    OperatorAdapterResult,
    NoopEvidence,
    NoopRecord,
    NoopSource,
    SemanticOperator,
)
from backops.core.operator_adapter.agent import OperatorAdapter
from backops.core.operator_adapter.context_builder import build_failure_context
from backops.core.operator_extraction.diff_parser import PatchStructureError
from backops.core.operator_extraction.file_list import (
    PatchFileEntry,
    PatchFileList,
)
from backops.runner.run_state import (
    GroupTelemetry,
    NoopFileRemapper,
    RunState,
    StageConfig,
)
from backops.runner.stage_spans import extend_stage_spans

log = logger.bind(component="Pipeline")
log_stage = logger.bind(component="Pipeline.OperatorAdapter")
log_file_adapter = logger.bind(component="Pipeline.FileAdapter")


@dataclass
class GroupExecutionOutcome:
    """What ``execute_group`` hands to repair when the deterministic path fails."""

    file_path: str
    file_content: str | None
    remaining: list[SemanticOperator]
    per_op_reasons: dict[str, list[FailureReason]]
    merged_content: str | None
    execution_result: GroupApplyResult | None


def group_failure_reasons(
    result, group_ops: list[SemanticOperator]
) -> dict[str, list[FailureReason]]:
    """Per-operator reasons keyed by stable id; ``"-1"`` for group-level violations."""
    reasons: dict[str, list[FailureReason]] = {}
    for idx, op_reasons in result.failures.items():
        reasons[str(group_ops[idx].stable_id)] = list(op_reasons)
    for owner, violations in result.per_op_violations.items():
        key = "-1" if owner < 0 else str(group_ops[owner].stable_id)
        reasons.setdefault(key, []).extend(violations_to_reasons(violations))
    return reasons


def skip_reason_texts(
    operators: list[SemanticOperator],
    per_op_reasons: dict[str, list[FailureReason]],
    routing_reason: str = "",
) -> dict[str, str]:
    def fmt(reasons: list[FailureReason]) -> str:
        return "; ".join(f"[{r.reason_type}] {r.detail}" for r in reasons)

    group_level = fmt(per_op_reasons.get("-1", []))
    texts: dict[str, str] = {}
    for op in operators:
        text = fmt(per_op_reasons.get(str(op.stable_id), []))
        if group_level:
            label = f"group-level (unattributed): {group_level}"
            text = f"{text}; {label}" if text else label
        if routing_reason:
            text = (
                f"routing bypass: {routing_reason}; {text}"
                if text
                else f"routing bypass: {routing_reason}"
            )
        texts[str(op.stable_id)] = text or "group check failure"
    return texts


def executor_noop_evidence(
    applications: Mapping[str, OperatorApplication],
) -> dict[str, NoopEvidence]:
    """Operator id -> evidence for every application the Executor judged a no-op."""
    evidence: dict[str, NoopEvidence] = {}
    for key, app in applications.items():
        if app.status == "no_op":
            assert app.noop_evidence is not None
            evidence[key] = app.noop_evidence
    return evidence


def mark_skipped_noop(
    state: RunState,
    operators: Sequence[SemanticOperator],
    noop_indices: Collection[int],
    *,
    source: NoopSource,
    evidence: Mapping[str, NoopEvidence],
    detail: str = "",
) -> None:
    """Set ``skipped_noop`` and store the claim behind it for each operator."""
    for i in noop_indices:
        op = operators[i]
        key = str(op.stable_id)
        state.resolving_stage_map[key] = "skipped_noop"
        state.noop_records[key] = NoopRecord(
            operator_id=key,
            file_path=op.file_path,
            source=source,
            evidence=evidence[key],
            detail=detail,
        )


def commit_group_result(
    *,
    state: RunState,
    file_path: str,
    operators: list[SemanticOperator],
    final_content: str | None,
    noop_indices: Collection[int],
    noop_evidence: Mapping[str, NoopEvidence],
    stage: str,
) -> None:
    """Record one verified group result into the run state.

    ``final_content``/``noop_indices`` come from a result the check chain
    already accepted. This is the single commit step shared by the
    deterministic path and the operator-adapter adoption path: fork the
    snapshot, take stage spans, and record noops as ``skipped_noop`` and the
    rest as applied under ``stage``.
    """
    snapshot = state.current_snapshot.fork()
    snapshot.files[file_path] = final_content or ""
    noop_ids = {str(operators[i].stable_id) for i in noop_indices}
    extend_stage_spans(
        state.stage_spans,
        stage,
        base_files=state.base_snapshot.files,
        before_files=state.current_snapshot.files,
        after_files=snapshot.files,
        paths=[file_path],
    )
    for op in operators:
        key = str(op.stable_id)
        if key in noop_ids:
            continue
        state.applied_ops.append(op)
        state.resolving_stage_map[key] = stage
    mark_skipped_noop(
        state, operators, noop_indices, source="executor", evidence=noop_evidence
    )
    state.current_snapshot = snapshot


def execute_group(
    group_ops: list[SemanticOperator],
    *,
    state: RunState,
    executor: Executor | None,
    stages: StageConfig,
    project_path: Path,
) -> GroupExecutionOutcome | None:
    """Chain-apply one file's operators and check once.

    ``None`` means the group is finished (every operator no-op'd, or the group
    check passed and the result was committed); otherwise the outcome goes to
    ``repair_group``.
    """
    file_path = group_ops[0].file_path
    # None = absent; the overlay was just written, so disk reflects the snapshot.
    file_content = state.current_snapshot.files.get(file_path) or None
    if file_content is None and (project_path / file_path).exists():
        file_content = ""
    log.debug("------Process File: {}------ | operators={}", file_path, len(group_ops))

    if not stages.executor:
        per_op_reasons: dict[str, list[FailureReason]] = {
            str(op.stable_id): [
                FailureReason(
                    reason_type="context_not_found",
                    detail="executor stage disabled",
                )
            ]
            for op in group_ops
        }
        return GroupExecutionOutcome(
            file_path=file_path,
            file_content=file_content,
            remaining=list(group_ops),
            per_op_reasons=per_op_reasons,
            merged_content=None,
            execution_result=None,
        )

    assert executor is not None
    result = executor.check_operator_group(file_content, group_ops)
    noop_indices = set(result.noop_indices)
    noop_evidence = executor_noop_evidence(result.applications)
    mark_skipped_noop(
        state,
        group_ops,
        noop_indices,
        source="executor",
        evidence=noop_evidence,
    )
    for i in sorted(noop_indices):
        log.debug("no-op operator {} on {}", op_id(group_ops[i]), file_path)
    remaining = [op for i, op in enumerate(group_ops) if i not in noop_indices]
    if not remaining:
        return None
    if result.ok:
        commit_group_result(
            state=state,
            file_path=file_path,
            operators=group_ops,
            final_content=result.final_content,
            noop_indices=noop_indices,
            noop_evidence=noop_evidence,
            stage="deterministic_execution",
        )
        log.debug("group check passed on {} ({} op(s))", file_path, len(remaining))
        return None
    per_op_reasons = group_failure_reasons(result, group_ops)
    # None when the group failed to apply (the check never ran).
    merged_content = result.final_content
    return GroupExecutionOutcome(
        file_path=file_path,
        file_content=file_content,
        remaining=remaining,
        per_op_reasons=per_op_reasons,
        merged_content=merged_content,
        execution_result=result,
    )


def repair_group(
    operators: list[SemanticOperator],
    *,
    per_op_reasons: dict[str, list[FailureReason]],
    file_path: str,
    file_content: str | None,
    state: RunState,
    stages: StageConfig,
    operator_adapter: OperatorAdapter,
    executor: Executor | None,
    file_adapter: FileAdapter,
    existence_check: ExistenceCheck | None,
    project_path: Path,
    resolved_patch: str,
    source_commit: str | None,
    commit_message: str,
    merged_content: str | None = None,
    execution_result: GroupApplyResult | None = None,
    check_chain: CheckChain | None = None,
    overlay: ProjectOverlay | None = None,
    failure_context: str = "",
) -> bool:
    """One OperatorAdapter round re-judged by the group check, then whole-file FileAdapter."""
    routing = should_bypass_operator_adapter(
        operators, file_content, per_op_reasons=per_op_reasons
    )
    repair_result: OperatorAdapterResult | None = None
    if routing.bypass:
        log.info(
            "group routing bypassed OperatorAdapter on {} -> straight to FileAdapter: {}",
            file_path,
            routing.reason,
        )
    elif not stages.operator_adapter:
        log.debug("operator_adapter disabled — {} goes to FileAdapter", file_path)
    else:
        committed, repair_result = _operator_adapter_phase(
            operators,
            per_op_reasons=per_op_reasons,
            file_path=file_path,
            file_content=file_content,
            merged_content=merged_content,
            execution_result=execution_result,
            state=state,
            operator_adapter=operator_adapter,
            executor=executor,
            resolved_patch=resolved_patch,
            source_commit=source_commit,
            commit_message=commit_message,
        )
        if committed:
            return True

    if not stages.file_adapter:
        return False

    handoff = _commit_passing_subset_before_escalation(
        operators,
        repair_result=repair_result,
        execution_result=execution_result,
        per_op_reasons=per_op_reasons,
        file_path=file_path,
        file_content=file_content,
        state=state,
        executor=executor,
        stages=stages,
        overlay=overlay,
    )
    return _file_adapter_fallback(
        handoff.residual_ops if handoff is not None else operators,
        per_op_reasons=handoff.per_op_reasons
        if handoff is not None
        else per_op_reasons,
        file_path=file_path,
        file_content=handoff.current_content if handoff is not None else file_content,
        state=state,
        repair_result=handoff.residual_repair_result
        if handoff is not None
        else repair_result,
        execution_result=execution_result,
        executor=executor,
        routing_reason=routing.reason if routing.bypass else "",
        file_adapter=file_adapter,
        existence_check=existence_check,
        check_chain=check_chain,
        project_path=project_path,
        resolved_patch=resolved_patch,
        source_commit=source_commit,
        commit_message=commit_message,
        operator_statuses=handoff.operator_statuses if handoff is not None else None,
        adaptation_findings=handoff.adaptation_findings
        if handoff is not None
        else None,
        partial_repair_committed=(
            handoff.partial_repair_committed if handoff is not None else False
        ),
        prior_subset_committed=handoff is not None,
        failure_context=failure_context,
    )


def _operator_adapter_phase(
    operators: list[SemanticOperator],
    *,
    per_op_reasons: dict[str, list[FailureReason]],
    file_path: str,
    file_content: str | None,
    merged_content: str | None,
    execution_result: GroupApplyResult | None,
    state: RunState,
    operator_adapter: OperatorAdapter,
    executor: Executor | None,
    resolved_patch: str,
    source_commit: str | None,
    commit_message: str,
) -> tuple[bool, OperatorAdapterResult | None]:
    """Run one OperatorAdapter repair round and re-judge it with the group check.

    Returns ``(committed, repair_result)``; ``committed`` means the repaired
    operators passed and were applied to the snapshot.
    """
    state.telemetry.repair_attempted = True
    repair_result = operator_adapter.repair_group(
        operators=list(operators),
        file_content=file_content,
        per_op_reasons=per_op_reasons,
        commit_message=commit_message,
        executor=executor,
        merged_content=merged_content,
        source_commit=source_commit,
        upstream_patch=resolved_patch,
        execution_result=execution_result,
    )
    state.telemetry.llm_used |= getattr(operator_adapter, "llm_called", False)
    state.telemetry.repair_tokens += repair_result.token_usage
    state.telemetry.token_usage_details += operator_adapter.token_usage_details
    # The submit gate (finish_task) owns the full check chain: a submission is
    # frozen only after apply, coverage-regression and chain checks all pass,
    # and its verdict travels with the frozen operators in ``submitted_result``.
    # Nothing can change between submission and here — the session refuses
    # edits once submitted and the operators are in-memory copies — so the
    # pipeline adopts the carried verdict instead of re-running the chain.
    # ``error`` is the one condition the submit gate cannot see (agent-level
    # blocked / not_submitted / run failure).
    submitted = repair_result.submitted_result
    if repair_result.error is None and submitted is not None:
        commit_group_result(
            state=state,
            file_path=file_path,
            operators=repair_result.operators,
            final_content=submitted.final_content,
            noop_indices=submitted.noop_indices,
            noop_evidence=submitted.noop_evidence,
            stage="operator_adapter",
        )
        log_stage.debug(
            "repair committed on {} ({} op(s))",
            file_path,
            len(repair_result.operators),
        )
        return True, repair_result
    state.telemetry.repair_failures += 1
    report = repair_result.summary or repair_result.error
    if report:
        state.telemetry.repair_summaries.append(f"{file_path}: {report}")
    return False, repair_result


def _format_line_span(ranges: list[tuple[int, int]]) -> str:
    """Compact 1-based inclusive line span label (``L10`` or ``L10-15``)."""
    if not ranges:
        return ""
    lo = min(start for start, _ in ranges)
    hi = max(end for _, end in ranges)
    return f"L{lo}" if lo == hi else f"L{lo}-{hi}"


def _build_operator_statuses(
    operators: list[SemanticOperator],
    execution_result: GroupApplyResult | None,
) -> dict[str, str]:
    """Per-operator deterministic locate/apply status from initial group execution."""
    if execution_result is None:
        return {}
    statuses: dict[str, str] = {}
    for idx, op in enumerate(operators):
        app = execution_result.applications.get(str(op.stable_id))
        if app is None:
            continue
        ranges = (
            execution_result.added_ranges[idx]
            if idx < len(execution_result.added_ranges)
            else []
        )
        if app.status == "applied_to_candidate":
            span = _format_line_span(ranges)
            method = app.location_method or "matched"
            statuses[str(op.stable_id)] = (
                f"matched_deterministically ({method}, candidate {span})"
                if span
                else f"matched_deterministically ({method})"
            )
        elif app.status == "no_op":
            statuses[str(op.stable_id)] = "no_op"
        else:
            statuses[str(op.stable_id)] = "failed_to_locate"
    return statuses


def _build_operator_repair_candidate_summary(
    operators: list[SemanticOperator],
    repair_result: OperatorAdapterResult | None,
    executor: Executor | None,
    file_content: str | None,
) -> str:
    """Factual location summary of an unsubmitted OperatorAdapter candidate."""
    if (
        repair_result is None
        or executor is None
        or len(repair_result.operators) != len(operators)
        or repair_result.operators == operators
    ):
        return ""
    edited_indices = [
        i
        for i, (orig, cur) in enumerate(zip(operators, repair_result.operators))
        if orig != cur
    ]
    if not edited_indices:
        return ""
    chain = executor.apply_chain(file_content, repair_result.operators)
    applied_count = sum(
        1 for app in chain.applications.values() if app.status == "applied_to_candidate"
    )
    edited_details: list[str] = []
    for i in edited_indices:
        op = repair_result.operators[i]
        app = chain.applications.get(str(op.stable_id))
        ranges = chain.added_ranges[i] if i < len(chain.added_ranges) else []
        if app is not None and app.status == "applied_to_candidate":
            span = _format_line_span(ranges)
            detail = app.location_method or "matched"
            if span:
                detail += f", candidate {span}"
            edited_details.append(f"#{i} applied ({detail})")
        else:
            edited_details.append(f"#{i} unresolved")
    edited_label = ", ".join(f"#{i}" for i in edited_indices)
    failed_indices = sorted(chain.failures)
    tail = (
        f" (unresolved: {', '.join(f'#{i}' for i in failed_indices)})"
        if failed_indices
        else " (all applied in candidate; static checks unverified)"
    )
    return (
        f"Edited operator(s) {edited_label} ({'; '.join(edited_details)}); "
        f"candidate apply count: {applied_count}/{len(repair_result.operators)}{tail}."
    )


@dataclass
class _PartialCommitHandoff:
    """Committed-subset handoff to FileAdapter when escalating with residual ops."""

    residual_ops: list[SemanticOperator]
    current_content: str
    per_op_reasons: dict[str, list[FailureReason]]
    operator_statuses: dict[str, str]
    residual_repair_result: OperatorAdapterResult | None
    adaptation_findings: str
    partial_repair_committed: bool


def _passes_subset_check(res: GroupApplyResult) -> bool:
    """Whether a candidate subset applied without failures, no-ops, or check violations."""
    return res.ok and not res.failures and not res.noop_indices


def _extract_violation_identifiers(violations: Sequence[Violation]) -> set[str]:
    """Identifier tokens mentioned in check violation messages."""
    tokens: set[str] = set()
    for _kind, _line, text in violations:
        for match in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text):
            tokens.add(match)
    return tokens


def _unattributed_drop_order(
    ops: Sequence[SemanticOperator],
    current: list[int],
    unattributed: Sequence[Violation],
) -> list[int]:
    """Order positions in *current* from most to least likely to cause *unattributed*."""
    idents = _extract_violation_identifiers(unattributed)

    def sort_key(pos: int) -> tuple[int, int, int]:
        op = ops[current[pos]]
        mentions_ident = (
            0 if (idents and any(ident in op.text.old_code for ident in idents)) else 1
        )
        type_rank = (
            0 if op.op_type in ("delete", "delete_file", "replace", "move") else 1
        )
        return (mentions_ident, type_rank, pos)

    return sorted(range(len(current)), key=sort_key)


def _select_maximal_passing_subset(
    executor: Executor,
    file_content: str | None,
    applicable: list[SemanticOperator],
    *,
    initial_result: GroupApplyResult | None = None,
) -> tuple[list[int], GroupApplyResult | None]:
    """Find an inclusion-maximal subset of *applicable* passing the group check chain."""
    m = len(applicable)
    if m == 0:
        return [], None

    cache: dict[tuple[int, ...], GroupApplyResult] = {}
    if initial_result is not None:
        cache[tuple(range(m))] = initial_result

    def evaluate(indices: tuple[int, ...]) -> GroupApplyResult:
        if indices not in cache:
            subset = [applicable[i] for i in indices]
            cache[indices] = executor.check_operator_group(file_content, subset)
        return cache[indices]

    def expand_maximally(
        passing: list[int],
        passing_res: GroupApplyResult | None,
        pool: list[int],
    ) -> tuple[list[int], GroupApplyResult | None]:
        """Greedily add back any index from *pool* that keeps checks passing."""
        current = list(passing)
        cur_res = passing_res
        remaining = list(pool)
        changed = True
        while changed and remaining:
            changed = False
            for idx in list(remaining):
                trial = tuple(sorted([*current, idx]))
                trial_res = evaluate(trial)
                if _passes_subset_check(trial_res):
                    current = list(trial)
                    cur_res = trial_res
                    remaining.remove(idx)
                    changed = True
        return current, cur_res

    all_idx = tuple(range(m))
    res = evaluate(all_idx)
    if _passes_subset_check(res):
        return list(all_idx), res
    if m == 1:
        return [], None

    current = list(all_idx)
    dropped: list[int] = []
    cur_res = res

    while current:
        if cur_res.failures or cur_res.noop_indices:
            bad_pos = set(cur_res.failures) | set(cur_res.noop_indices)
            dropped.extend(current[p] for p in sorted(bad_pos))
            current = [idx for p, idx in enumerate(current) if p not in bad_pos]
            if not current:
                break
            cur_res = evaluate(tuple(current))
            if _passes_subset_check(cur_res):
                return expand_maximally(current, cur_res, dropped)
            continue

        blamed = sorted(i for i in cur_res.per_op_violations if i >= 0)
        if blamed:
            dropped.extend(current[p] for p in blamed)
            blamed_set = set(blamed)
            current = [idx for p, idx in enumerate(current) if p not in blamed_set]
            if not current:
                break
            cur_res = evaluate(tuple(current))
            if _passes_subset_check(cur_res):
                return expand_maximally(current, cur_res, dropped)
            continue

        unattributed = cur_res.per_op_violations.get(-1, ())
        for pos in _unattributed_drop_order(applicable, current, unattributed):
            trial = current[:pos] + current[pos + 1 :]
            if not trial:
                continue
            trial_res = evaluate(tuple(trial))
            if _passes_subset_check(trial_res):
                dropped.append(current[pos])
                return expand_maximally(trial, trial_res, dropped)
        break

    if m >= 4:
        mid = m // 2
        for half, other in (
            (list(range(mid)), list(range(mid, m))),
            (list(range(mid, m)), list(range(mid))),
        ):
            half_res = evaluate(tuple(half))
            if _passes_subset_check(half_res):
                return expand_maximally(half, half_res, other)

    return expand_maximally([], None, list(all_idx))


def _commit_passing_subset_before_escalation(
    operators: list[SemanticOperator],
    *,
    repair_result: OperatorAdapterResult | None,
    execution_result: GroupApplyResult | None,
    per_op_reasons: dict[str, list[FailureReason]],
    file_path: str,
    file_content: str | None,
    state: RunState,
    executor: Executor | None,
    stages: StageConfig,
    overlay: ProjectOverlay | None,
) -> _PartialCommitHandoff | None:
    """Commit the maximal check-passing subset of candidate ops before FileAdapter."""
    if executor is None or not operators:
        return None
    if repair_result is None and not stages.executor:
        return None

    has_candidate_edits = repair_result is not None and len(
        repair_result.operators
    ) == len(operators)
    candidate_ops = (
        list(repair_result.operators) if has_candidate_edits else list(operators)
    )
    if not has_candidate_edits and execution_result is not None:
        applications = execution_result.applications
    else:
        applications = executor.apply_chain(file_content, candidate_ops).applications

    applicable_positions = [
        i
        for i, op in enumerate(candidate_ops)
        if (app := applications.get(str(op.stable_id))) is not None
        and app.status == "applied_to_candidate"
    ]
    if not applicable_positions:
        return None

    applicable_ops = [candidate_ops[i] for i in applicable_positions]
    initial_result = (
        execution_result
        if (
            not has_candidate_edits
            and execution_result is not None
            and len(applicable_positions) == len(candidate_ops)
        )
        else None
    )
    subset_local, subset_result = _select_maximal_passing_subset(
        executor,
        file_content,
        applicable_ops,
        initial_result=initial_result,
    )
    if not subset_local or subset_result is None:
        return None

    committed_positions = [applicable_positions[k] for k in subset_local]
    committed_set = set(committed_positions)
    residual_positions = [
        i for i in range(len(candidate_ops)) if i not in committed_set
    ]
    # Keep unsubmitted full-group OperatorAdapter results flowing to FileAdapter.
    if not residual_positions:
        return None

    committed_ops = [candidate_ops[i] for i in committed_positions]
    edited_in_subset = [candidate_ops[i] != operators[i] for i in committed_positions]
    commit_stage = (
        "operator_adapter" if any(edited_in_subset) else "deterministic_execution"
    )
    commit_group_result(
        state=state,
        file_path=file_path,
        operators=committed_ops,
        final_content=subset_result.final_content,
        noop_indices=subset_result.noop_indices,
        noop_evidence=executor_noop_evidence(subset_result.applications),
        stage=commit_stage,
    )
    if commit_stage == "operator_adapter":
        for op, was_edited in zip(committed_ops, edited_in_subset):
            state.resolving_stage_map[str(op.stable_id)] = (
                "operator_adapter" if was_edited else "deterministic_execution"
            )
    if overlay is not None:
        overlay.write(state.current_snapshot.files)

    committed_content = state.current_snapshot.files.get(file_path, "")
    residual_ops = [operators[i] for i in residual_positions]
    log.info(
        "committed maximal passing subset on {} before FileAdapter: "
        "{}/{} op(s) committed ({}), {} residual op(s)",
        file_path,
        len(committed_ops),
        len(operators),
        commit_stage,
        len(residual_ops),
    )

    residual_exec = executor.check_operator_group(committed_content, residual_ops)
    if not residual_exec.ok:
        residual_reasons = group_failure_reasons(residual_exec, residual_ops)
        residual_statuses = _build_operator_statuses(residual_ops, residual_exec)
    else:
        residual_ids = {str(op.stable_id) for op in residual_ops} | {"-1"}
        residual_reasons = {
            k: list(v) for k, v in per_op_reasons.items() if k in residual_ids
        }
        residual_statuses = _build_operator_statuses(residual_ops, execution_result)

    residual_repair_result = (
        repair_result.model_copy(
            update={
                "operators": [repair_result.operators[i] for i in residual_positions]
            }
        )
        if has_candidate_edits and repair_result is not None
        else repair_result
    )
    return _PartialCommitHandoff(
        residual_ops=residual_ops,
        current_content=committed_content,
        per_op_reasons=residual_reasons,
        operator_statuses=residual_statuses,
        residual_repair_result=residual_repair_result,
        adaptation_findings=(
            repair_result.adaptation_findings if repair_result else ""
        ),
        partial_repair_committed=any(edited_in_subset),
    )


def _file_adapter_fallback(
    operators: list[SemanticOperator],
    *,
    per_op_reasons: dict[str, list[FailureReason]],
    file_path: str,
    file_content: str | None,
    state: RunState,
    repair_result: OperatorAdapterResult | None,
    execution_result: GroupApplyResult | None = None,
    executor: Executor | None = None,
    routing_reason: str,
    file_adapter: FileAdapter,
    existence_check: ExistenceCheck | None,
    project_path: Path,
    resolved_patch: str,
    source_commit: str | None,
    commit_message: str,
    check_chain: CheckChain | None = None,
    operator_statuses: dict[str, str] | None = None,
    adaptation_findings: str | None = None,
    partial_repair_committed: bool = False,
    prior_subset_committed: bool = False,
    failure_context: str = "",
) -> bool:
    """Whole-file FileAdapter rewrite for a group the OperatorAdapter could not fix."""
    context = FileAdapterContext(
        project_path=project_path,
        file_path=file_path,
        original_content=state.base_snapshot.files.get(file_path, ""),
        current_content=file_content or "",
        skipped_operators=list(operators),
        skip_reasons=skip_reason_texts(
            operators,
            per_op_reasons,
            routing_reason=routing_reason,
        ),
        upstream_patch=resolved_patch,
        source_commit=source_commit,
        commit_message=commit_message,
        repair_attempted=repair_result is not None,
        repair_budget_exceeded=bool(repair_result and repair_result.budget_exceeded),
        operator_repair_summary=repair_result.summary if repair_result else "",
        operator_repair_error=repair_result.error if repair_result else None,
        operator_statuses=(
            operator_statuses
            if operator_statuses is not None
            else _build_operator_statuses(operators, execution_result)
        ),
        operator_repair_candidate_summary=_build_operator_repair_candidate_summary(
            operators, repair_result, executor, file_content
        ),
        adaptation_findings=(
            adaptation_findings
            if adaptation_findings is not None
            else (repair_result.adaptation_findings if repair_result else "")
        ),
        routing_reason=routing_reason,
        failure_context=(
            failure_context
            or build_failure_context(per_op_reasons, project_path, file_path)
        ),
        partial_repair_committed=partial_repair_committed,
        prior_subset_committed=prior_subset_committed,
    )
    result = run_rewrite(
        file_adapter,
        existence_check,
        context,
        state.telemetry,
        check_chain=check_chain,
    )
    if not result.success:
        state.telemetry.rewrite_failures += 1
        log_file_adapter.warning(
            "file_adapter failed file={}: {}",
            file_path,
            trunc(result.summary or result.error, SNIPPET_WIDTH),
        )
        return False
    snapshot = merge_file_adapter_result(
        result, project_path, state.base_snapshot, state.current_snapshot
    )
    if result.no_changes_needed:
        state.telemetry.rewrite_succeeded = True
        mark_skipped_noop(
            state,
            operators,
            range(len(operators)),
            source="file_adapter_no_changes_needed",
            evidence={str(op.stable_id): "agent_summary" for op in operators},
            detail=result.summary,
        )
        log_file_adapter.success(
            "file_adapter confirmed no additional changes needed file={}", file_path
        )
        state.current_snapshot = snapshot
        return True
    extend_stage_spans(
        state.stage_spans,
        "file_adapter",
        base_files=state.base_snapshot.files,
        before_files=state.current_snapshot.files,
        after_files=snapshot.files,
        paths=list(result.files),
    )
    state.telemetry.rewrite_succeeded = True
    for op in operators:
        state.applied_ops.append(op)
        state.resolving_stage_map[str(op.stable_id)] = "file_adapter"
    log_file_adapter.success("file_adapter success file={}", result.target_path)
    state.current_snapshot = snapshot
    return True


def merge_file_adapter_result(
    result: FileAdapterResult,
    project_path: Path,
    base_snapshot: CodeSnapshot,
    current_snapshot: CodeSnapshot,
) -> CodeSnapshot:
    """Apply a submit-gate-accepted rewrite to the snapshots.

    Every returned file passed the submission chain inside FileAdapter, and
    ``validation_succeeded`` guaranteed the returned tree equals the checked
    tree, so no content is re-checked here. Baselines for paths the run has
    not seen yet are recorded so final validation compares against pre-rewrite
    content.
    """
    if not result.success:
        raise ValueError("Cannot merge an unsuccessful FileAdapter result")
    if result.no_corresponding_file or result.no_changes_needed:
        return current_snapshot
    updates = result.files
    baselines: dict[str, str] = {}
    for path in updates:
        if path in base_snapshot.files:
            baselines[path] = base_snapshot.files[path]
        else:
            full = project_path / path
            baselines[path] = full.read_text() if full.is_file() else ""
    snapshot = current_snapshot.fork()
    for path, content in updates.items():
        base_snapshot.files.setdefault(path, baselines[path])
        snapshot.files[path] = content
    return snapshot


def require_patch_file_entry(
    file_list: PatchFileList | None, path: str
) -> PatchFileEntry:
    """Require the compiled source change_kind before routing missing files."""
    if file_list is None:
        raise PatchStructureError("patch file_list has not been compiled")
    file_entry = file_list.file(path)
    if file_entry is None:
        raise PatchStructureError(f"operator path absent from patch file_list: {path}")
    return file_entry


def run_rewrite(
    file_adapter: FileAdapter,
    existence_check: ExistenceCheck | None,
    context: FileAdapterContext,
    telemetry: GroupTelemetry,
    *,
    check_chain: CheckChain | None = None,
) -> FileAdapterResult:
    """One FileAdapter rewrite with the shared telemetry accounting."""
    telemetry.rewrite_attempted = True
    result = file_adapter.rewrite(
        context, existence_check=existence_check, check_chain=check_chain
    )
    telemetry.llm_used |= getattr(file_adapter, "llm_called", False)
    telemetry.rewrite_tokens += result.token_usage
    telemetry.token_usage_details += file_adapter.token_usage_details
    telemetry.add_rewrite_summary(result.summary or result.error)
    return result


def _read_source_preimage(
    project_path: Path, source_commit: str | None, file_path: str
) -> str | None:
    """Return upstream pre-image file text at ``<source_commit>^1:<file_path>`` if readable."""
    if not source_commit:
        return None
    try:
        proc = subprocess.run(
            ["git", "-C", str(project_path), "show", f"{source_commit}^1:{file_path}"],
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout if proc.returncode == 0 else None


def recover_missing_file(
    file_path: str,
    operators: list[SemanticOperator],
    *,
    file_list: PatchFileList | None,
    file_remapper: FilePathRemapper | NoopFileRemapper,
    file_adapter: FileAdapter,
    existence_check: ExistenceCheck | None,
    project_path: Path,
    resolved_patch: str,
    source_commit: str | None,
    commit_message: str,
    telemetry: GroupTelemetry,
    check_chain: CheckChain | None = None,
) -> FileAdapterResult | None:
    """FileAdapter recovery for a path with no file in the target tree.

    A patch-created file (or one routed as ``create`` by FilePathRemapper)
    is built at ``file_path``; an unresolved patch-modified file lives under
    another path, which FileAdapter locates and edits there.
    """
    entry = require_patch_file_entry(file_list, file_path)
    if entry.change_kind not in ("create", "modify"):
        raise PatchStructureError(
            f"missing-file recovery requires a create or modify "
            f"change_kind: {file_path}"
        )
    remap_status = file_remapper.decision_status(file_path)
    create_mode = entry.change_kind == "create" or remap_status == "create"
    source_preimage = (
        _read_source_preimage(project_path, source_commit, file_path)
        if create_mode and entry.change_kind == "modify"
        else None
    )
    if create_mode:
        if entry.change_kind == "create":
            reason = (
                "target file does not exist in the target tree and remap "
                "produced no candidate — create it from the operator details "
                "and the upstream patch"
            )
        else:
            reason = (
                "the source patch modifies this file, remap found no matching "
                "target candidate and other patch files reference it — create it "
                "in the target tree from its upstream pre-image and patch changes"
            )
    else:
        reason = (
            "the source patch modifies this file, but no file exists at this "
            "path in the target tree — locate the corresponding file (same "
            "code under a different path) and apply the upstream change there"
        )
    context = FileAdapterContext(
        project_path=project_path,
        file_path=file_path,
        original_content="",
        current_content="",
        skipped_operators=list(operators),
        skip_reasons={str(op.stable_id): reason for op in operators},
        upstream_patch=resolved_patch,
        source_commit=source_commit,
        source_preimage=source_preimage,
        commit_message=commit_message,
        create_mode=create_mode,
        corresponding_file_mode=not create_mode,
        locator_findings=(
            file_remapper.locator_findings(file_path) or "" if not create_mode else ""
        ),
    )
    result = run_rewrite(
        file_adapter,
        existence_check,
        context,
        telemetry,
        check_chain=check_chain,
    )
    if not result.success:
        telemetry.rewrite_failures += 1
        log_file_adapter.warning(
            "{} failed for {}",
            "create mode" if create_mode else "corresponding-file recovery",
            file_path,
        )
        return None
    telemetry.rewrite_succeeded = True
    return result
