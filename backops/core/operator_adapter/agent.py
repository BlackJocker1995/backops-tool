"""Group repair agent: one LLM round per failed file group."""

from __future__ import annotations

from loguru import logger

from backops.core.operator_adapter._utils import compute_bounded_region
from backops.core.operator_adapter.context_builder import (
    build_failure_context,
    classify_reason,
)
from backops.core.operator_adapter.prompts import (
    GROUP_REPAIR_SYSTEM_PROMPT,
    build_group_repair_user_prompt,
    collapse_prompt_for_log,
)
from backops.core.operator_adapter.toolkit import OperatorAdapterToolkit
from backops.core.execution.executor import Executor, GroupApplyResult
from backops.core.execution.existence import CheckerError
from backops.core.models import (
    OperatorAdapterResult,
    SubmittedGroupResult,
    FailureReason,
    SemanticOperator,
)
from backops.core.agents.base import RecoveryAgent
from shared.runner.timeout import (
    GroupRepairBudget,
    get_group_repair_budget,
)

log = logger.bind(component="OperatorAdapter")
log_loop = logger.bind(component="OperatorAdapter.Loop")

# Scale tool calls by group size (5 per operator, capped at 15) so spinning
# loops escalate promptly without relying on LLM latency.
_TOOL_CALL_LIMIT = 15
_TOOL_CALLS_PER_OP = 5


def _group_tool_call_limit(operator_count: int) -> int:
    return min(_TOOL_CALL_LIMIT, _TOOL_CALLS_PER_OP * max(1, operator_count))


class OperatorAdapter(RecoveryAgent):
    """Repair a file's operator group in one agent run."""

    def repair_group(
        self,
        *,
        operators: list[SemanticOperator],
        file_content: str | None,
        per_op_reasons: dict[str, list[FailureReason]],
        commit_message: str = "",
        executor: Executor,
        merged_content: str | None = None,
        source_commit: str | None = None,
        upstream_patch: str = "",
        execution_result: GroupApplyResult | None = None,
    ) -> OperatorAdapterResult:
        """Return the explicitly submitted current candidate or a failed attempt.

        ``file_content`` is ``None`` when the file does not exist.
        ``merged_content`` is the failed merge the check's violation line
        numbers refer to (``None`` when the group failed to apply).  Raises
        :class:`CheckerError` when the existence checker cannot run during the
        agent's verification — the run must abort, not degrade.
        """
        self.reset_token_usage()
        active_budget = get_group_repair_budget()
        budget = (
            GroupRepairBudget(active_budget_seconds=active_budget)
            if active_budget > 0
            else None
        )
        file_path = operators[0].file_path
        text = file_content or ""

        failed_ids = {k for k in per_op_reasons if k != "-1"}

        regions: list[tuple[str, int, int]] = []
        if len(operators) == 1:
            only = operators[0]
            start, end = compute_bounded_region(only, text)
            if only.op_type == "move":
                regions.append(("move origin", start, end))
                regions.append(
                    (
                        "move destination",
                        *compute_bounded_region(only, text, destination=True),
                    )
                )
            else:
                regions.append(("", start, end))

        toolkit = OperatorAdapterToolkit(
            operators=operators,
            file_content=file_content,
            file_path=file_path,
            executor=executor,
            budget=budget,
            source_commit=source_commit,
            upstream_patch=upstream_patch,
        )
        user_prompt = build_group_repair_user_prompt(
            operators,
            file_content,
            per_op_reasons,
            commit_message=commit_message,
            regions=regions,
            failure_context=build_failure_context(
                per_op_reasons, getattr(executor, "project_path", None), file_path
            ),
            reason_category=classify_reason,
            merged_content=merged_content,
            execution_result=execution_result,
        )
        log_loop.debug(
            "group repair agent: file={} ops={} failed_ops={}\n{}",
            file_path,
            len(operators),
            len(failed_ids),
            collapse_prompt_for_log(user_prompt),
        )

        def _budget_expired() -> bool:
            return bool(
                toolkit.budget_exceeded or (budget is not None and budget.expired())
            )

        try:
            outcome = self._invoke_agent(
                system_message=GROUP_REPAIR_SYSTEM_PROMPT,
                toolkit=toolkit,
                prompt=user_prompt,
                tool_call_limit=_group_tool_call_limit(len(operators)),
                completion=lambda: toolkit.terminal_output,
                post_turn_check=toolkit.post_turn_check,
                pause_for_llm=budget.pause_for_llm if budget is not None else None,
                continuation_prompt=(
                    "Do not stop with plain text. Call edit_operator to fix remaining "
                    "issues, or call finish_task(status='completed' | 'blocked', summary=...)."
                ),
            )
        except CheckerError:
            # An unavailable existence checker aborts the run; it must not
            # degrade into a repair-round failure.
            raise
        except Exception as exc:
            log_loop.error("group repair agent run failed: {}", exc)
            return OperatorAdapterResult(
                operators=toolkit.get_updated_operators(),
                token_usage=self._token_usage,
                error=str(exc),
                summary=toolkit.summary or toolkit.blocker,
                adaptation_findings=toolkit.adaptation_findings,
                budget_exceeded=_budget_expired(),
            )
        if toolkit.checker_error is not None:
            raise toolkit.checker_error
        if toolkit.blocker:
            return OperatorAdapterResult(
                operators=toolkit.get_updated_operators(),
                token_usage=self._token_usage,
                error=f"blocked: {toolkit.blocker}",
                summary=toolkit.summary or toolkit.blocker,
                adaptation_findings=toolkit.adaptation_findings,
                budget_exceeded=_budget_expired(),
            )
        summary = toolkit.summary or (
            str(outcome.output) if outcome is not None else ""
        )
        submitted = toolkit.submitted_operators
        if submitted is None:
            error = (
                "no_progress: round left every operator unchanged and submitted no candidate"
                if not toolkit.has_changes
                else "not_submitted: current operators were not accepted by finish_task"
            )
            log_loop.warning("group repair on {} ended without submission", file_path)
            return OperatorAdapterResult(
                operators=toolkit.get_updated_operators(),
                token_usage=self._token_usage,
                error=error,
                summary=summary,
                adaptation_findings=toolkit.adaptation_findings,
                budget_exceeded=_budget_expired(),
            )
        log_loop.info("group agent submitted {} operator(s)", len(submitted))
        verdict = toolkit.accepted_result
        return OperatorAdapterResult(
            operators=submitted,
            token_usage=self._token_usage,
            summary=summary,
            submitted_result=(
                SubmittedGroupResult(
                    final_content=verdict.final_content,
                    noop_indices=list(verdict.noop_indices),
                    noop_evidence={
                        key: app.noop_evidence
                        for key, app in verdict.applications.items()
                        if app.status == "no_op" and app.noop_evidence is not None
                    },
                )
                if verdict is not None
                else None
            ),
        )


__all__ = ["OperatorAdapter"]
