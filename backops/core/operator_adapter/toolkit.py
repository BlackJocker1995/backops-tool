"""OperatorAdapter tools: inspect, atomically edit operators, and submit the current group."""

from __future__ import annotations

import os
import time
from typing import Literal

from agno.tools import Toolkit
from loguru import logger

from backops.core.agents.source_diff import SourceDiffReader
from backops.core.agents.git_grep import grep_worktree
from backops.core.agents.tools import render_line_view
from backops.core.execution.executor import ChainState, Executor
from backops.core.execution.existence import CheckerError
from backops.core.execution.existence.classify import EXISTENCE_CATEGORIES
from backops.core.logging import CONTEXT_WIDTH, op_id, trunc
from backops.core.models import SemanticOperator
from backops.core.operator_adapter._utils import (
    EXISTENCE_MISMATCH_GUIDANCE,
    UNATTRIBUTED_LINES_NOTE,
    coverage_regressions,
    merged_line_quote,
    render_execution_status,
    render_reason_lines,
)
from backops.core.operator_adapter.session import OperatorEditSession
from shared.runner.timeout import GroupRepairBudget

log_viewcode = logger.bind(component="OperatorAdapter.viewcode")
log_grep = logger.bind(component="OperatorAdapter.grep")
log_finish_task = logger.bind(component="OperatorAdapter.finish_task")
log_budget = logger.bind(component="OperatorAdapter.Budget")


class OperatorAdapterToolkit(Toolkit):
    """Repair one file's operators; submissions pass full group checks."""

    def __init__(
        self,
        *,
        operators: list[SemanticOperator],
        file_content: str | None,
        file_path: str,
        executor: Executor,
        budget_deadline: float | None = None,
        budget: GroupRepairBudget | None = None,
        source_commit: str | None = None,
        upstream_patch: str = "",
    ) -> None:
        super().__init__(name="operator_adapter_tools")
        self._session = OperatorEditSession(
            operators=operators,
            file_content=file_content,
            file_path=file_path,
            executor=executor,
        )
        self.checker_error: CheckerError | None = None
        self.blocker = ""
        self.summary = ""
        self.adaptation_findings = ""
        self.terminal_output: str | None = None
        self._budget = budget
        self._budget_deadline = budget_deadline
        self._expiry_warned = False
        self.budget_exceeded = False
        self._source_diff = SourceDiffReader(
            executor.project_path,
            source_commit,
            upstream_patch,
            check_access=self._budget_exceeded,
        )
        self.register(self._source_diff.view_diff)
        self.register(self.viewcode)
        self.register(self.grep)
        self.register(self.edit_operator)
        self.register(self.finish_task)

    def get_updated_operators(self) -> list[SemanticOperator]:
        """Current candidates for diagnostics; this accessor does not accept them."""
        return self._session.get_updated_operators()

    @property
    def submitted_operators(self) -> list[SemanticOperator] | None:
        return self._session.submitted_operators

    @property
    def accepted_result(self):
        """The verdict ``finish_task`` froze with the accepted submission."""
        return self._session.accepted_result

    @property
    def has_changes(self) -> bool:
        return self._session.has_changes

    def _is_budget_expired(self) -> bool:
        """Whether the active/wall budget or test deadline has expired."""
        if self._budget is not None and self._budget.expired():
            return True
        return (
            self._budget_deadline is not None
            and time.monotonic() > self._budget_deadline
        )

    def _expire_now(self) -> None:
        """Mark the repair session blocked due to budget expiry."""
        self.budget_exceeded = True
        self.blocker = "group repair budget exceeded"
        self.terminal_output = "Repair blocked: group repair budget exceeded."
        log_budget.warning(
            "group repair budget exceeded on {}; escalating to file-level repair",
            self._session.file_path,
        )

    def _fail_or_expire(self, message: str) -> str:
        """Return *message* normally, or terminate and escalate if the budget expired."""
        if not self._is_budget_expired():
            return message
        self._expire_now()
        return (
            "GROUP TIME BUDGET EXCEEDED: candidate failed checks after budget "
            f"expiry; escalating to whole-file repair.\n{message}"
        )

    def _budget_exceeded(self) -> str | None:
        """Budget check for read/edit tools; preserves one final finish_task attempt when edited."""
        if self.terminal_output is not None:
            return "ERROR: the task has already ended; no further edits or submissions are accepted."
        if not self._is_budget_expired():
            return None
        if self._session.has_changes and not self._expiry_warned:
            self._expiry_warned = True
            return (
                "GROUP BUDGET EXCEEDED: no further reads or edits are accepted. "
                "Call finish_task(status='completed') now to verify and submit "
                "your current edits, or finish_task(status='blocked', ...) to escalate."
            )
        self._expire_now()
        return (
            "GROUP TIME BUDGET EXCEEDED: this file escalates to whole-file "
            "repair; no further edits or submissions are accepted."
        )

    def viewcode(
        self,
        start_line: int = 1,
        end_line: int = 120,
        path: str = "",
        op_index: int | None = None,
    ) -> str:
        """Read the unedited group base, related code, or the input to a particular operator.

        Omit op_index to read the unedited group base (never shows edit_operator
        changes). Set op_index to view the content after resolved predecessors
        0..N-1, exactly where edit_operator validates operator N's context;
        failed and no-op predecessors leave content unchanged. viewcode cannot
        inspect the final merged candidate. Related files are read-only and
        cannot be combined with op_index.

        Args:
            start_line: 1-based first line.
            end_line: Inclusive last line; at most 200 lines are returned.
            path: Repository-relative file; defaults to the file under repair.
            op_index: Operator whose predecessor-chain content to inspect.
        """
        if (budget := self._budget_exceeded()) is not None:
            return budget
        file_path = self._session.file_path
        own = not path or os.path.normpath(path) == os.path.normpath(file_path)
        if op_index is not None:
            if not own:
                return "ERROR: op_index applies only to the file under repair."
            if not 0 <= op_index < self._session.operator_count:
                return self._session.oor_error(op_index)
            content, failed, noop = self._session.prefix_content(op_index)
            if content is None:
                return f"ERROR: {file_path} does not exist before operator #{op_index}."
            header = (
                f"File {file_path} before operator #{op_index}; "
                f"{failed} failed and {noop} no-op predecessor(s) skipped.\n"
            )
        else:
            content, display_path, cross_file, error = (
                self._session.resolve_read_target(path)
            )
            if error:
                return error
            if cross_file:
                header = f"File {display_path} has {len(content.splitlines())} line(s) total.\n"
            elif self._session.has_changes:
                header = (
                    f"File {display_path} before this operator group "
                    "(UNEDITED base — pending edit_operator changes are NOT shown here).\n"
                )
            else:
                header = f"File {display_path} before this operator group.\n"
        log_viewcode.trace(
            "viewcode(file={}, range={}-{}, op_index={})",
            path or file_path,
            start_line,
            end_line,
            op_index,
        )
        return header + render_line_view(
            content, start_line=start_line, end_line=end_line, max_return_lines=200
        )

    def grep(
        self, pattern: str = "", path: str = "", suffix: str = "", context: int = 0
    ) -> str:
        """Search the whole worktree for a pattern with git grep.

        Case-insensitive Git extended regex over the current working tree:
        on-disk contents of tracked files (uncommitted edits from earlier
        groups included) plus untracked files; gitignored paths are excluded.
        Use it to find where a symbol is defined or imported anywhere in the
        tree, or where a text fragment lives. Read the surrounding region with
        viewcode(path=...). Note: POSIX ERE semantics — use [0-9] not \\d, and
        escape special characters to search literal text, e.g. helper\\( for helper(.

        Args:
            pattern: Case-insensitive Git extended regex.
            path: Optional repository-relative file or directory to restrict
                the search to (takes precedence over suffix).
            suffix: Optional file-extension filter, e.g. ``.py``.
            context: Surrounding lines to show per hit (0-3). Default 0.

        Returns:
            ``<path>:<line>: <content>`` hits (bounded), NO_MATCH, or ERROR.
        """
        if (budget := self._budget_exceeded()) is not None:
            return budget
        log_grep.trace(
            "grep(pattern={!r}, path={!r}, suffix={!r})",
            trunc(pattern, CONTEXT_WIDTH),
            trunc(path, CONTEXT_WIDTH),
            suffix,
        )
        return grep_worktree(
            self._session.project_path,
            pattern,
            path=path,
            suffix=suffix,
            context=context,
        )

    def edit_operator(self, op_index: int, changes: dict[str, str]) -> str:
        """Atomically update an operator's context and payload, then show apply/syntax feedback.

        Fields: pre_context, post_context, old_code, new_code; moves also have
        dest_pre_context and dest_post_context. Only fields belonging to the
        operator type are accepted; omitted fields keep their current values
        (omitting a field does not clear it). An insert operator inserts whole
        lines between pre_context and post_context and cannot edit an existing
        line. File path, type, identity, and ordering cannot change. Empty
        values are refused. All fields are validated on the proposed final
        operator; a rejected edit changes nothing.

        Move block edits always update old_code and new_code together; supplied
        values must agree. Context must appear in the operator's
        predecessor-chain content; inspect it with viewcode(op_index=...). When
        an edit turn ends with all operators applying and parsing without
        coverage regressions, full group checks run automatically and submit if
        passing.

        Args:
            op_index: Operator to update, zero-based.
            changes: Nonempty map of field names to replacement text.
        """
        if (budget := self._budget_exceeded()) is not None:
            return budget
        if self.terminal_output is not None:
            return "ERROR: the task has already ended; no further edits are applied."
        outcome = self._session.apply_edit(op_index, changes)
        if outcome.error is not None:
            return outcome.error
        if outcome.no_change:
            return "NO_CHANGE: the operator already has these field values."
        result = f"OK: operator #{op_index} updated atomically."
        if outcome.notes:
            result += " " + "; ".join(outcome.notes) + "."
        if outcome.old_code_found is True:
            result += " Found verbatim in the content this operator applies against."
        elif outcome.old_code_found is False:
            result += " The old_code is not found verbatim in the content this operator applies against."
        chain = self._session.apply_current_chain()
        status = render_execution_status(
            self._session.get_updated_operators(), chain.applications, "not_run"
        )
        return result + self._merged_edit_verdict(op_index, chain) + "\n" + status

    def _merged_edit_verdict(self, op_index: int, chain: ChainState) -> str:
        """Cheap feedback for the current chain; no candidate is accepted here."""
        if chain.failures:
            failures = [
                f"operator #{index}: "
                + "; ".join(
                    f"[{reason.reason_type}] {reason.detail}" for reason in reasons
                )
                for index, reasons in sorted(chain.failures.items())
            ]
            return "\nAPPLY FAILED: " + "\n".join(failures)
        if chain.running is None:
            return " The operator chain leaves the file absent."
        syntax_status, errors = self._session.check_syntax(chain.running)
        if syntax_status == "unsupported":
            return " Syntax checking is unavailable for this file type."
        if syntax_status == "unparseable_base":
            return " The group base does not parse; differential syntax checking does not apply."
        if syntax_status == "error" and errors:
            _, line, text = errors[0]
            lines = chain.running.splitlines()
            quote = (
                f" Line {line} reads: {lines[line - 1].rstrip()}"
                if 1 <= line <= len(lines)
                else ""
            )
            snippet = ""
            if 1 <= line <= len(lines):
                lo = max(1, line - 3)
                hi = min(len(lines), line + 3)
                context_lines = "\n".join(
                    f"      {n} | {lines[n - 1].rstrip()}" for n in range(lo, hi + 1)
                )
                snippet = f"\nMerged context around line {line}:\n{context_lines}"
            return (
                f" WARNING: the merged result no longer parses — {text}.{quote} "
                f"Fix the payload.{snippet}"
            )
        regressions = coverage_regressions(
            self._session.initial_operators,
            self._session.get_updated_operators(),
            chain.noop_indices,
        )
        if regressions:
            return "\nCoverageRegression: " + "; ".join(regressions)
        ranges = chain.added_ranges[op_index]
        summary_parts: list[str] = []
        if len(chain.added_ranges) > 1:
            other_spans = []
            for idx, spans in enumerate(chain.added_ranges):
                if idx == op_index or not spans:
                    continue
                lo = min(s[0] for s in spans)
                hi = max(s[1] for s in spans)
                other_spans.append(
                    f"#{idx}: L{lo}" if lo == hi else f"#{idx}: L{lo}-{hi}"
                )
            if other_spans:
                summary_parts.append(
                    "Other operators landed at: " + ", ".join(other_spans) + "."
                )
        summary_parts.append(
            f"All {self._session.operator_count} operator(s) resolved without apply errors "
            "and parse; full static checks run automatically at turn end "
            "(do not call viewcode to inspect edits — viewcode does not show unsubmitted edits)."
        )
        ready_note = "\n" + " ".join(summary_parts)
        if not ranges:
            return " The merged result parses." + ready_note
        start, end = ranges[0]
        lines = chain.running.splitlines()
        preview = "\n".join(
            f"      {n} | {lines[n - 1].rstrip()}"
            for n in range(
                max(1, start - 5), min(len(lines), min(end + 5, start + 45)) + 1
            )
        )
        return (
            f" The merged result parses; operator #{op_index} now lands at lines {start}-{end}:\n"
            f"{preview}{ready_note}"
        )

    def finish_task(
        self,
        summary: str = "",
        status: Literal["completed", "blocked"] = "completed",
        adaptation_findings: str = "",
    ) -> str:
        """Submit an unedited operator group, or report unresolved intent.

        Valid edit turns auto-run full static checks and submit on pass, so
        status=completed is normally needed only to submit an unedited group.
        Completed submissions chain-apply the CURRENT operators and run the
        full static checks plus edited-no-op coverage checks. Failure returns
        diagnostics and keeps the session open. Passing checks accepts this
        candidate and ends the session; no historical candidate is retained.
        Blocked completion requires unresolved intent and evidence in summary.
        Review upstream intent coverage before calling this tool.

        Args:
            summary: Changes and intent coverage, or unresolved intent and evidence.
            status: completed to submit, blocked to end without an accepted repair.
            adaptation_findings: Blocked-only plain-text notes naming affected
                operator indices, target definitions, required change, and
                inspected code locations/excerpts. These are unverified findings.
        """
        if status not in ("completed", "blocked"):
            return "ERROR: status must be completed or blocked."
        if self.terminal_output is not None and not (
            status == "blocked" and self.budget_exceeded and not self.summary
        ):
            return "ERROR: the task has already ended."
        findings_text = adaptation_findings.strip()
        if status == "blocked":
            if not summary.strip():
                return "ERROR: describe unresolved intent and supporting evidence in summary."
            if self._is_budget_expired():
                self.budget_exceeded = True
            self.blocker = self.summary = summary
            self.adaptation_findings = findings_text
            self.terminal_output = f"Repair blocked: {summary}"
            return self.terminal_output
        if findings_text:
            return "ERROR: adaptation findings are only accepted with status=blocked."
        if self._session.operator_count == 0:
            return "SUBMISSION FAILED: the operator group is empty."
        return self._try_submit_current_group(summary=summary)

    def _try_submit_current_group(
        self,
        *,
        summary: str,
        failure_prefix: str = "",
    ) -> str:
        """Run cached group checks and accept on pass or return failure diagnostics."""
        try:
            ordered, res = self._session.check_current_group()
        except CheckerError as exc:
            self.checker_error = exc
            raise
        regressions = coverage_regressions(
            self._session.initial_operators, ordered, res.noop_indices
        )
        if not res.failures and not regressions and res.ok:
            return self._accept_submission(ordered, res, summary=summary)
        failure_msg = self._format_submission_failure(ordered, res, regressions)
        if failure_prefix:
            failure_msg = f"{failure_prefix}\n{failure_msg}"
        return self._fail_or_expire(failure_msg)

    def _accept_submission(
        self,
        ordered: list[SemanticOperator],
        res,
        *,
        summary: str,
    ) -> str:
        """Freeze the passing candidate as the accepted submission and end the session."""
        file_path = self._session.file_path
        noop_note = (
            f"\n({len(res.noop_indices)} operator(s) leave the file unchanged.)"
            if res.noop_indices
            else ""
        )
        self._session.mark_submitted(ordered, res)
        self.summary = summary
        self.terminal_output = (
            f"GROUP OK: current operators accepted on {file_path}. "
            f"Group static checks: {res.check_status}. "
            "Coverage check passed. Submitted." + noop_note
        )
        log_finish_task.debug("submitted current operator group on {}", file_path)
        return self.terminal_output

    def _format_submission_failure(
        self,
        ordered: list[SemanticOperator],
        res,
        regressions: list[str],
    ) -> str:
        """Render apply, coverage-regression, or check-chain failure diagnostics."""
        file_path = self._session.file_path
        status_note = "\n" + render_execution_status(
            ordered, res.applications, res.check_status
        )
        noop_note = (
            f"\n({len(res.noop_indices)} operator(s) leave the file unchanged.)"
            if res.noop_indices
            else ""
        )
        if res.failures:
            lines = [
                f"APPLY FAILED: {len(res.failures)} of {len(ordered)} operator(s) on {file_path} could not apply:"
            ]
            for index, reasons in sorted(res.failures.items()):
                lines.append(
                    f"  operator #{index} (id={op_id(ordered[index])}): "
                    + "; ".join(
                        f"[{reason.reason_type}] {reason.detail}" for reason in reasons
                    )
                )
                for reason in reasons:
                    lines.extend(f"  {line}" for line in render_reason_lines(reason))
            return "\n".join(lines) + noop_note + status_note
        if regressions:
            return (
                "GROUP GATE FAILED: CoverageRegression — edited operators became no-ops:\n"
                + "\n".join(f"  {message}" for message in regressions)
                + status_note
            )
        lines = [
            f"GROUP GATE FAILED: the merged result on {file_path} has "
            f"{len(res.violations)} violation(s):"
        ]
        for owner, violations in sorted(res.per_op_violations.items()):
            label = (
                f"operator #{owner} (id={op_id(ordered[owner])})"
                if owner >= 0
                else "group-level (unattributed)"
            )
            for kind, ln, text in violations:
                lines.append(f"  [{label}] line {ln}: [{kind}] {text}")
                quote = merged_line_quote(res.final_content, ln)
                if quote is not None:
                    lines.append(f"      {quote}")
            if owner < 0 and violations:
                lines.append(f"      {UNATTRIBUTED_LINES_NOTE}")
                if any(kind in EXISTENCE_CATEGORIES for kind, _, _ in violations):
                    lines.append(f"      {EXISTENCE_MISMATCH_GUIDANCE}")
        return "\n".join(lines) + noop_note + status_note

    def _cheap_precheck_passes(self) -> bool:
        """Whether all operators apply without syntax errors or coverage regressions."""
        chain = self._session.apply_current_chain()
        if chain.failures:
            return False
        if chain.running is not None:
            syntax_status, _ = self._session.check_syntax(chain.running)
            if syntax_status == "error":
                return False
        return not coverage_regressions(
            self._session.initial_operators,
            self._session.get_updated_operators(),
            chain.noop_indices,
        )

    def post_turn_check(self, executed_calls: list[object]) -> str | None:
        """Run full group checks once at turn end after valid edits, stopping on pass."""
        if (
            self.terminal_output is not None
            or self._is_budget_expired()
            or self._session.operator_count == 0
        ):
            return None
        last_edit = -1
        last_finish = -1
        for idx, call in enumerate(executed_calls):
            name = getattr(getattr(call, "function", None), "name", "")
            if name == "finish_task":
                last_finish = idx
            elif (
                name == "edit_operator"
                and getattr(call, "error", None) is None
                and str(getattr(call, "result", "") or "").startswith("OK:")
            ):
                last_edit = idx
        if last_edit <= last_finish or not self._cheap_precheck_passes():
            return None
        return self._try_submit_current_group(
            summary="Auto-submitted after all operators applied and passed group checks.",
            failure_prefix=(
                "AUTOMATIC POST-TURN CHECK FAILED (already checked; fix the violations "
                "below or call finish_task(status='blocked', ...) if blocked):"
            ),
        )


__all__ = ["OperatorAdapterToolkit"]
