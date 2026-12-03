"""Pure operator-group edit session."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from backops.core.agents.tools import safe_join
from backops.core.execution.executor import (
    ChainState,
    Executor,
    GroupApplyResult,
    Violation,
)
from backops.core.models import MoveOperator, SemanticOperator

_CONTEXT_FIELDS = frozenset({"pre_context", "post_context"})
_MOVE_CONTEXT_FIELDS = frozenset({"dest_pre_context", "dest_post_context"})


@dataclass(frozen=True)
class EditOutcome:
    """Result of validating and applying one atomic operator edit."""

    error: str | None = None
    no_change: bool = False
    notes: list[str] = field(default_factory=list)
    old_code_found: bool | None = None


def _first_nonblank_line(text: str) -> str:
    return next((line.strip() for line in text.splitlines() if line.strip()), "")


def _last_nonblank_line(text: str) -> str:
    return next(
        (line.strip() for line in reversed(text.splitlines()) if line.strip()), ""
    )


def _context_overlaps_old_code(which: str, context_content: str, old_code: str) -> bool:
    """Whether the context's edge line is also old_code's edge line.

    A context sharing a boundary line with old_code shrinks the bounded region
    by that line, so the replace can never match.
    """
    if not old_code.strip():
        return False
    if which == "pre":
        return _last_nonblank_line(context_content) == _first_nonblank_line(old_code)
    return _first_nonblank_line(context_content) == _last_nonblank_line(old_code)


def _insert_unpositionable(candidate: SemanticOperator) -> bool:
    """Whether an insert has no context on either side.

    Refusing the edit here beats discovering the dead end later.
    """
    return not (
        candidate.text.pre_context.strip() or candidate.text.post_context.strip()
    )


class OperatorEditSession:
    """In-memory state machine for editing and validating a file's operator group."""

    def __init__(
        self,
        *,
        operators: Sequence[SemanticOperator],
        file_content: str | None,
        file_path: str,
        executor: Executor,
    ) -> None:
        self._initial_operators = [op.model_copy(deep=True) for op in operators]
        self._operators = [op.model_copy(deep=True) for op in operators]
        self._submitted_operators: list[SemanticOperator] | None = None
        self._accepted_result: GroupApplyResult | None = None
        self._cached_check: tuple[list[SemanticOperator], GroupApplyResult] | None = (
            None
        )
        self._file_content = file_content
        self._file_path = file_path
        self._executor = executor

    @property
    def file_path(self) -> str:
        return self._file_path

    @property
    def project_path(self) -> Path | None:
        return self._executor.project_path

    @property
    def operator_count(self) -> int:
        return len(self._operators)

    @property
    def initial_operators(self) -> list[SemanticOperator]:
        return [op.model_copy(deep=True) for op in self._initial_operators]

    def get_updated_operators(self) -> list[SemanticOperator]:
        """Current candidates for diagnostics; this accessor does not accept them."""
        return [op.model_copy(deep=True) for op in self._operators]

    @property
    def submitted_operators(self) -> list[SemanticOperator] | None:
        if self._submitted_operators is None:
            return None
        return [op.model_copy(deep=True) for op in self._submitted_operators]

    @property
    def accepted_result(self) -> GroupApplyResult | None:
        """The submit-gate verdict frozen with :meth:`mark_submitted`."""
        return self._accepted_result

    @property
    def has_changes(self) -> bool:
        return self._operators != self._initial_operators

    def oor_error(self, op_index: int) -> str:
        return (
            f"ERROR: op_index {op_index} out of range (0..{len(self._operators) - 1}). "
            f"The group has {len(self._operators)} operator(s)."
        )

    def resolve_read_target(
        self, path: str | None
    ) -> tuple[str, str, bool, str | None]:
        """``(content, display_path, cross_file, error)`` for an optional ``path``."""
        own = self._file_path
        if not path or os.path.normpath(path) == os.path.normpath(own):
            if self._file_content is None:
                return (
                    "",
                    own,
                    False,
                    f"ERROR: {own} does not exist in the target tree.",
                )
            return self._file_content, own, False, None
        full_path = (
            safe_join(self._executor.project_path, path)
            if self._executor.project_path is not None
            else None
        )
        if full_path is None or not full_path.is_file():
            return (
                "",
                path,
                True,
                f"ERROR: {path} does not exist in the current worktree.",
            )
        return (
            full_path.read_text(encoding="utf-8", errors="ignore"),
            path,
            True,
            None,
        )

    def prefix_content(self, op_index: int) -> tuple[str | None, int, int]:
        """``(content op N applies against, failed predecessors, no-op predecessors)``."""
        if op_index == 0:
            return self._file_content, 0, 0
        chain = self._executor.apply_chain(
            self._file_content, self.get_updated_operators()[:op_index]
        )
        return chain.running, len(chain.failures), len(chain.noop_indices)

    def apply_edit(self, op_index: int, changes: dict[str, str]) -> EditOutcome:
        """Atomically validate and apply *changes* to operator *op_index*."""
        if not 0 <= op_index < len(self._operators):
            return EditOutcome(error=self.oor_error(op_index))
        if not changes:
            return EditOutcome(
                error="ERROR: changes must contain at least one operator field."
            )
        original = self._operators[op_index]
        is_move = isinstance(original, MoveOperator)
        allowed = set(_CONTEXT_FIELDS)
        if original.op_type == "delete_file":
            allowed = set()
        elif original.op_type == "create_file":
            allowed = {"new_code"}
        elif original.op_type == "insert":
            allowed.add("new_code")
        elif original.op_type == "delete":
            allowed.add("old_code")
        else:
            allowed.update({"old_code", "new_code"})
        if is_move:
            allowed.update(_MOVE_CONTEXT_FIELDS)
        unknown = set(changes) - allowed
        if unknown:
            return EditOutcome(
                error=(
                    f"ERROR: operator #{op_index} ({original.op_type}) has no editable field(s) "
                    f"{', '.join(sorted(unknown))}; allowed: {', '.join(sorted(allowed)) or 'none'}."
                )
            )
        if any(not value.strip() for value in changes.values()):
            return EditOutcome(error="ERROR: replacement values must not be empty.")
        if (
            is_move
            and {"old_code", "new_code"} <= changes.keys()
            and changes["old_code"] != changes["new_code"]
        ):
            return EditOutcome(
                error="ERROR: a move carries one block; old_code and new_code must agree."
            )

        candidate = original.model_copy(deep=True)
        updates = dict(changes)
        if is_move and ("old_code" in updates or "new_code" in updates):
            block = (
                updates["old_code"] if "old_code" in updates else updates["new_code"]
            )
            updates["old_code"] = updates["new_code"] = block

        for field_name, content in updates.items():
            setattr(
                candidate if field_name in _MOVE_CONTEXT_FIELDS else candidate.text,
                field_name,
                content,
            )

        changed_context = set(updates) & (_CONTEXT_FIELDS | _MOVE_CONTEXT_FIELDS)
        if changed_context:
            prefix, failed, noop = self.prefix_content(op_index)
            if prefix is None:
                return EditOutcome(
                    error=f"ERROR: operator #{op_index} applies against a file that does not exist; fix its predecessors first."
                )
            for field_name in sorted(changed_context):
                content = getattr(
                    candidate if field_name in _MOVE_CONTEXT_FIELDS else candidate.text,
                    field_name,
                )
                if content.strip() not in prefix:
                    return EditOutcome(
                        error=(
                            f"ERROR: {field_name} does not appear in the content operator #{op_index} applies against "
                            f"({failed} failed and {noop} no-op predecessors skipped). Use viewcode(op_index={op_index})."
                        )
                    )

        for field_name in _CONTEXT_FIELDS:
            if field_name in updates or "old_code" in updates:
                context = getattr(candidate.text, field_name)
                if _context_overlaps_old_code(
                    field_name.removesuffix("_context"),
                    context,
                    candidate.text.old_code,
                ):
                    return EditOutcome(
                        error=f"ERROR: {field_name} overlaps old_code; context must sit outside the replaced block."
                    )

        if candidate.op_type == "insert" and _insert_unpositionable(candidate):
            return EditOutcome(
                error=(
                    "ERROR: an insert with no context on either side "
                    "can never resolve; provide at least one context "
                    "line copied verbatim from the target (see viewcode / the Locate "
                    "Guidance candidate regions)."
                )
            )

        if candidate == original:
            return EditOutcome(no_change=True)

        self._operators[op_index] = candidate
        old_code_found: bool | None = None
        if "old_code" in updates:
            prefix, _, _ = self.prefix_content(op_index)
            old_code_found = (
                prefix is not None and candidate.text.old_code.strip() in prefix
            )
        return EditOutcome(old_code_found=old_code_found)

    def apply_current_chain(self) -> ChainState:
        """Chain-apply the current candidate operators without running checks."""
        return self._executor.apply_chain(self._file_content, self._operators)

    def check_syntax(self, updated_content: str) -> tuple[str, list[Violation]]:
        """Run differential syntax checks between the group base and *updated_content*."""
        return self._executor.check_syntax(
            self._file_path, self._file_content or "", updated_content
        )

    def check_current_group(self) -> tuple[list[SemanticOperator], GroupApplyResult]:
        """Chain-apply and run full static checks on the current candidate operators."""
        ordered = self.get_updated_operators()
        if self._cached_check is not None and self._cached_check[0] == ordered:
            return ordered, self._cached_check[1]
        result = self._executor.check_operator_group(self._file_content, ordered)
        self._cached_check = ([op.model_copy(deep=True) for op in ordered], result)
        return ordered, result

    def mark_submitted(
        self, operators: list[SemanticOperator], result: GroupApplyResult
    ) -> None:
        """Freeze *operators* and their submit-gate verdict as the accepted submission.

        The verdict travels with the frozen operators so the pipeline can
        adopt the submission without re-running the checks; nothing can
        change between here and that adoption (edits are refused once
        submitted, and the operators are in-memory copies).
        """
        self._submitted_operators = [op.model_copy(deep=True) for op in operators]
        self._accepted_result = result


__all__ = ["EditOutcome", "OperatorEditSession"]
