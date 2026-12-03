"""Shared semantic model contracts for Backops."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Sequence
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator


class BackopsModel(BaseModel):
    """Base model with strict extra-field rejection."""

    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------


class TextLevel(BackopsModel):
    """Text of one operator edit, as matched against the target file."""

    old_code: str = ""  # code to replace/delete (empty for insert)
    new_code: str = ""  # replacement/insertion payload (empty for delete)
    pre_context: str = ""  # context before the edit
    post_context: str = ""  # context after the edit


class OperatorAnchor(BackopsModel):
    """Pre-image line range frozen at operator extraction time for GumTree locate.

    ``old_line_start``/``old_line_end`` are derived from the hunk structure
    (``@@`` header line numbers plus ``" "``/``"-"`` line advance), never from
    text matching, so a context-growth seam cannot invalidate them.  ``None``
    anchor (no tree-sitter parser, unreadable pre-image, move and lifecycle
    operators) is a declared absence: locate falls back to context matching.
    """

    old_line_start: int  # 1-based first pre-image line of the source region
    old_line_end: int  # 1-based last pre-image line (inclusive)


class SemanticOperator(BackopsModel):
    """One edit extracted from a diff hunk.

    ``stable_id`` never changes across repair, so it keys lookup and
    telemetry.  Construct operators via :func:`make_operator`.
    """

    file_path: str
    text: TextLevel

    # The full parent hunk (``@@`` header plus all lines) the operator came
    # from, shown to the repair agent.  Empty for operators not extracted from a hunk.
    source_hunk: str = ""

    # Pre-image line-range anchor (extraction-time); see OperatorAnchor.
    anchor: OperatorAnchor | None = None

    stable_id: UUID = Field(default_factory=uuid4)

    def validate_payload(self) -> None:
        raise NotImplementedError(
            f"{type(self).__name__} must implement validate_payload()"
        )

    @model_validator(mode="after")
    def _validate_op_payload(self) -> SemanticOperator:
        self.validate_payload()
        return self


class ReplaceOperator(SemanticOperator):
    """Replace ``old_code`` with ``new_code`` inside a bounded region.

    Either side may be blank lines only (``""`` is one blank line): a
    change that puts code where a blank line was, a blank line where code
    was, or a different number of blank lines.
    """

    op_type: Literal["replace"] = "replace"

    def validate_payload(self) -> None:
        """Any two sides are valid; equal sides change nothing and the
        executor reports a no-op."""


class InsertOperator(SemanticOperator):
    """Insert ``new_code`` next to its context.

    Context may both be empty (a hunk without context lines); such an insert
    never resolves deterministically and goes to repair. ``new_code`` may be
    blank lines only: the change adds blank lines.
    """

    op_type: Literal["insert"] = "insert"

    def validate_payload(self) -> None:
        """Any ``new_code`` is valid: text, or blank lines only."""


class DeleteOperator(SemanticOperator):
    """Delete ``old_code`` from a bounded region; blank lines only is allowed."""

    op_type: Literal["delete"] = "delete"

    def validate_payload(self) -> None:
        if self.text.new_code.strip():
            raise ValueError("delete operators must not provide new_code")


class MoveOperator(SemanticOperator):
    """Relocate one block within a file.

    ``old_code == new_code`` (one block, so form adaptation applies to both
    halves).  ``pre_context``/``post_context`` bracket the origin region;
    ``dest_pre_context``/``dest_post_context`` bracket the destination.  Both
    regions resolve against the base content and are spliced at once.
    """

    op_type: Literal["move"] = "move"

    dest_pre_context: str = ""
    dest_post_context: str = ""

    def validate_payload(self) -> None:
        old_code = self.text.old_code.strip()
        if not old_code:
            raise ValueError("move operators require non-empty old_code")
        if old_code != self.text.new_code.strip():
            raise ValueError("move operators require old_code == new_code (one block)")
        if not self.dest_pre_context.strip():
            raise ValueError("move operators require a non-empty dest_pre_context")
        if not self.dest_post_context.strip():
            raise ValueError("move operators require a non-empty dest_post_context")


class DeleteFileOperator(SemanticOperator):
    """Delete a whole file (``+++ /dev/null``); carries no text."""

    op_type: Literal["delete_file"] = "delete_file"

    def validate_payload(self) -> None:
        if not self.file_path.strip():
            raise ValueError("delete_file operators require a file_path")


class CreateFileOperator(SemanticOperator):
    """Create a file (``--- /dev/null``); ``text.new_code`` is the full content."""

    op_type: Literal["create_file"] = "create_file"

    def validate_payload(self) -> None:
        if not self.file_path.strip():
            raise ValueError("create_file operators require a file_path")
        if not self.text.new_code.strip():
            raise ValueError("create_file operators require non-empty new_code")


_OPERATOR_CLASSES: dict[str, type[SemanticOperator]] = {
    "replace": ReplaceOperator,
    "insert": InsertOperator,
    "delete": DeleteOperator,
    "move": MoveOperator,
    "delete_file": DeleteFileOperator,
    "create_file": CreateFileOperator,
}


def make_operator(op_type: str, **kwargs: object) -> SemanticOperator:
    """Construct the operator subclass for *op_type*; ``ValueError`` if unknown."""
    cls = _OPERATOR_CLASSES.get(op_type)
    if cls is None:
        raise ValueError(f"unknown op_type: {op_type!r}")
    return cls(**kwargs)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Execution results
# ---------------------------------------------------------------------------


NoopEvidence = Literal["file_state", "text_match", "agent_summary"]
NoopSource = Literal[
    "executor",
    "file_adapter_no_changes_needed",
    "file_adapter_no_corresponding_file",
]


class NoopRecord(BackopsModel):
    """Why one operator ended as ``skipped_noop``, and what backs that claim.

    ``source`` is the pipeline step that declared the skip. ``evidence`` is
    what was checked for it: ``file_state`` when the pipeline itself saw the
    file absent, byte-identical to the created content, or unchanged after the
    edit applied; ``text_match`` when the only grounds are a
    whitespace-insensitive payload match near the context or anchor;
    ``agent_summary`` when only the FileAdapter agent's free-text summary
    supports the skip. ``file_state`` skips are the independently verified ones.
    """

    operator_id: str
    file_path: str
    source: NoopSource
    evidence: NoopEvidence
    detail: str = ""


class FailureReason(BackopsModel):
    """One structured failure reason produced by the Executor.

    ``existence_violation`` / ``syntax_error`` come from the group check on the
    merged file, ``compile_error`` from the kernel object-compile gate; ``items``
    then lists each ``{"kind", "line", "text"}``. ``noop_apply`` means applying
    the operator leaves the file unchanged. ``dest_*`` reasons concern a move's
    destination region.
    """

    reason_type: Literal[
        "context_not_found",
        "context_mismatch",
        "context_ambiguous",
        "old_code_mismatch",
        "old_code_ast_mismatch",
        "delete_target_absent",
        "dest_context_not_found",
        "dest_inside_origin",
        "file_missing",
        "file_exists",
        "noop_apply",
        "existence_violation",
        "syntax_error",
        "compile_error",
    ]
    detail: str = ""
    ast_diff_tokens: list[dict[str, str]] = Field(default_factory=list)
    region_content: str = ""
    items: list[dict[str, Any]] = Field(default_factory=list)


class CodeSnapshot(BackopsModel):
    """In-memory speculative file snapshot."""

    files: dict[str, str]

    def fork(self) -> CodeSnapshot:
        return self.model_copy(deep=True)


class ValidationFeedback(BackopsModel):
    """Structured validator output."""

    error_type: Literal[
        "structural_error",
        "file_adapter_exhausted",
        "compile_error",
    ]
    error_detail: str


class OperatorTelemetry(BackopsModel):
    """Per-operator outcome."""

    operator_id: str
    file_path: str
    resolving_stage: Literal[
        "",
        "deterministic_execution",
        "operator_adapter",
        "file_adapter",
        "skipped_noop",
        "unresolved",
    ] = ""


class StageSpan(BackopsModel):
    """Base-coordinate line span modified by one pipeline stage.

    ``base_start``/``base_end`` are 1-based inclusive line numbers of the BASE
    target file (matching unified-diff ``DiffHunk.base_interval``): ``(0, 0)``
    for a created file, ``(n, n + 1)`` for a pure insertion after base line
    ``n``, and ``(i1 + 1, i2)`` for a replacement or deletion.
    """

    file_path: str
    stage: Literal[
        "direct_apply",
        "deterministic_execution",
        "operator_adapter",
        "file_adapter",
        "checkpatch_fix",
    ]
    base_start: int = 0
    base_end: int = 0


class CoverageEntry(BackopsModel):
    """Per-source-patch-file coverage verdict (see ``execution.coverage``)."""

    source_path: str
    target_path: str
    change_kind: Literal["modify", "create", "delete"] = "modify"
    status: Literal["covered", "justified", "uncovered"]
    detail: str = ""
    has_failed_ops: bool = False


class PatchOutput(BackopsModel):
    """Final patch result emitted by the Backops pipeline."""

    unified_diff: str
    success: bool
    applied_operators: Sequence[SemanticOperator]
    applied_operator_ids: list[str] = Field(default_factory=list)
    skipped_operators: Sequence[SemanticOperator] = ()
    validation_errors: list[ValidationFeedback]
    total_operator_count: int = 0
    executor_applied_count: int = 0
    executor_skipped_count: int = 0
    # Total tokens across all stages (remapper + operator_adapter + file_adapter)
    token_usage: int | float = 0
    token_usage_details: dict[str, int | None] = Field(default_factory=dict)
    llm_used: bool = False
    remapper_token_usage: int | float = 0
    repair_token_usage: int | float = 0
    repair_attempted: bool = False
    repair_succeeded: bool = False
    repair_summary: str = ""
    validation_error_type: str = ""
    direct_apply_attempted: bool = False
    direct_apply_succeeded: bool = False
    operator_telemetry: list[OperatorTelemetry] = Field(default_factory=list)
    rewrite_attempted: bool = False
    rewrite_succeeded: bool = False
    rewrite_summary: str = ""
    rewrite_token_usage: int | float = 0
    coverage_report: list[CoverageEntry] = Field(default_factory=list)
    unchecked_files: list[str] = Field(default_factory=list)
    # Base-coordinate stage spans consumed by offline attribution.
    stage_spans: list[StageSpan] = Field(default_factory=list)
    # One record per operator whose resolving stage is ``skipped_noop``.
    noop_records: list[NoopRecord] = Field(default_factory=list)
    # ``noop_records`` entries whose evidence is ``file_state``.
    verified_noop_count: int = 0


class SubmittedGroupResult(BackopsModel):
    """Verdict the operator submit gate froze together with its accepted operators.

    Produced only by a submission that passed the apply, coverage-regression
    and chain checks in ``finish_task``; the pipeline adopts this record
    instead of re-running those checks.
    """

    final_content: str | None = None
    noop_indices: list[int] = Field(default_factory=list)
    # Operator id -> evidence for each entry of ``noop_indices``.
    noop_evidence: dict[str, NoopEvidence] = Field(default_factory=dict)


class OperatorAdapterResult(BackopsModel):
    """Current repair candidate and attempt report; no error means explicitly submitted.

    Failed attempts carry the current operators only as diagnostic context.
    The pipeline must not accept them, even if a static recheck would pass.
    An accepted submission carries its submit-gate verdict in
    ``submitted_result``; the pipeline adopts the pair only when ``error``
    is ``None`` (the one condition the submit gate cannot see).
    """

    operators: list[SemanticOperator]
    token_usage: int | float = 0
    error: str | None = None
    summary: str = ""
    adaptation_findings: str = ""
    budget_exceeded: bool = False
    submitted_result: SubmittedGroupResult | None = None


class FileAdapterContext(BackopsModel):
    """Context passed to FileAdapter for file-level rewrite."""

    project_path: Path
    file_path: str
    original_content: str
    current_content: str
    skipped_operators: list[SemanticOperator] = Field(default_factory=list)
    skip_reasons: dict[str, str] = Field(default_factory=dict)
    upstream_patch: str = ""
    source_commit: str | None = None
    source_preimage: str | None = None
    commit_message: str = ""
    create_mode: bool = False
    # Corresponding-file mode: the source patch modifies ``file_path`` but no file
    # exists there in the target tree — the agent locates the corresponding
    # file and applies the change to it; its first edit locks the target.
    corresponding_file_mode: bool = False
    # Original execution diagnostics and program-recorded repair outcome.
    repair_attempted: bool = False
    repair_budget_exceeded: bool = False
    operator_repair_summary: str = ""
    operator_repair_error: str | None = None
    adaptation_findings: str = ""
    routing_reason: str = ""
    failure_context: str = ""
    operator_statuses: dict[str, str] = Field(default_factory=dict)
    operator_repair_candidate_summary: str = ""
    partial_repair_committed: bool = False
    prior_subset_committed: bool = False
    # Corresponding-file mode only: raw locator record. The prompt includes
    # retrieval evidence and code reads, excluding model mapping decisions.
    locator_findings: str = ""


class FileAdapterResult(BackopsModel):
    """A submitted source-file set, a no-edit confirmation, or an unsuccessful attempt."""

    success: bool
    target_path: str | None = None
    files: dict[str, str] = Field(default_factory=dict)
    summary: str = ""
    error: str = ""
    no_corresponding_file: bool = False
    no_changes_needed: bool = False
    budget_exceeded: bool = False
    token_usage: int | float = 0

    @model_validator(mode="after")
    def require_submitted_file_set(self) -> FileAdapterResult:
        if self.no_corresponding_file and self.no_changes_needed:
            raise ValueError(
                "no_corresponding_file and no_changes_needed are mutually exclusive"
            )
        if self.no_corresponding_file or self.no_changes_needed:
            if not self.success or self.target_path is not None or self.files:
                raise ValueError(
                    "No-edit FileAdapter result requires success=True and no file updates"
                )
        elif self.success:
            if not self.target_path or set(self.files) != {self.target_path}:
                raise ValueError(
                    "Successful FileAdapter result requires exactly target_path in files"
                )
        elif self.target_path is not None or self.files:
            raise ValueError(
                "Unsuccessful FileAdapter result cannot contain file updates"
            )
        return self


__all__ = [
    "OperatorAdapterResult",
    "FileAdapterContext",
    "FileAdapterResult",
    "BackopsModel",
    "CodeSnapshot",
    "CoverageEntry",
    "CreateFileOperator",
    "DeleteFileOperator",
    "DeleteOperator",
    "FailureReason",
    "InsertOperator",
    "MoveOperator",
    "OperatorAnchor",
    "OperatorTelemetry",
    "StageSpan",
    "PatchOutput",
    "ReplaceOperator",
    "SemanticOperator",
    "TextLevel",
    "ValidationFeedback",
    "NoopRecord",
    "make_operator",
]
