"""Per-run scaffolding types for the Backops pipeline (state, stage config, input contract)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, ClassVar, Mapping, Protocol, Sequence

from backops.core.models import (
    CodeSnapshot,
    NoopRecord,
    SemanticOperator,
    StageSpan,
)
from shared.llm.usage import TokenUsage

TargetFileProvider = Callable[[list[str]], Mapping[str, str]]


@dataclass
class GroupTelemetry:
    token_usage_details: TokenUsage = field(default_factory=TokenUsage)
    llm_used: bool = False
    repair_attempted: bool = False
    repair_failures: int = 0
    repair_tokens: int | float = 0
    repair_summaries: list[str] = field(default_factory=list)
    rewrite_attempted: bool = False
    rewrite_succeeded: bool = False
    rewrite_failures: int = 0
    rewrite_tokens: int | float = 0
    rewrite_summary: str = ""

    def add_rewrite_summary(self, text: str) -> None:
        if text:
            self.rewrite_summary = (
                f"{self.rewrite_summary}\n{text}" if self.rewrite_summary else text
            )


@dataclass
class RunState:
    """Mutable accumulation shared by one operator-pipeline run's methods.

    ``current_snapshot`` is replaced on every committed change; every other
    container is mutated in place.
    """

    base_snapshot: CodeSnapshot
    current_snapshot: CodeSnapshot
    requested_paths: list[str] = field(default_factory=list)
    applied_ops: list[SemanticOperator] = field(default_factory=list)
    failed_ops: list[SemanticOperator] = field(default_factory=list)
    resolving_stage_map: dict[str, str] = field(default_factory=dict)
    # Operator id -> why it was recorded as ``skipped_noop``.
    noop_records: dict[str, NoopRecord] = field(default_factory=dict)
    telemetry: GroupTelemetry = field(default_factory=GroupTelemetry)
    diverted: dict[str, str] = field(default_factory=dict)
    stage_spans: list[StageSpan] = field(default_factory=list)


class PipelineInput(Protocol):
    """Minimal input contract consumed by ``BackopsPipeline``."""

    instance_id: str
    source_patch: str
    source_commit: str | None
    ecosystem: str


@dataclass(frozen=True)
class StageConfig:
    """Enabled/disabled pipeline stages for selective or deterministic-only runs."""

    file_remapper: bool = True
    dependency_order: bool = True
    executor: bool = True
    check_chain: bool = True
    operator_adapter: bool = True
    file_adapter: bool = True

    VALID_STAGES: ClassVar[frozenset[str]] = frozenset(
        {
            "dependency_order",
            "file_remapper",
            "executor",
            "check_chain",
            "operator_adapter",
            "file_adapter",
        }
    )

    @classmethod
    def from_disabled(
        cls, disabled_stages: set[str] | frozenset[str] | Sequence[str] | None = None
    ) -> StageConfig:
        raw = frozenset(disabled_stages or ())
        unknown = raw - cls.VALID_STAGES
        if unknown:
            raise ValueError(
                f"Unknown disabled_stages: {unknown}. "
                f"Valid stages: {sorted(cls.VALID_STAGES)}"
            )
        return cls(**{stage: stage not in raw for stage in cls.VALID_STAGES})

    @property
    def disabled_stages(self) -> frozenset[str]:
        return frozenset(
            stage for stage in self.VALID_STAGES if not getattr(self, stage)
        )


class NoopFileRemapper:
    """Drop-in FilePathRemapper when ``StageConfig.file_remapper`` is False."""

    def __init__(self, project_path: Path) -> None:
        self._project_path = project_path
        self.token_usage = 0
        self.token_usage_details = TokenUsage()
        self.llm_called = False

    def remap(
        self, operators: list[SemanticOperator], source_commit: str | None = None
    ) -> list[SemanticOperator]:
        return operators

    def path_exists(self, path: str) -> bool:
        return (self._project_path / path).exists()

    def locator_findings(self, missing_path: str) -> str | None:
        return None

    def decision_status(self, missing_path: str) -> str | None:
        return None
