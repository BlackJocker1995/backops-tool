"""Bounded evidence readers and validated decisions for one retrieval result."""

from __future__ import annotations

import json
from functools import wraps
from time import perf_counter
from typing import Literal

from agno.tools import Toolkit
from loguru import logger
from pydantic import BaseModel, ConfigDict

from backops.core.locator.path_resolver import RetrievalResult

TOOL_CALL_LIMIT = 30
_READ_CHAR_LIMIT = 8000
log = logger.bind(component="Pipeline.Remap")


class _MappingEvidence(BaseModel):
    """Exact evidence fields exposed to strict-schema model providers."""

    model_config = ConfigDict(extra="forbid", strict=True)
    candidate_id: str
    start_line: int
    end_line: int


def _logged_tool(function):
    @wraps(function)
    def invoke(self, *args, **kwargs):
        started = perf_counter()
        parameter_json = json.dumps(
            {"args": args, **kwargs},
            ensure_ascii=False,
            default=lambda item: item.model_dump(mode="json"),
        )
        parameters = json.loads(parameter_json)
        log.info(
            "remap tool start | tool={} parameters={}",
            function.__name__,
            parameter_json[:1000],
        )
        result = ""
        try:
            if self.tool_calls >= TOOL_CALL_LIMIT:
                result = "ERROR: total tool-call budget exhausted"
            else:
                self.tool_calls += 1
                result = function(self, *args, **kwargs)
            return result
        finally:
            elapsed = perf_counter() - started
            self.tool_seconds += elapsed
            self.call_journal.append(
                {
                    "tool": function.__name__,
                    "parameters": parameters,
                    "elapsed_seconds": elapsed,
                    "result_chars": len(result),
                    "result": result[:1000],
                    "journal_result_truncated": len(result) > 1000,
                }
            )
            log.info(
                "remap tool end | tool={} elapsed_s={:.6f} result_chars={} calls={}/{}",
                function.__name__,
                elapsed,
                len(result),
                self.tool_calls,
                TOOL_CALL_LIMIT,
            )

    return invoke


class RemapToolkit(Toolkit):
    def __init__(self, retrieval: RetrievalResult) -> None:
        super().__init__(name="file_location_tools")
        self.retrieval = retrieval
        self.candidates = {item.candidate_id: item for item in retrieval.candidates}
        self.call_journal: list[dict[str, object]] = []
        self.tool_calls = 0
        self.tool_seconds = 0.0
        self.terminal_output: str | None = None
        self.decision: dict[str, object] | None = None
        # Initial prompt evidence counts as viewed; omitted lines never do.
        self._viewed = {
            item.candidate_id: [
                (block.start_line, block.end_line) for block in item.evidence
            ]
            for item in retrieval.candidates
        }
        self._source_viewed = [
            (block.start_line, block.end_line) for block in retrieval.source_evidence
        ]
        self.register(self.view_source)
        self.register(self.view_candidate)
        self.register(self.submit_mapping)

    @staticmethod
    def _valid_range(start: int, end: int, line_count: int) -> bool:
        return (
            type(start) is int and type(end) is int and 1 <= start <= end <= line_count
        )

    @staticmethod
    def _covered(start: int, end: int, viewed: list[tuple[int, int]]) -> bool:
        next_line = start
        for low, high in sorted(viewed):
            if low > next_line:
                break
            if high >= next_line:
                next_line = high + 1
            if next_line > end:
                return True
        return False

    def _read(
        self,
        content: str,
        start_line: int,
        end_line: int,
        viewed: list[tuple[int, int]],
    ) -> str:
        lines = content.splitlines()
        if not self._valid_range(start_line, end_line, len(lines)):
            return (
                f"ERROR: range must satisfy 1 <= start_line <= end_line <= {len(lines)}"
            )
        output = []
        size = 0
        for number in range(start_line, end_line + 1):
            line = f"{number}: {lines[number - 1]}"
            if size + len(line) + 1 > _READ_CHAR_LIMIT:
                break
            output.append(line)
            size += len(line) + 1
        displayed_end = start_line + len(output) - 1
        if output:
            viewed.append((start_line, displayed_end))
        return json.dumps(
            {
                "requested_range": [start_line, end_line],
                "displayed_range": [start_line, displayed_end] if output else None,
                "line_count": len(lines),
                "truncated": displayed_end < end_line,
                "code": "\n".join(output),
            },
            ensure_ascii=False,
        )

    @_logged_tool
    def view_source(self, start_line: int, end_line: int) -> str:
        """Read lines of the fixed source pre-image; no path argument is accepted."""
        content = self.retrieval.source_content
        if content is None:
            return "ERROR: source pre-image unavailable; only patch old/context text was supplied"
        return self._read(content, start_line, end_line, self._source_viewed)

    @_logged_tool
    def view_candidate(self, candidate_id: str, start_line: int, end_line: int) -> str:
        """Read lines of a supplied candidate at the fixed target commit, by ID only."""
        candidate = self.candidates.get(candidate_id)
        if candidate is None:
            return (
                "ERROR: unknown candidate_id; only supplied candidate IDs are readable"
            )
        return self._read(
            candidate.content, start_line, end_line, self._viewed[candidate_id]
        )

    @_logged_tool
    def submit_mapping(
        self,
        status: Literal["resolved", "create", "unresolved"],
        reason: str,
        candidate_id: str = "",
        source_ranges: list[list[int]] | None = None,
        evidence: list[_MappingEvidence] | None = None,
    ) -> str:
        """Submit a decision with inspected evidence, never an arbitrary path.

        evidence entries must have exactly candidate_id, start_line, end_line.
        resolved requires evidence for candidate_id and source_ranges when a
        pre-image is available. create requires source_ranges when a pre-image
        is available and no candidate_id. unresolved records any inspected
        candidate evidence for downstream FileAdapter recovery.
        source_ranges contains inclusive [start_line, end_line] pairs.
        """
        if self.terminal_output is not None:
            return self.terminal_output
        if status not in {"resolved", "create", "unresolved"}:
            return "ERROR: invalid status"
        if not reason.strip():
            return "ERROR: reason is required"
        if candidate_id and candidate_id not in self.candidates:
            return "ERROR: unknown candidate_id"
        if status != "resolved" and candidate_id:
            return "ERROR: candidate_id is only used for resolved decisions"
        source_ranges = source_ranges or []
        evidence = [
            entry.model_dump() if isinstance(entry, _MappingEvidence) else entry
            for entry in (evidence or [])
        ]
        source_lines = len((self.retrieval.source_content or "").splitlines())
        for span in source_ranges:
            if (
                not isinstance(span, list)
                or len(span) != 2
                or not self._valid_range(span[0], span[1], source_lines)
                or not self._covered(span[0], span[1], self._source_viewed)
            ):
                return "ERROR: source evidence range is invalid or has not been viewed"
        evidence_ids = set()
        for entry in evidence:
            if not isinstance(entry, dict) or set(entry) != {
                "candidate_id",
                "start_line",
                "end_line",
            }:
                return "ERROR: evidence requires candidate_id, start_line, end_line"
            identifier = entry["candidate_id"]
            if not isinstance(identifier, str) or identifier not in self.candidates:
                return "ERROR: unknown evidence candidate_id"
            start, end = entry["start_line"], entry["end_line"]
            if not self._valid_range(
                start, end, len(self.candidates[identifier].content.splitlines())
            ) or not self._covered(start, end, self._viewed[identifier]):
                return (
                    "ERROR: candidate evidence range is invalid or has not been viewed"
                )
            evidence_ids.add(identifier)
        if status == "resolved" and (
            not candidate_id or evidence_ids != {candidate_id}
        ):
            return "ERROR: resolved requires evidence for exactly the selected candidate_id"
        if (
            status in {"resolved", "create"}
            and self.retrieval.source_content is not None
            and not source_ranges
        ):
            return "ERROR: inspected source evidence is required"
        self.decision = {
            "status": status,
            "reason": reason,
            "candidate_id": candidate_id or None,
            "path": self.candidates[candidate_id].path if candidate_id else None,
            "source_ranges": source_ranges,
            "evidence": evidence,
            "retrieval_complete": self.retrieval.complete,
        }
        self.terminal_output = json.dumps(self.decision, ensure_ascii=False)
        return self.terminal_output
