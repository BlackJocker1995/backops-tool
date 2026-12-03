"""Final-output assembly for the Backops pipeline: validation, coverage, patch rendering.

Every function here is a moved ``BackopsPipeline`` method body; the class keeps
thin delegates so call sites and tests are unchanged.
"""

from __future__ import annotations

import difflib
import re
from typing import Mapping

from loguru import logger

from backops.core.execution.coverage import compute_coverage
from backops.core.execution.existence import ExistenceCheck
from backops.core.logging import CONTEXT_WIDTH, flat
from backops.core.models import (
    CodeSnapshot,
    CoverageEntry,
    OperatorTelemetry,
    PatchOutput,
    SemanticOperator,
    ValidationFeedback,
)
from backops.core.operator_extraction.file_list import PatchFileList
from backops.runner.direct_apply import DirectApplyAttempt, extract_hunk_path
from backops.runner.run_state import RunState
from shared.llm.usage import TokenUsage

log = logger.bind(component="Pipeline")

_ID_RE = re.compile(r"\$Id:[^$]*\$")
_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_NO_NEWLINE_MARKER = "\\ No newline at end of file"


def _split_lf_lines(text: str) -> list[str]:
    """Split on LF only so CR characters remain part of line content."""
    if not text:
        return []
    return re.findall(r"[^\n]*\n|[^\n]+", text)


def _strip_diff_lf_lines(text: str) -> list[str]:
    if not text:
        return []
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def _apply_file_hunks(
    base_files: Mapping[str, str],
    path: str,
    old_path: str,
    new_path: str,
    hunks: list[tuple[int, int, int, int, list[str]]],
) -> str | None:
    if old_path != "/dev/null" and new_path != "/dev/null" and old_path != new_path:
        return None
    if not hunks:
        return None

    base_exists = path in base_files
    base_text = base_files.get(path, "")
    is_create = old_path == "/dev/null"
    is_delete = new_path == "/dev/null"
    if is_create and is_delete:
        return None
    if is_create and base_text != "":
        return None
    if not is_create and (not base_exists or base_text == ""):
        return None

    orig_full = _split_lf_lines(base_text)
    orig_bare = [ln[:-1] if ln.endswith("\n") else ln for ln in orig_full]
    result: list[str] = []
    old_cursor = 0
    new_cursor = 0

    for old_start, old_count, new_start, new_count, raw_lines in hunks:
        if is_create and (old_start != 0 or old_count != 0):
            return None
        if is_delete and (new_start != 0 or new_count != 0):
            return None

        target_old = old_start if old_count == 0 else old_start - 1
        if target_old < old_cursor or target_old > len(orig_full):
            return None

        skipped = orig_full[old_cursor:target_old]
        result.extend(skipped)
        new_cursor += len(skipped)

        expected_new_start = new_cursor if new_count == 0 else new_cursor + 1
        if new_start != expected_new_start:
            return None

        idx = target_old
        seen_old = 0
        seen_new = 0
        last_kind = ""
        for pos, raw in enumerate(raw_lines):
            if raw == _NO_NEWLINE_MARKER:
                if pos == 0:
                    return None
                if (
                    last_kind == "-"
                    and idx - 1 >= 0
                    and orig_full[idx - 1].endswith("\n")
                ):
                    return None
                continue
            if not raw or raw[0] not in (" ", "-", "+"):
                return None
            kind, body = raw[0], raw[1:]
            last_kind = kind
            no_nl = (
                pos + 1 < len(raw_lines) and raw_lines[pos + 1] == _NO_NEWLINE_MARKER
            )
            if kind in (" ", "-"):
                if idx >= len(orig_bare) or orig_bare[idx] != body:
                    return None
                if orig_full[idx].endswith("\n") and no_nl:
                    return None
                if not orig_full[idx].endswith("\n") and not no_nl:
                    return None
                seen_old += 1
                if kind == " ":
                    result.append(orig_full[idx])
                    seen_new += 1
                idx += 1
            else:
                seen_new += 1
                result.append(body if no_nl else body + "\n")

        if seen_old != old_count or seen_new != new_count:
            return None
        old_cursor = idx
        new_cursor += seen_new

    result.extend(orig_full[old_cursor:])
    out_text = "".join(result)
    if is_delete and out_text != "":
        return None
    return out_text


def apply_unified_diff_to_files(
    base_files: Mapping[str, str],
    patch_text: str,
    *,
    allowed_paths: set[str] | None = None,
) -> dict[str, str] | None:
    """Strictly replay *patch_text* onto *base_files*, returning modified contents or ``None``."""
    lines = _strip_diff_lf_lines(patch_text)
    if not lines:
        return None

    blocks: list[tuple[str, str, str, list[tuple[int, int, int, int, list[str]]]]] = []
    seen_paths: set[str] = set()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith(
            ("diff --git ", "index ", "new file mode ", "deleted file mode ")
        ):
            i += 1
            continue
        if (
            line.startswith("--- ")
            and i + 1 < len(lines)
            and lines[i + 1].startswith("+++ ")
        ):
            raw_old = line[4:].strip()
            raw_new = lines[i + 1][4:].strip()
            old_path = raw_old if raw_old == "/dev/null" else raw_old.removeprefix("a/")
            new_path = raw_new if raw_new == "/dev/null" else raw_new.removeprefix("b/")
            if not old_path or not new_path:
                return None
            target_path = old_path if new_path == "/dev/null" else new_path
            if allowed_paths is not None and target_path not in allowed_paths:
                return None
            if target_path in seen_paths:
                return None
            seen_paths.add(target_path)
            i += 2
            file_hunks: list[tuple[int, int, int, int, list[str]]] = []
            while i < len(lines):
                cur = lines[i]
                if cur.startswith("diff --git ") or (
                    cur.startswith("--- ")
                    and i + 1 < len(lines)
                    and lines[i + 1].startswith("+++ ")
                ):
                    break
                match = _HUNK_HEADER_RE.match(cur)
                if not match:
                    return None
                old_start = int(match.group(1))
                old_count = int(match.group(2)) if match.group(2) is not None else 1
                new_start = int(match.group(3))
                new_count = int(match.group(4)) if match.group(4) is not None else 1
                i += 1
                hunk_lines: list[str] = []
                old_rem = old_count
                new_rem = new_count
                while i < len(lines):
                    body_line = lines[i]
                    if old_rem == 0 and new_rem == 0:
                        if body_line == _NO_NEWLINE_MARKER:
                            hunk_lines.append(body_line)
                            i += 1
                            continue
                        break
                    if not body_line:
                        return None
                    kind = body_line[0]
                    if kind == " ":
                        old_rem -= 1
                        new_rem -= 1
                    elif kind == "-":
                        old_rem -= 1
                    elif kind == "+":
                        new_rem -= 1
                    elif body_line == _NO_NEWLINE_MARKER:
                        pass
                    else:
                        return None
                    if old_rem < 0 or new_rem < 0:
                        return None
                    hunk_lines.append(body_line)
                    i += 1
                if old_rem != 0 or new_rem != 0:
                    return None
                file_hunks.append(
                    (old_start, old_count, new_start, new_count, hunk_lines)
                )
            if not file_hunks:
                return None
            blocks.append((target_path, old_path, new_path, file_hunks))
            continue
        return None

    if not blocks:
        return None
    updated: dict[str, str] = {}
    for target_path, old_path, new_path, file_hunks in blocks:
        applied = _apply_file_hunks(
            base_files, target_path, old_path, new_path, file_hunks
        )
        if applied is None:
            return None
        updated[target_path] = applied
    return updated


def format_operator(operator: SemanticOperator) -> str:
    """Return a compact, human-readable summary of an operator for logging."""
    return (
        f"{operator.op_type}:{operator.file_path} "
        f"pre='{flat(operator.text.pre_context, CONTEXT_WIDTH)}' "
        f"post='{flat(operator.text.post_context, CONTEXT_WIDTH)}'"
    )


def render_unified_patch(
    before_files: Mapping[str, str],
    after_files: Mapping[str, str],
    file_paths: list[str],
    *,
    normalize_rcs_id: bool = True,
) -> str:
    """Unified diff with five context lines per side; unchanged files omitted."""
    blocks: list[str] = []
    for file_path in dict.fromkeys(file_paths):
        before_text = before_files.get(file_path, "")
        after_text = after_files.get(file_path, "")
        if normalize_rcs_id:
            before_text = _ID_RE.sub("$Id$", before_text)
            after_text = _ID_RE.sub("$Id$", after_text)
        before_lines = _split_lf_lines(before_text)
        after_lines = _split_lf_lines(after_text)
        if before_lines == after_lines:
            continue
        from_label = "/dev/null" if not before_lines else f"a/{file_path}"
        to_label = "/dev/null" if not after_lines else f"b/{file_path}"
        diff_lines = difflib.unified_diff(
            before_lines,
            after_lines,
            fromfile=from_label,
            tofile=to_label,
            n=5,
            lineterm="\n",
        )
        out_lines = [
            dl if dl.endswith("\n") else f"{dl}\n{_NO_NEWLINE_MARKER}\n"
            for dl in diff_lines
        ]
        blocks.append("".join(out_lines))

    return "".join(blocks)


def operator_telemetry(
    operators: list[SemanticOperator], resolving_stage_map: dict[str, str]
) -> list[OperatorTelemetry]:
    return [
        OperatorTelemetry(
            operator_id=str(op.stable_id),
            file_path=op.file_path,
            resolving_stage=resolving_stage_map.get(str(op.stable_id), "unresolved"),
        )
        for op in operators
    ]


def coverage_entries(
    file_list: PatchFileList,
    remap_log: dict[str, str],
    base_snapshot: CodeSnapshot,
    current_snapshot: CodeSnapshot,
    *,
    operators: list[SemanticOperator],
    resolving_stage_map: dict[str, str],
    direct_attempt: DirectApplyAttempt | None,
    diverted: dict[str, str],
) -> list[CoverageEntry]:
    """Verdict every source-patch file against the final snapshot and log the summary."""
    direct_applied_paths = (
        {
            path
            for path in (
                extract_hunk_path(hunk) for hunk in direct_attempt.applied_hunks
            )
            if path
        }
        if direct_attempt is not None
        else set()
    )
    entries = compute_coverage(
        file_list,
        remap_log=remap_log,
        base_files=base_snapshot.files,
        current_files=current_snapshot.files,
        operators=operators,
        stage_map=resolving_stage_map,
        direct_applied_paths=direct_applied_paths,
        diverted=diverted,
    )
    if entries:
        uncovered = [entry for entry in entries if entry.status == "uncovered"]
        justified = [entry for entry in entries if entry.status == "justified"]
        extra = (
            f", {len(uncovered)} uncovered: {[entry.source_path for entry in uncovered]}"
            if uncovered
            else ""
        )
        (log.warning if uncovered else log.info)(
            "coverage: {}/{} source-patch file(s) changed, {} justified skip(s){}",
            len(entries) - len(uncovered) - len(justified),
            len(entries),
            len(justified),
            extra,
        )
    return entries


def _supports_existence(existence_check: ExistenceCheck | None, file_path: str) -> bool:
    if existence_check is None:
        return ExistenceCheck.supports(file_path)
    supports_path = getattr(existence_check, "supports_path", None)
    if callable(supports_path):
        return bool(supports_path(file_path))
    return bool(existence_check.supports(file_path))


def unchecked_changed_files(
    existence_check: ExistenceCheck | None,
    base_files: Mapping[str, str],
    current_files: Mapping[str, str],
) -> list[str]:
    """Changed files with no existence check, explicitly declared.

    This includes languages without a backend, generic C (``c``), and
    ``c_linux`` kernel files without a compile command or header includer
    under the fixed c_linux_kernel configuration. The check records
    unavailable contexts instead of guessing compilation arguments.
    """
    unchecked = (
        existence_check.unchecked_files() if existence_check is not None else set()
    )
    unchecked = sorted(
        path
        for path, content in current_files.items()
        if content != base_files.get(path, "")
        and (not _supports_existence(existence_check, path) or path in unchecked)
    )
    if unchecked:
        log.warning(
            "no existence check for {} changed file(s) "
            "(no backend or no applicable analysis context; "
            "C (Linux Kernel) requires kernel/Kbuild context): {}",
            len(unchecked),
            unchecked,
        )
    return unchecked


def build_patch_output(
    *,
    state: RunState,
    raw_patch: str,
    unchecked_files: list[str],
    coverage_report: list[CoverageEntry],
    operator_telemetry: list[OperatorTelemetry],
    remapper_tokens: int | float,
    remapper_token_details: TokenUsage,
    remapper_llm_used: bool,
    direct_apply_attempted: bool,
    total_operator_count: int,
) -> PatchOutput:
    """Assemble the run's ``PatchOutput`` from accumulated state and rendered artifacts."""
    failed_ids = list(dict.fromkeys(str(op.stable_id) for op in state.failed_ops))
    applied_ids = list(dict.fromkeys(str(op.stable_id) for op in state.applied_ops))
    total_tokens = (
        remapper_tokens + state.telemetry.repair_tokens + state.telemetry.rewrite_tokens
    )

    common = dict(
        applied_operators=list(state.applied_ops),
        applied_operator_ids=applied_ids,
        skipped_operators=list(state.failed_ops),
        total_operator_count=total_operator_count,
        executor_applied_count=len(applied_ids),
        executor_skipped_count=len(failed_ids),
        token_usage=total_tokens,
        llm_used=remapper_llm_used or state.telemetry.llm_used,
        token_usage_details=(
            remapper_token_details + state.telemetry.token_usage_details
        ).to_dict(),
        remapper_token_usage=remapper_tokens,
        repair_token_usage=state.telemetry.repair_tokens,
        repair_attempted=state.telemetry.repair_attempted,
        repair_succeeded=state.telemetry.repair_attempted
        and state.telemetry.repair_failures == 0,
        repair_summary="\n".join(state.telemetry.repair_summaries),
        direct_apply_attempted=direct_apply_attempted,
        direct_apply_succeeded=False,
        operator_telemetry=operator_telemetry,
        rewrite_attempted=state.telemetry.rewrite_attempted,
        rewrite_succeeded=state.telemetry.rewrite_succeeded,
        rewrite_summary=state.telemetry.rewrite_summary,
        rewrite_token_usage=state.telemetry.rewrite_tokens,
        coverage_report=coverage_report,
        stage_spans=list(state.stage_spans),
        unchecked_files=unchecked_files,
    )

    validation_errors: list[ValidationFeedback] = []
    if state.telemetry.rewrite_failures:
        validation_errors.append(
            ValidationFeedback(
                error_type="file_adapter_exhausted",
                error_detail=(
                    f"FileAdapter failed {state.telemetry.rewrite_failures} "
                    f"time(s); the patch is partial. Summary: "
                    f"{state.telemetry.rewrite_summary}"
                ),
            )
        )

    success = not validation_errors and not failed_ids
    stage_counts = {
        stage: sum(1 for s in state.resolving_stage_map.values() if s == stage)
        for stage in (
            "deterministic_execution",
            "operator_adapter",
            "file_adapter",
            "skipped_noop",
            "unresolved",
        )
    }
    noop_records = [
        state.noop_records[key]
        for key, stage in state.resolving_stage_map.items()
        if stage == "skipped_noop"
    ]
    verified_noop_count = sum(
        record.evidence == "file_state" for record in noop_records
    )
    if len(noop_records) != stage_counts["skipped_noop"]:
        log.warning(
            "skipped_noop operators without a record: {} of {}",
            stage_counts["skipped_noop"] - len(noop_records),
            stage_counts["skipped_noop"],
        )
    (log.success if success else log.warning)(
        "run complete: success={} applied={} failed={} repair_tokens={} "
        "repair_attempted={} rewrite_attempted={}",
        success,
        len(applied_ids),
        len(failed_ids),
        state.telemetry.repair_tokens,
        state.telemetry.repair_attempted,
        state.telemetry.rewrite_attempted,
    )
    log.info(
        "resolved: deterministic={} operator_adapter={} file_adapter={} noop={} "
        "verified_noop={} unresolved={} total_tokens={}",
        stage_counts["deterministic_execution"],
        stage_counts["operator_adapter"],
        stage_counts["file_adapter"],
        stage_counts["skipped_noop"],
        verified_noop_count,
        stage_counts["unresolved"],
        common["token_usage"],
    )
    return PatchOutput(
        unified_diff=raw_patch,
        success=success,
        validation_errors=validation_errors,
        validation_error_type=validation_errors[0].error_type
        if validation_errors
        else "",
        noop_records=noop_records,
        verified_noop_count=verified_noop_count,
        **common,
    )
