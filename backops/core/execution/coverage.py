"""Coverage report: record each source-patch file's outcome against the final snapshot.

For every file in the source patch's file_list it records whether the final
snapshot actually changed it — or why a skip is justified (all operators
no-op, a remap merged the file into another file_list file, direct apply
already reproduced it).
"""

from __future__ import annotations

from typing import Mapping, Sequence

from backops.core.operator_extraction.file_list import PatchFileList
from backops.core.models import CoverageEntry, SemanticOperator

APPLIED_STAGES = frozenset(
    {"deterministic_execution", "operator_adapter", "file_adapter", "skipped_noop"}
)


def _content(files: Mapping[str, str], path: str) -> str:
    return files.get(path, "")


def compute_coverage(
    file_list: PatchFileList,
    *,
    remap_log: Mapping[str, str],
    base_files: Mapping[str, str],
    current_files: Mapping[str, str],
    operators: Sequence[SemanticOperator],
    stage_map: Mapping[str, str],
    direct_applied_paths: frozenset[str] | set[str] = frozenset(),
    diverted: Mapping[str, str] | None = None,
) -> list[CoverageEntry]:
    """Verdict every source-patch file against the final snapshot.

    ``remap_log`` maps source-patch paths to remapped target paths;
    ``diverted`` maps source-patch paths to the path where corresponding-file
    recovery landed their content. Operators are keyed by their post-remap
    ``file_path`` and ``stage_map`` by ``str(op.stable_id)``.
    """
    diverted = diverted or {}
    file_list_paths = file_list.path_set()

    changed_targets: set[str] = set()
    for file in file_list.files:
        target = remap_log.get(file.path, file.path)
        if _content(current_files, target) != _content(base_files, target):
            changed_targets.add(target)

    entries: list[CoverageEntry] = []
    for file in file_list.files:
        target = remap_log.get(file.path, file.path)
        ops = [op for op in operators if op.file_path == target]
        stages = [stage_map.get(str(op.stable_id), "unresolved") for op in ops]
        failed = sum(1 for stage in stages if stage == "unresolved")
        base_content = _content(base_files, target)
        current_content = _content(current_files, target)
        changed = current_content != base_content

        entry = CoverageEntry(
            source_path=file.path,
            target_path=target,
            change_kind=file.change_kind,
            status="covered",
            detail="",
            has_failed_ops=failed > 0,
        )

        if file.path in diverted:
            landed = diverted[file.path]
            entry.target_path = landed
            if _content(current_files, landed) != _content(base_files, landed):
                entry.status = "covered"
                entry.detail = (
                    f"corresponding-file recovery landed the content at {landed}"
                )
            else:
                entry.status = "uncovered"
                entry.detail = f"corresponding-file target {landed} matches the base"
        elif file.change_kind == "delete":
            if not base_content and not current_content:
                entry.status = "justified"
                entry.detail = (
                    "file absent in the target tree; deletion is vacuous "
                    "(the operator itself may still be recorded as failed)"
                )
            elif not current_content:
                entry.detail = "file deleted"
            else:
                entry.status = "uncovered"
                entry.detail = "deletion did not land"
        elif file.change_kind == "create":
            if current_content.strip():
                entry.detail = "file created"
            elif failed:
                entry.status = "uncovered"
                entry.detail = f"{failed} operator(s) failed to create the file"
            else:
                entry.status = "uncovered"
                entry.detail = "file has no content in the final snapshot"
        else:
            # A remapped source whose target is another file_list file was merged
            # into it — check that before the content diff, or the merged file's
            # change would be misattributed as this file's own landing.
            if (
                target != file.path
                and target in file_list_paths
                and target in changed_targets
            ):
                entry.status = "justified"
                entry.detail = f"remapped onto {target}, which changed"
            elif changed:
                entry.detail = "content changed"
            elif file.path in direct_applied_paths and not failed:
                entry.status = "justified"
                entry.detail = (
                    "source-patch hunks applied by direct apply; content already "
                    "matched (the change was already present)"
                )
            elif ops and all(stage == "skipped_noop" for stage in stages):
                entry.status = "justified"
                entry.detail = (
                    "no corresponding file in the target tree (change is not applicable)"
                    if not base_content
                    else "every operator is a no-op (the change already holds)"
                )
            elif ops and all(stage in APPLIED_STAGES for stage in stages):
                entry.status = "uncovered"
                entry.detail = "operators applied yet the content matches the base"
            elif failed:
                entry.status = "uncovered"
                entry.detail = f"{failed} operator(s) failed"
            else:
                entry.status = "uncovered"
                entry.detail = "no edit landed and no operator was recorded"

        entries.append(entry)
    return entries


__all__ = [
    "APPLIED_STAGES",
    "CoverageEntry",
    "compute_coverage",
]
