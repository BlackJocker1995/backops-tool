"""Base-coordinate spans of the lines each pipeline stage changed.

The spans only feed offline patch attribution (``PatchOutput.stage_spans``,
consumed by ``scripts/metrics/attribution.py``); they never affect run
control flow.
"""

from __future__ import annotations

import difflib
from typing import Literal, Mapping, Sequence

from backops.core.models import StageSpan


def _map_before_interval(
    base_opcodes: list[tuple[str, int, int, int, int]],
    k1: int,
    k2: int,
    *,
    is_insert: bool,
) -> list[tuple[int, int]]:
    """Map a 0-based interval in a pre-stage snapshot back to 1-based base intervals."""
    if is_insert:
        for btag, i1, i2, j1, j2 in base_opcodes:
            if j1 <= k1 <= j2:
                if btag == "equal":
                    pos = i1 + (k1 - j1)
                    return [(pos, pos + 1)]
                return [(i1, i1 + 1)] if i1 == i2 else [(i1 + 1, i2)]
        return [(0, 1)]

    spans: list[tuple[int, int]] = []
    for btag, i1, i2, j1, j2 in base_opcodes:
        if j2 <= k1 or k2 <= j1:
            continue
        if btag == "equal":
            b_lo = i1 + (max(k1, j1) - j1)
            b_hi = i1 + (min(k2, j2) - j1)
            spans.append((b_lo + 1, b_hi))
        else:
            spans.append((i1, i1 + 1) if i1 == i2 else (i1 + 1, i2))
    return spans or [(0, 1)]


def compute_stage_spans(
    stage: Literal[
        "direct_apply",
        "deterministic_execution",
        "operator_adapter",
        "file_adapter",
        "checkpatch_fix",
    ],
    *,
    base_files: Mapping[str, str],
    before_files: Mapping[str, str],
    after_files: Mapping[str, str],
    paths: Sequence[str] | None = None,
) -> list[StageSpan]:
    """Compute base-coordinate spans for files modified between two snapshots."""
    target_paths = list(
        dict.fromkeys(paths)
        if paths is not None
        else sorted(set(before_files) | set(after_files))
    )
    spans: list[StageSpan] = []
    for file_path in target_paths:
        before = before_files.get(file_path, "")
        after = after_files.get(file_path, "")
        if before == after:
            continue
        base = base_files.get(file_path, "")
        if base == "" and after != "":
            spans.append(
                StageSpan(file_path=file_path, stage=stage, base_start=0, base_end=0)
            )
            continue
        base_lines = base.splitlines()
        after_lines = after.splitlines()
        if before == base:
            for tag, i1, i2, _j1, _j2 in difflib.SequenceMatcher(
                None, base_lines, after_lines
            ).get_opcodes():
                if tag == "equal":
                    continue
                start, end = (i1, i1 + 1) if tag == "insert" else (i1 + 1, i2)
                spans.append(
                    StageSpan(
                        file_path=file_path,
                        stage=stage,
                        base_start=start,
                        base_end=end,
                    )
                )
            continue

        before_lines = before.splitlines()
        base_opcodes = difflib.SequenceMatcher(
            None, base_lines, before_lines
        ).get_opcodes()
        for tag, k1, k2, _j1, _j2 in difflib.SequenceMatcher(
            None, before_lines, after_lines
        ).get_opcodes():
            if tag == "equal":
                continue
            for start, end in _map_before_interval(
                base_opcodes, k1, k2, is_insert=(tag == "insert")
            ):
                spans.append(
                    StageSpan(
                        file_path=file_path,
                        stage=stage,
                        base_start=start,
                        base_end=end,
                    )
                )
    return spans


def extend_stage_spans(
    stage_spans: list[StageSpan] | None,
    stage: str,
    *,
    base_files: Mapping[str, str],
    before_files: Mapping[str, str],
    after_files: Mapping[str, str],
    paths: Sequence[str] | None = None,
) -> None:
    """Append one stage's spans when span tracking is enabled."""
    if stage_spans is not None:
        stage_spans.extend(
            compute_stage_spans(
                stage,
                base_files=base_files,
                before_files=before_files,
                after_files=after_files,
                paths=paths,
            )
        )


__all__ = ["compute_stage_spans", "extend_stage_spans"]
