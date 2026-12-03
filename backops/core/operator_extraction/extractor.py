"""OperatorExtractor: deterministic operator extraction from a unified diff.

Reads the pre-image of every touched file from ``source_commit~1`` so segment
contexts grow only as far as needed to be unique there, comparing lines
without their surrounding whitespace.  No LLM is involved.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Callable

from loguru import logger

from backops.core.git_blobs import read_blobs_at_ref
from backops.core.operator_extraction.operator_builder import build_operators
from backops.core.operator_extraction.diff_parser import (
    DiffHunk,
    PatchStructureError,
    parse_hunks,
    render_hunk_fragment,
)
from backops.core.models import SemanticOperator

log = logger.bind(component="OperatorExtraction")


class OperatorExtractor:
    """Extract semantic operators from a unified diff."""

    def __init__(
        self,
        *,
        project_path: Path | None = None,
        source_commit: str | None = None,
    ) -> None:
        """
        Args:
            project_path: Source repository holding ``source_commit``.
            source_commit: The upstream fix commit; its parent is the pre-image.
        """
        self._project_path = project_path
        self._source_commit = source_commit

    def mine(self, diff: str, instance_id: str) -> list[SemanticOperator]:
        """Mine semantic operators from *diff* for *instance_id*."""
        log.debug(
            "mine start: instance={} diff_lines={}",
            instance_id,
            diff.count("\n"),
        )
        source_reader = self._source_reader(diff)
        extraction_diff = self._whole_file_diff(diff)
        operators = build_operators(
            diff=extraction_diff,
            instance_id=instance_id,
            source_file_reader=source_reader,
        )
        log.debug("produced {} operator(s)", len(operators))
        return operators

    def _whole_file_diff(self, diff: str) -> str:
        """Expand *diff* to whole-file context (``-U999999``) for its files.

        Keeps operator context growth unconstrained by the default 3-line hunk
        window while restricting output to the paths already present in *diff*.
        """
        if self._project_path is None or self._source_commit is None:
            return diff
        paths = sorted(
            {
                p
                for hunk in parse_hunks(diff)
                for p in (hunk.file_path, hunk.old_file_path)
                if p
            }
        )
        if not paths:
            return diff
        result = subprocess.run(
            [
                "git",
                "-C",
                str(self._project_path),
                "diff",
                "-M",
                "-U999999",
                f"{self._source_commit}~1",
                self._source_commit,
                "--",
                *paths,
            ],
            capture_output=True,
            text=True,
            errors="replace",
        )
        if result.returncode != 0:
            raise PatchStructureError(
                f"git diff failed in {self._project_path}: {result.stderr.strip()}"
            )
        return _filter_whole_file_diff(result.stdout, diff)

    def _source_reader(self, diff: str) -> Callable[[str], str | None] | None:
        """Batch-read the pre-image of every bounded-edit hunk's file.

        ``None`` (3-line context from the diff alone) when no repository or
        commit is configured.  With a commit, every edited file must exist at
        its parent: a missing one means the patch does not match the commit.
        """
        if self._project_path is None or self._source_commit is None:
            log.info("no source commit: context is capped at 3 lines")
            return None
        paths = sorted(
            {
                hunk.old_file_path or hunk.file_path
                for hunk in parse_hunks(diff)
                if not (hunk.is_whole_file_delete or hunk.is_whole_file_create)
            }
        )
        ref = f"{self._source_commit}~1"
        try:
            contents = read_blobs_at_ref(self._project_path, ref, paths)
        except RuntimeError as exc:
            raise PatchStructureError(str(exc)) from exc
        missing = [path for path in paths if path not in contents]
        if missing:
            raise PatchStructureError(
                f"edited file(s) absent at {ref}: {', '.join(missing)} — "
                "the patch does not match its source commit"
            )
        return contents.get


def _wanted_change_lines(
    hunks: list[DiffHunk],
) -> tuple[set[str], dict[str, set[int]], dict[str, set[int]]]:
    """Collect per-file old/new changed line numbers present in *hunks*."""
    whole_file_ops: set[str] = set()
    wanted_old: dict[str, set[int]] = {}
    wanted_new: dict[str, set[int]] = {}
    for hunk in hunks:
        if hunk.is_whole_file_create or hunk.is_whole_file_delete:
            whole_file_ops.add(hunk.file_path)
            continue
        old_set = wanted_old.setdefault(hunk.file_path, set())
        new_set = wanted_new.setdefault(hunk.file_path, set())
        old_ln = hunk.old_start
        new_ln = hunk.new_start
        for line in hunk.lines:
            if line.startswith(" "):
                old_ln += 1
                new_ln += 1
            elif line.startswith("-"):
                old_set.add(old_ln)
                old_ln += 1
            elif line.startswith("+"):
                new_set.add(new_ln)
                new_ln += 1
    return whole_file_ops, wanted_old, wanted_new


def _filter_hunk_to_wanted(
    hunk: DiffHunk,
    wanted_old: set[int],
    wanted_new: set[int],
) -> tuple[DiffHunk, bool]:
    """Neutralize +/- lines absent from *wanted_old*/*wanted_new* into context.

    Returns ``(filtered_hunk, was_filtered)``.  Falls back to ``(hunk, False)``
    when the hunk already matches or has zero line-number overlap with the
    requested hunks.
    """
    old_ln = hunk.old_start
    new_ln = hunk.new_start
    filtered: list[str] = []
    dropped_any = False
    kept_change = False
    last_kept = True
    for line in hunk.lines:
        if line.startswith(" "):
            filtered.append(line)
            old_ln += 1
            new_ln += 1
            last_kept = True
        elif line.startswith("-"):
            if old_ln in wanted_old:
                filtered.append(line)
                kept_change = True
            else:
                filtered.append(" " + line[1:])
                dropped_any = True
            old_ln += 1
            last_kept = True
        elif line.startswith("+"):
            if new_ln in wanted_new:
                filtered.append(line)
                kept_change = True
                last_kept = True
            else:
                dropped_any = True
                last_kept = False
            new_ln += 1
        elif line.startswith("\\"):
            if last_kept:
                filtered.append(line)
        else:
            filtered.append(line)
    if not dropped_any or not kept_change:
        return hunk, False
    old_count = sum(1 for ln in filtered if ln.startswith((" ", "-")))
    new_count = sum(1 for ln in filtered if ln.startswith((" ", "+")))
    return (
        DiffHunk(
            file_path=hunk.file_path,
            old_start=hunk.old_start,
            old_count=old_count,
            new_start=hunk.new_start,
            new_count=new_count,
            lines=filtered,
            file_deleted=hunk.file_deleted,
            file_created=hunk.file_created,
            old_file_path=hunk.old_file_path,
        ),
        True,
    )


def _render_file_headers(hunk: DiffHunk) -> tuple[str, str]:
    old_header = (
        "--- /dev/null"
        if hunk.file_created
        else f"--- a/{hunk.old_file_path or hunk.file_path}"
    )
    new_header = "+++ /dev/null" if hunk.file_deleted else f"+++ b/{hunk.file_path}"
    return old_header, new_header


def _filter_whole_file_diff(whole_diff: str, requested_diff: str) -> str:
    """Keep full ``-U999999`` context while excluding hunks absent from *requested_diff*.

    After a partial ``direct_apply``, ``requested_diff`` contains only
    ``failed_hunks`` and ``move_hunks``.  When a file had non-move hunks
    applied directly alongside a held-out move hunk, running ``git diff
    -U999999`` on that path would otherwise re-emit the already-applied hunks.
    """
    requested_hunks = parse_hunks(requested_diff)
    if not requested_hunks:
        return whole_diff
    whole_hunks = parse_hunks(whole_diff)
    if not whole_hunks:
        return whole_diff
    whole_file_ops, wanted_old, wanted_new = _wanted_change_lines(requested_hunks)
    rendered_hunks: list[DiffHunk] = []
    any_filtered = False
    for hunk in whole_hunks:
        if (
            hunk.file_path in whole_file_ops
            or hunk.is_whole_file_create
            or hunk.is_whole_file_delete
        ):
            rendered_hunks.append(hunk)
            continue
        updated, changed = _filter_hunk_to_wanted(
            hunk,
            wanted_old.get(hunk.file_path, set()),
            wanted_new.get(hunk.file_path, set()),
        )
        any_filtered |= changed
        rendered_hunks.append(updated)
    if not any_filtered:
        return whole_diff
    blocks: list[str] = []
    last_headers: tuple[str, str] | None = None
    for hunk in rendered_hunks:
        headers = _render_file_headers(hunk)
        if headers != last_headers:
            blocks.extend(headers)
            last_headers = headers
        blocks.append(render_hunk_fragment(hunk))
    return "\n".join(blocks) + "\n"


__all__ = ["OperatorExtractor", "read_blobs_at_ref"]
