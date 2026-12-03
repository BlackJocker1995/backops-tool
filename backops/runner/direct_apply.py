"""Per-file atomic direct-apply and check-chain revocation."""

from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

from git import Repo
from loguru import logger

from backops.core.execution.checks import CheckChain, CheckContext
from backops.core.execution.existence import ProjectOverlay
from backops.core.logging import SNIPPET_WIDTH, trunc
from backops.core.operator_extraction.diff_parser import (
    PatchStructureError,
    detect_move_pairs,
    parse_hunks,
)
from shared.patch.patch_ops import git_apply_error_message, split_patch

log_direct = logger.bind(component="DirectApply")


@dataclass
class DirectApplyAttempt:
    success_mode: Literal["full", "partial", "failed"]
    touched_paths: list[str]
    base_files: dict[str, str]
    current_files: dict[str, str]
    applied_hunks: list[str] = field(default_factory=list)
    failed_hunks: list[str] = field(default_factory=list)
    # git's reason per failed hunk, index-aligned with ``failed_hunks`` (a
    # revoked clean hunk reads "revoked: ..."); consumed by the study tooling.
    failed_hunk_reasons: list[str] = field(default_factory=list)
    # Halves of a moved block: never applied directly, extracted into one MoveOperator.
    move_hunks: list[str] = field(default_factory=list)


def merge_file_hunks(hunks: list[str]) -> str:
    """Keep one file header and join its hunk bodies into an atomic diff."""
    merged: list[str] = []
    for index, hunk in enumerate(hunks):
        lines = hunk.splitlines(keepends=True)
        start = next(i for i, line in enumerate(lines) if line.startswith("@@"))
        merged.extend(lines if index == 0 else lines[start:])
    return "".join(merged)


def extract_hunk_path(hunk: str) -> str | None:
    """Path a hunk edits: the ``+++ b/`` side, or ``--- a/`` for a deleted file."""
    parsed = parse_hunks(hunk)
    return parsed[0].file_path if parsed else None


def extract_patch_paths(source_patch: str) -> list[str]:
    """Extract deduplicated file paths from a unified diff in first-occurrence order."""
    paths: list[str] = []
    seen: set[str] = set()
    for hunk in parse_hunks(source_patch):
        for path in (hunk.old_file_path, hunk.file_path):
            if path and path not in seen:
                seen.add(path)
                paths.append(path)
    return paths


def move_hunk_indices(hunks: list[str]) -> set[int]:
    """Indices of ``split_patch`` fragments that are whole halves of a moved block.

    Hunk-level on purpose: a fragment carrying a move plus unrelated edits
    stays in the apply loop, so those edits are never dropped.
    """
    parsed: list[tuple[int, object]] = []
    for index, fragment in enumerate(hunks):
        fragment_hunks = parse_hunks(fragment)
        if not fragment_hunks:
            raise PatchStructureError(
                f"patch fragment {index} does not parse as a hunk"
            )
        parsed.extend((index, hunk) for hunk in fragment_hunks)
    indices: set[int] = set()
    for pair in detect_move_pairs([hunk for _, hunk in parsed]):
        indices.add(parsed[pair.origin_idx][0])
        if not pair.single_hunk:
            indices.add(parsed[pair.dest_idx][0])
    return indices


def in_patch_order(hunks: list[str], resolved_patch: str) -> list[str]:
    order = {hunk: i for i, hunk in enumerate(split_patch(resolved_patch))}
    return sorted(hunks, key=lambda hunk: order.get(hunk, len(order)))


def _path_exists_at_ref(repo_path: Path, ref: str, path: str) -> bool:
    """Return True if ``path`` exists as a blob at ``ref`` in ``repo_path``."""
    result = subprocess.run(
        ["git", "-C", str(repo_path), "cat-file", "-e", f"{ref}:{path}"],
        capture_output=True,
        text=True,
    )
    return result.returncode == 0


def apply_patch_per_file(
    project_path: Path,
    source_patch: str,
    *,
    load_files: Callable[[list[str]], dict[str, str]],
) -> DirectApplyAttempt | None:
    """Apply each file's non-move hunks atomically in a temporary worktree.

    Each file has one diff section and one plain ``git apply`` call.
    A failed file stays at base; other files can still apply successfully.

    No ``--3way``: a clean 3-way exit is a MERGE verdict, not an
    application verdict — drifted hunks can merge "cleanly" while
    silently dropping the patch's deletion (delete-vs-move drift), and
    nothing downstream can see the loss (the existence check only detects
    new broken references, not missing deletions). Drifted hunks belong
    to the operator pipeline, which re-context them explicitly.

    Returns base/current contents with applied and failed hunks, or ``None``
    when the attempt cannot be initialized.
    """
    try:
        repo = Repo(project_path)
    except Exception as exc:
        log_direct.debug("Failed to open repo at {}: {}", project_path, exc)
        return None

    touched_paths = extract_patch_paths(source_patch)
    if not touched_paths:
        log_direct.debug("No files touched in patch")
        return None

    base_files = load_files(touched_paths)
    current_head = repo.head.commit.hexsha

    # Outside the worktree try-block: an unparsable fragment must not be swallowed.
    hunks = list(split_patch(source_patch))
    move_indices = move_hunk_indices(hunks)
    move_hunks = [hunks[i] for i in sorted(move_indices)]
    file_hunks: dict[str, list[str]] = {}
    for index, hunk in enumerate(hunks):
        if index in move_indices:
            continue
        path = extract_hunk_path(hunk)
        if path is None:
            raise PatchStructureError("direct-apply fragment has no file path")
        file_hunks.setdefault(path, []).append(hunk)

    # Next to project_path: same filesystem (or tmpfs) as the runner worktree.
    temp_parent = project_path.parent
    temp_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(temp_parent)) as temp_dir:
        temp_path = Path(temp_dir)
        worktree_path = temp_path / "worktree"
        try:
            subprocess.run(
                [
                    "git",
                    "worktree",
                    "add",
                    "--no-checkout",
                    str(worktree_path),
                    current_head,
                    "--detach",
                ],
                cwd=project_path,
                check=True,
                capture_output=True,
                text=True,
            )
            existing_paths = [
                p
                for p in touched_paths
                if _path_exists_at_ref(project_path, current_head, p)
            ]
            for p in touched_paths:
                (worktree_path / p).parent.mkdir(parents=True, exist_ok=True)
            if existing_paths:
                subprocess.run(
                    ["git", "-C", str(worktree_path), "checkout", "HEAD", "--"]
                    + existing_paths,
                    check=False,
                    capture_output=True,
                    text=True,
                )

            log_direct.debug(
                "Split patch into {} hunks ({} move halves held out)",
                len(hunks),
                len(move_hunks),
            )

            applied_hunks: list[str] = []
            failed_hunks: list[tuple[str, str]] = []

            repo_wt = Repo(str(worktree_path))
            for idx, (path, hunks_for_file) in enumerate(file_hunks.items()):
                patch_file = temp_path / f"file_{idx}.patch"
                patch_file.write_bytes(
                    merge_file_hunks(hunks_for_file).encode("utf-8", "surrogateescape")
                )
                try:
                    repo_wt.git.apply(str(patch_file), verbose=True)
                    applied_hunks.extend(hunks_for_file)
                    log_direct.debug(
                        "File {} applied atomically ({} hunks)",
                        path,
                        len(hunks_for_file),
                    )
                except Exception as exc:
                    reason = git_apply_error_message(exc)
                    failed_hunks.extend((hunk, reason) for hunk in hunks_for_file)
                    log_direct.debug(
                        "File {} plain apply failed atomically ({} hunks): {}",
                        path,
                        len(hunks_for_file),
                        reason,
                    )

            current_files = {
                path: (
                    (worktree_path / path)
                    .read_bytes()
                    .decode("utf-8", "surrogateescape")
                    if (worktree_path / path).exists()
                    else ""
                )
                for path in touched_paths
            }

            if failed_hunks or move_hunks:
                log_direct.debug(
                    "{}/{} hunks failed, {} move halves, continuing with partial result",
                    len(failed_hunks),
                    len(hunks),
                    len(move_hunks),
                )
                success_mode: Literal["full", "partial", "failed"] = (
                    "partial" if applied_hunks else "failed"
                )
            else:
                success_mode = "full"

            return DirectApplyAttempt(
                success_mode=success_mode,
                touched_paths=touched_paths,
                base_files=base_files,
                current_files=current_files,
                applied_hunks=applied_hunks,
                failed_hunks=[hunk for hunk, _ in failed_hunks],
                failed_hunk_reasons=[reason for _, reason in failed_hunks],
                move_hunks=move_hunks,
            )
        except Exception as exc:
            log_direct.debug("Worktree operation failed: {}", exc)
            return None
        finally:
            try:
                subprocess.run(
                    ["git", "worktree", "remove", "-f", str(worktree_path)],
                    cwd=project_path,
                    check=False,
                    capture_output=True,
                    text=True,
                )
            except Exception:
                pass


def check_direct_attempt(
    attempt: DirectApplyAttempt,
    *,
    check_chain: CheckChain,
    overlay: ProjectOverlay,
    resolved_patch: str,
) -> DirectApplyAttempt:
    """Revoke every changed file whose content fails the check chain.

    A revoked file's hunks rejoin ``failed_hunks`` in patch order and its
    content returns to base.
    """
    changed = [
        path
        for path in attempt.touched_paths
        if attempt.current_files.get(path, "") != attempt.base_files.get(path, "")
    ]
    if not changed:
        return attempt
    overlay.write({path: attempt.current_files[path] for path in changed})
    revoked: set[str] = set()
    for path in changed:
        if not check_chain.supports(path):
            continue
        violations = check_chain.violations(
            CheckContext(
                file_path=path,
                base_content=attempt.base_files.get(path, ""),
                updated_content=attempt.current_files[path],
            )
        )
        if violations:
            revoked.add(path)
            log_direct.info(
                "revoking direct-applied {}: {} {} violation(s), first: {}",
                path,
                len(violations),
                violations[0][0],
                trunc(violations[0][2], SNIPPET_WIDTH),
            )
    if not revoked:
        return attempt

    applied: list[str] = []
    reasons = list(attempt.failed_hunk_reasons)
    if len(reasons) < len(attempt.failed_hunks):
        reasons += ["unknown"] * (len(attempt.failed_hunks) - len(reasons))
    failed: list[tuple[str, str]] = list(zip(attempt.failed_hunks, reasons))
    for hunk in attempt.applied_hunks:
        if extract_hunk_path(hunk) in revoked:
            failed.append((hunk, "revoked: check rejected the cleanly-applied file"))
        else:
            applied.append(hunk)
    order = {hunk: i for i, hunk in enumerate(split_patch(resolved_patch))}
    failed.sort(key=lambda pair: order.get(pair[0], len(order)))
    current = dict(attempt.current_files)
    for path in revoked:
        current[path] = attempt.base_files.get(path, "")
    overlay.write({path: current[path] for path in revoked})
    return DirectApplyAttempt(
        success_mode="partial" if applied else "failed",
        touched_paths=attempt.touched_paths,
        base_files=attempt.base_files,
        current_files=current,
        applied_hunks=applied,
        failed_hunks=[hunk for hunk, _ in failed],
        failed_hunk_reasons=[reason for _, reason in failed],
        move_hunks=attempt.move_hunks,
    )
