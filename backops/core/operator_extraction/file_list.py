"""Patch file list: compile the source patch into a per-file acceptance spec.

Operator extraction turns the diff into operators ("how to change the target"); the file_list
is the same compilation seen from the spec side ("what the final patch must
touch, and how"). Downstream checks — the coverage check above all — consume the
file_list instead of re-parsing the raw diff, so every check shares one
derivation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from shared.patch.patch_ops import split_patch

FileChangeKind = Literal["modify", "create", "delete"]


@dataclass(frozen=True)
class PatchFileEntry:
    """One source-patch file: how upstream disposes of it."""

    path: str
    change_kind: FileChangeKind


@dataclass(frozen=True)
class PatchFileList:
    """Per-file spec of the source patch, in first-appearance order."""

    files: tuple[PatchFileEntry, ...]

    def path_set(self) -> frozenset[str]:
        return frozenset(file.path for file in self.files)

    def file(self, path: str) -> PatchFileEntry | None:
        return next((file for file in self.files if file.path == path), None)


def _diff_header_path(line: str) -> tuple[str | None, bool]:
    """``(path, is_dev_null)`` for one ``---``/``+++`` header line."""
    stripped = line.strip()
    rest = stripped[4:].strip()
    if rest == "/dev/null":
        return None, True
    for prefix in ("a/", "b/"):
        if rest.startswith(prefix):
            rest = rest[len(prefix) :]
            break
    return rest or None, False


def _fragment_path_and_change_kind(
    fragment: str,
) -> tuple[str | None, FileChangeKind | None]:
    """Classify one ``split_patch`` fragment: target path and upstream change_kind.

    A fragment is one hunk prefixed by its file's ``---``/``+++`` headers, so
    the change_kind is readable from the header pair: ``--- /dev/null`` creates,
    ``+++ /dev/null`` deletes. Only lines before the first ``@@`` count as
    headers — a removed/added line whose content itself starts with ``--``/
    ``++`` would otherwise masquerade as one.
    """
    source_path: str | None = None
    target_path: str | None = None
    creates = False
    deletes = False
    for line in fragment.splitlines():
        if line.startswith("@@"):
            break
        stripped = line.strip()
        if stripped.startswith("--- ") and source_path is None and not creates:
            source_path, is_null = _diff_header_path(line)
            creates = is_null
        elif stripped.startswith("+++ ") and target_path is None and not deletes:
            target_path, is_null = _diff_header_path(line)
            deletes = is_null
    if deletes:
        return source_path, "delete"
    if creates:
        return target_path, "create"
    return target_path or source_path, "modify"


_CHANGE_KIND_RANK: dict[FileChangeKind, int] = {"create": 0, "delete": 1, "modify": 2}


def build_patch_file_list(patch: str) -> PatchFileList:
    """Group the patch's hunk fragments into per-file entries.

    A file both created and modified by the same patch is one ``create`` entry —
    the file is new, and every hunk applies to the new content.
    """
    if not patch.strip():
        return PatchFileList(files=())

    order: list[str] = []
    change_kinds: dict[str, set[FileChangeKind]] = {}
    for fragment in split_patch(patch):
        path, change_kind = _fragment_path_and_change_kind(fragment)
        if path is None or change_kind is None:
            continue
        if path not in change_kinds:
            change_kinds[path] = set()
            order.append(path)
        change_kinds[path].add(change_kind)

    files = tuple(
        PatchFileEntry(
            path=path,
            change_kind=min(change_kinds[path], key=lambda d: _CHANGE_KIND_RANK[d]),
        )
        for path in order
    )
    return PatchFileList(files=files)


__all__ = [
    "FileChangeKind",
    "PatchFileEntry",
    "PatchFileList",
    "build_patch_file_list",
]
