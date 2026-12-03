"""Scan unified diff hunks without applying path filters."""

from __future__ import annotations

import re
from dataclasses import dataclass
from collections.abc import Iterator

_HUNK_HEADER = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


@dataclass
class ScannedHunk:
    old_path: str
    new_path: str
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    lines: list[str]


def scan_hunks(
    diff: str, *, file_header_indices: set[int] | None = None
) -> Iterator[ScannedHunk]:
    """Yield hunk data, using declared line counts to distinguish file headers."""
    lines = diff.splitlines()
    old_path = new_path = ""
    i = 0
    while i < len(lines):
        line = lines[i]
        if (
            line.startswith("--- ")
            and i + 1 < len(lines)
            and lines[i + 1].startswith("+++ ")
        ):
            if file_header_indices is not None:
                file_header_indices.add(i)
            old_path = line[4:].strip().removeprefix("a/")
            new_path = lines[i + 1][4:].strip().removeprefix("b/")
            i += 2
            continue
        match = _HUNK_HEADER.match(line)
        if not match:
            i += 1
            continue
        old_start = int(match.group(1))
        old_count = int(match.group(2)) if match.group(2) is not None else 1
        new_start = int(match.group(3))
        new_count = int(match.group(4)) if match.group(4) is not None else 1
        old_seen = new_seen = 0
        body: list[str] = []
        i += 1
        while i < len(lines):
            line = lines[i]
            if _HUNK_HEADER.match(line) or line.startswith("diff --git "):
                break
            header_pair = (
                line.startswith("--- ")
                and i + 1 < len(lines)
                and lines[i + 1].startswith("+++ ")
            )
            if header_pair and (old_seen >= old_count or new_seen >= new_count):
                break
            body.append(line)
            if line.startswith((" ", "-")):
                old_seen += 1
            if line.startswith((" ", "+")):
                new_seen += 1
            i += 1
        if old_path and new_path:
            yield ScannedHunk(
                old_path,
                new_path,
                old_start,
                old_count,
                new_start,
                new_count,
                body,
            )
