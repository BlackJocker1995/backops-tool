"""Read selected upstream changes with expanded source context, without tree edits."""

from __future__ import annotations

import difflib
import subprocess
from collections.abc import Callable
from pathlib import Path

from backops.core.operator_extraction.diff_parser import parse_hunks


class SourceDiffReader:
    def __init__(
        self,
        project_path: Path | None,
        source_commit: str | None,
        patch: str,
        *,
        check_access: Callable[[], str | None] | None = None,
    ):
        self.check_access = check_access
        self.project_path = project_path
        self.source_commit = source_commit
        self.hunks = parse_hunks(patch)
        self._refs: tuple[str, str] | None = None

    def _git(self, *args: str) -> str:
        result = subprocess.run(
            ["git", "-C", str(self.project_path), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
        )
        if result.returncode:
            raise ValueError("source Git object unavailable")
        return result.stdout

    def _expanded(self, path: str, context_lines: int) -> str:
        hunks = [h for h in self.hunks if h.file_path == path]
        if not hunks:
            raise ValueError("path is not in the selected upstream patch")
        if self.project_path is None or not self.source_commit:
            raise ValueError(
                "source commit unavailable; expanded context cannot be read"
            )
        if self._refs is None:
            commit = self._git(
                "rev-parse",
                "--verify",
                "--end-of-options",
                f"{self.source_commit}^{{commit}}",
            ).strip()
            parent = self._git("rev-parse", "--verify", f"{commit}^1").strip()
            self._refs = (parent, commit)
        parent, _ = self._refs
        first = hunks[0]
        old_path = first.old_file_path or path
        before = (
            []
            if first.file_created
            else self._git("show", f"{parent}:{old_path}").splitlines(keepends=True)
        )
        after: list[str] = []
        cursor = 0
        for hunk in hunks:
            old: list[str] = []
            new: list[str] = []
            previous = ""
            for line in hunk.lines:
                if line.startswith("\\ No newline at end of file"):
                    if previous in (" ", "-") and old:
                        old[-1] = old[-1].removesuffix("\n")
                    if previous in (" ", "+") and new:
                        new[-1] = new[-1].removesuffix("\n")
                    continue
                if not line or line[0] not in " +-":
                    continue
                previous = line[0]
                if previous in (" ", "-"):
                    old.append(line[1:] + "\n")
                if previous in (" ", "+"):
                    new.append(line[1:] + "\n")
            start = hunk.old_start - 1 if hunk.old_count else hunk.old_start
            if (
                len(old) != hunk.old_count
                or len(new) != hunk.new_count
                or start < cursor
                or start > len(before)
                or before[start : start + len(old)] != old
            ):
                raise ValueError("selected patch does not match the source pre-image")
            after.extend(before[cursor:start])
            after.extend(new)
            cursor = start + len(old)
        after.extend(before[cursor:])
        lines = difflib.unified_diff(
            before,
            after,
            fromfile="/dev/null" if first.file_created else f"a/{old_path}",
            tofile="/dev/null" if first.file_deleted else f"b/{path}",
            n=context_lines,
        )
        return "".join(
            line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
            for line in lines
        )

    def view_diff(
        self,
        path: str = "",
        context_lines: int = 20,
        start_line: int = 1,
        max_lines: int = 200,
    ) -> str:
        """Read the selected upstream patch with expanded, unchanged source context.

        Use this when a hunk omits enclosing branches or the target lacks its old
        code. This is an upstream diff, not a diff of current target edits.
        Context differences are not additional change requirements. Read-only.

        Args:
            path: Exact upstream patch path; omit to list available paths.
            context_lines: Unchanged lines on each side (0-2000).
            start_line: First output diff line, 1-based; keep context_lines fixed when paging.
            max_lines: Maximum output diff lines (1-200).
        """
        if self.check_access is not None:
            error = self.check_access()
            if error:
                return error
        paths = sorted({h.file_path for h in self.hunks})
        if not path:
            return (
                "Upstream patch paths:\n" + "\n".join(paths)
                if paths
                else "ERROR: no upstream patch is available"
            )
        if not (
            0 <= context_lines <= 2000 and start_line >= 1 and 1 <= max_lines <= 200
        ):
            return (
                "ERROR: context_lines must be 0-2000, start_line >= 1, max_lines 1-200"
            )
        try:
            lines = self._expanded(path, context_lines).splitlines()
        except (ValueError, OSError, UnicodeError, subprocess.TimeoutExpired) as exc:
            return f"ERROR: cannot expand upstream diff: {exc}"
        if start_line > len(lines):
            return f"ERROR: diff has {len(lines)} lines"
        assert self._refs is not None
        parent, commit = self._refs
        output = []
        size = 0
        for line in lines[start_line - 1 : start_line - 1 + max_lines]:
            shown = line if len(line) <= 1000 else line[:1000] + " ... [line truncated]"
            if size + len(shown) + 1 > 12000:
                break
            output.append(shown)
            size += len(shown) + 1
        end = start_line + len(output) - 1
        header = (
            f"Selected upstream patch: {path}\nSource parent: {parent}\n"
            f"Source commit: {commit}\nDiff lines {start_line}-{end}/{len(lines)}; context_lines={context_lines}\n"
        )
        continuation = (
            f"\n[Output truncated; continue with start_line={end + 1}, same path and context_lines.]"
            if end < len(lines)
            else ""
        )
        return header + "\n".join(output) + continuation
