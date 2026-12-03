"""Differential existence check: run the frontend on a file's base and updated
content on disk and report only the existence violations the update introduced."""

from __future__ import annotations

import hashlib
import os
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

from backops.core.execution.match_normalization import unchanged_line_map
from loguru import logger

from backops.core.execution.existence.backends import (
    BASE_TRUNCATING_KINDS,
    BuildContextUnavailable,
    CheckerError,
    CheckerCrashError,
    Diag,
    is_existence_class,
    resolve_python2_tool,
    run_python2,
    run_backend,
)
from backops.core.execution.existence.classify import (
    ClassifyContext,
    category,
    classify,
    names_entity,
    subject_name,
)
from backops.core.execution.existence.introduced import (
    patch_defined_by_file,
    patch_defined_elsewhere,
)
from backops.core.execution.existence.python_version import (
    project_python_major,
    resolve_python_major,
)
from backops.core.languages import existence_backend_for_path, profile_for_path

log = logger.bind(component="ExistenceCheck")

Violation = tuple[str, int, str]


def _normalize(rel_path: str) -> str:
    if os.path.isabs(rel_path):
        raise ValueError(f"path must be relative to the project root: {rel_path}")
    norm = os.path.normpath(rel_path)
    if norm in (os.curdir, os.pardir) or norm.startswith(os.pardir + os.sep):
        raise ValueError(f"path is not a file inside the project root: {rel_path}")
    return norm


def _encode(content: str) -> bytes:
    return content.encode("utf-8", "surrogateescape")


@contextmanager
def overlay_file(root: Path, rel_path: str, content: str) -> Iterator[None]:
    """Write *content* to ``root/rel_path`` and restore the prior state on exit."""
    with ProjectOverlay(root, empty_removes=False) as overlay:
        overlay.write({rel_path: content})
        yield


class ProjectOverlay:
    """Materialize snapshot files in a project worktree and restore prior bytes.

    When ``empty_removes`` is True (default), empty content means the file is
    absent (deleted or never created).  When False, empty content writes an
    empty file.  ``on_change`` fires whenever disk state changes.
    """

    def __init__(
        self,
        root: Path,
        on_change: Callable[[], None] | None = None,
        *,
        empty_removes: bool = True,
    ) -> None:
        self._root = Path(root)
        self._originals: dict[str, bytes | None] = {}
        self._created_dirs: list[Path] = []
        self.on_change = on_change
        self._empty_removes = empty_removes

    def __enter__(self) -> ProjectOverlay:
        return self

    def __exit__(self, *args: object) -> None:
        self.restore()

    def write(
        self,
        files: Mapping[str, str],
        *,
        empty_removes: bool | None = None,
    ) -> None:
        remove_empty = self._empty_removes if empty_removes is None else empty_removes
        changed = False
        for rel, content in files.items():
            norm = _normalize(rel)
            path = self._root / norm
            exists = path.exists()
            if remove_empty and not content:
                if norm not in self._originals:
                    if not exists:
                        continue
                    self._originals[norm] = path.read_bytes()
                if exists:
                    path.unlink()
                    changed = True
                continue
            data = _encode(content)
            if exists and path.read_bytes() == data:
                continue
            if norm not in self._originals:
                self._originals[norm] = path.read_bytes() if exists else None
            self._make_parents(path)
            path.write_bytes(data)
            changed = True
        if changed:
            self._notify()

    def restore(self) -> None:
        touched = bool(self._originals)
        for norm, original in self._originals.items():
            path = self._root / norm
            try:
                if original is None:
                    path.unlink(missing_ok=True)
                else:
                    path.write_bytes(original)
            except OSError as exc:
                log.warning("failed to restore {}: {}", norm, exc)
        self._originals.clear()
        for directory in reversed(self._created_dirs):
            try:
                directory.rmdir()
            except OSError:
                pass
        self._created_dirs.clear()
        if touched:
            self._notify()

    def _make_parents(self, path: Path) -> None:
        missing: list[Path] = []
        parent = path.parent
        while not parent.exists():
            missing.append(parent)
            parent = parent.parent
        for directory in reversed(missing):
            directory.mkdir()
            self._created_dirs.append(directory)

    def _notify(self) -> None:
        if self.on_change is not None:
            self.on_change()


class ExistenceCheck:
    """Judge whether an edit introduces references to entities the target lacks."""

    def __init__(
        self,
        project_path: Path,
        source_commit: str = "",
        patch_text: str = "",
        ecosystem: str = "",
    ) -> None:
        self._root = Path(project_path)
        self._ecosystem = ecosystem
        self._source_commit = source_commit
        self._patch_defined_by_file = patch_defined_by_file(
            self._root, source_commit, patch_text
        )
        self._base_cache: dict[tuple[str, str], list[Diag]] = {}
        self._unchecked_files: set[str] = set()
        self._unrunnable_files: set[str] = set()
        self._project_python_major = project_python_major(self._root)
        self._python_majors: dict[str, int] = {}

    @property
    def root(self) -> Path:
        """The project root the frontend runs against."""
        return self._root

    @property
    def ecosystem(self) -> str:
        """Configured project ecosystem scheme."""
        return self._ecosystem

    def supports_path(self, file_path: str) -> bool:
        """Whether an existence backend is configured for *file_path* in this project."""
        return (
            existence_backend_for_path(
                file_path, ecosystem=self._ecosystem, project_path=self._root
            )
            is not None
        )

    @staticmethod
    def supports(
        file_path: str,
        *,
        ecosystem: str = "",
        project_path: Path | None = None,
    ) -> bool:
        """Whether a backend is registered; runtime context may still be absent."""
        return (
            existence_backend_for_path(
                file_path, ecosystem=ecosystem, project_path=project_path
            )
            is not None
        )

    def invalidate(self) -> None:
        """Drop cached base diagnostics; call whenever other files on disk change."""
        self._base_cache.clear()

    def unchecked_files(self) -> set[str]:
        """Files without an applicable analysis context, including non-kernel
        C projects and kernel files without compile commands or includer TUs.
        These are recorded per file, never silently treated as checked.
        """
        return set(self._unchecked_files)

    def restore_unchecked(self, files: Iterable[str]) -> None:
        """Restore the recorded unchecked-file set after a reverted check."""
        self._unchecked_files = set(files)
        self._unrunnable_files &= self._unchecked_files

    def _fix_major(self, rel: str, content: str, tool: Path | None) -> bool:
        """Fix the python checker major for *rel*; False means no compiler
        accepts the base and the file is recorded as unchecked.
        """
        if self._project_python_major is not None:
            self._python_majors[rel] = self._project_python_major
            return True
        resolved = resolve_python_major(content, rel, tool)
        if resolved is None:
            self._unchecked_files.add(rel)
            self._unrunnable_files.add(rel)
            log.warning(
                "existence backend python: no compiler accepts the base of "
                "{}; recording the file as unchecked",
                rel,
            )
            return False
        self._python_majors[rel] = resolved
        log.debug("fixed target Python {} for {}", resolved, rel)
        return True

    def preflight(self, file_paths: Iterable[str]) -> None:
        """Fix the python checker major from pristine target bytes, before
        any edit; files missing from the target tree fall back to the
        per-check path in :meth:`violations`.
        """
        tool = resolve_python2_tool()
        for file_path in file_paths:
            rel = _normalize(file_path)
            if (
                existence_backend_for_path(
                    rel, ecosystem=self._ecosystem, project_path=self._root
                )
                != "python"
                or rel in self._python_majors
            ):
                continue
            path = self._root / rel
            if not path.is_file():
                continue
            try:
                content = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            self._fix_major(rel, content, tool)
        if tool is None and 2 in self._python_majors.values():
            raise CheckerError(
                "target project declares Python 2 but no python2 interpreter "
                "is available; configure BACKOPS_PYTHON2, "
                "~/software/python2/bin/python2.7, or PATH"
            )

    def violations(
        self,
        file_path: str,
        base_content: str,
        updated_content: str,
    ) -> list[Violation]:
        """Return ``(category, line, message)`` for every introduced violation.

        A surviving diagnostic is exempt only when the patch defines its name
        in a file other than *file_path*: that reference may resolve once the
        whole patch lands.  A name the patch attributes to *file_path* itself
        is not exempt — the candidate is judged whole, so an unresolved
        reference to it is a measured fact.

        Raises :class:`~.backends.CheckerError` when the frontend cannot run and
        ``ValueError`` for a path outside the project root.
        """
        rel = _normalize(file_path)
        if base_content == updated_content:
            return []
        backend_id = existence_backend_for_path(
            rel, ecosystem=self._ecosystem, project_path=self._root
        )
        if backend_id is None:
            if (
                profile_for_path(
                    rel, ecosystem=self._ecosystem, project_path=self._root
                )
                is not None
            ):
                self._unchecked_files.add(rel)
                self._unrunnable_files.add(rel)
            return []
        if rel in self._unrunnable_files:
            return []
        if not updated_content.strip():
            return []
        if backend_id == "python" and rel not in self._python_majors:
            if not self._fix_major(rel, base_content, resolve_python2_tool()):
                return []

        try:
            base_diags = self._base_diagnostics(backend_id, rel, base_content)
        except CheckerCrashError as exc:
            self._unchecked_files.add(rel)
            self._unrunnable_files.add(rel)
            log.warning(
                "existence backend {} crashed on {}: {}; recording the file as unchecked",
                backend_id,
                rel,
                exc,
            )
            return []
        except BuildContextUnavailable as exc:
            self._unchecked_files.add(rel)
            self._unrunnable_files.add(rel)
            log.warning(
                "existence backend {}: no context for {}: {}", backend_id, rel, exc
            )
            return []
        truncating = BASE_TRUNCATING_KINDS.get(backend_id, frozenset())
        truncating_diag = next((d for d in base_diags if d.kind in truncating), None)
        if truncating_diag is not None:
            with overlay_file(self._root, rel, updated_content):
                post = self._run_post_frontend(backend_id, rel)
            if post is None:
                return []
            if not any(d.kind in truncating for d in post):
                self._base_cache.pop(self._base_cache_key(rel, base_content), None)
                try:
                    refreshed = self._base_diagnostics(backend_id, rel, base_content)
                except (CheckerCrashError, BuildContextUnavailable):
                    refreshed = base_diags
                if not any(d.kind in truncating for d in refreshed):
                    self._unchecked_files.discard(rel)
                    with overlay_file(self._root, rel, updated_content):
                        return self._post_violations(
                            backend_id, rel, base_content, updated_content, refreshed, post
                        )
                base_diags = refreshed
                truncating_diag = next(d for d in base_diags if d.kind in truncating)
            # The base diagnostics are incomplete, so full existence diffing
            # cannot run.  Record the file as unchecked, then conservatively
            # check changed/added lines in post for syntax errors and new
            # unresolved includes.
            self._unchecked_files.add(rel)
            log.warning(
                "existence backend {}: base analysis for {} has an unresolved "
                "include (truncated diagnostics); recording the file as unchecked: {}",
                backend_id,
                rel,
                truncating_diag.message,
            )
            with overlay_file(self._root, rel, updated_content):
                return self._truncated_base_post_violations(
                    backend_id, rel, base_content, updated_content, post, truncating
                )
        with overlay_file(self._root, rel, updated_content):
            post = self._run_post_frontend(backend_id, rel)
            if post is None:
                return []
            return self._post_violations(
                backend_id, rel, base_content, updated_content, base_diags, post
            )

    def _post_violations(
        self,
        backend_id: str,
        rel: str,
        base_content: str,
        updated_content: str,
        base_diags: list[Diag],
        post: list[Diag],
    ) -> list[Violation]:
        line_map = unchanged_line_map(base_content, updated_content)
        base_entity_keys: set[tuple[str, str]] = set()
        allowed_unnamed: Counter[tuple[str, int, str]] = Counter()
        for d in base_diags:
            if d.file != rel or not (
                is_existence_class(backend_id, d)
                or d.syntax
                and backend_id in ("python", "c_linux_kernel")
            ):
                continue
            if names_entity(backend_id, d):
                base_entity_keys.add((d.kind, d.message))
            else:
                mapped_line = line_map.get(d.line)
                if mapped_line is not None:
                    allowed_unnamed[(d.kind, mapped_line, d.message)] += 1

        ctx = ClassifyContext(
            root=self._root,
            source_commit=self._source_commit,
            file_path=rel,
            content=updated_content,
            post_diags=tuple(post),
        )
        exempt_names = patch_defined_elsewhere(self._patch_defined_by_file, rel)
        seen: set[tuple[str, int, str]] = set()
        violations: list[Violation] = []
        counts = {"external": 0, "in_tree": 0, "introduced": 0}
        for d in post:
            if d.file != rel or not (
                is_existence_class(backend_id, d)
                or d.syntax
                and backend_id in ("python", "c_linux_kernel")
            ):
                continue
            if names_entity(backend_id, d):
                if (d.kind, d.message) in base_entity_keys:
                    continue
            else:
                unnamed_key = (d.kind, d.line, d.message)
                if allowed_unnamed[unnamed_key] > 0:
                    allowed_unnamed[unnamed_key] -= 1
                    continue
            dedup_key = (d.kind, d.line, d.message)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            if d.syntax:
                violations.append(("syntax_error", d.line, d.message))
                continue
            name = subject_name(backend_id, d)
            if name and name in exempt_names:
                counts["introduced"] += 1
                log.debug(
                    "existence exempts {}:{} [{}] '{}': patch defines it in another file",
                    rel,
                    d.line,
                    d.kind,
                    name,
                )
                continue
            verdict = classify(backend_id, d, ctx)
            if verdict != "violation":
                counts[verdict] += 1
                continue
            violations.append((category(backend_id, d), d.line, d.message))

        log.debug(
            "existence backend={} file={} violations={} external={} in_tree={} "
            "patch_defined={}",
            backend_id,
            rel,
            len(violations),
            counts["external"],
            counts["in_tree"],
            counts["introduced"],
        )
        for kind, line, message in violations:
            log.debug("  violation @{} {}: {}", line, kind, message)
        return violations

    def _run_post_frontend(self, backend_id: str, rel: str) -> list[Diag] | None:
        try:
            return self._run_frontend(backend_id, rel)
        except CheckerCrashError as exc:
            self._unchecked_files.add(rel)
            log.warning(
                "existence backend {} crashed on {}: {}; recording the file as unchecked",
                backend_id,
                rel,
                exc,
            )
            return None
        except BuildContextUnavailable as exc:
            self._unchecked_files.add(rel)
            log.warning(
                "existence backend {}: no context for {}: {}", backend_id, rel, exc
            )
            return None

    def _truncated_base_post_violations(
        self,
        backend_id: str,
        rel: str,
        base_content: str,
        updated_content: str,
        post: list[Diag],
        truncating: frozenset[str],
    ) -> list[Violation]:
        """Conservative post-edit check when the base analysis truncated.

        Only reports syntax errors and unresolved includes located on changed
        or added lines of *rel*, so unchanged lines below a base truncation
        point cannot become false positives.
        """
        line_map = unchanged_line_map(base_content, updated_content)
        total_lines = len(updated_content.splitlines())
        changed_lines = set(range(1, total_lines + 1)) - set(line_map.values())
        ctx = ClassifyContext(
            root=self._root,
            source_commit=self._source_commit,
            file_path=rel,
            content=updated_content,
            post_diags=tuple(post),
        )
        seen: set[tuple[str, int, str]] = set()
        violations: list[Violation] = []
        for d in post:
            if d.file != rel or d.line not in changed_lines:
                continue
            dedup_key = (d.kind, d.line, d.message)
            if dedup_key in seen:
                continue
            if d.syntax and backend_id in ("python", "c_linux_kernel"):
                seen.add(dedup_key)
                violations.append(("syntax_error", d.line, d.message))
                continue
            if d.kind in truncating:
                seen.add(dedup_key)
                if classify(backend_id, d, ctx) == "violation":
                    violations.append((category(backend_id, d), d.line, d.message))
        return violations

    @staticmethod
    def _base_cache_key(rel: str, base_content: str) -> tuple[str, str]:
        return (rel, hashlib.sha1(_encode(base_content)).hexdigest())

    def _base_diagnostics(
        self, backend_id: str, rel: str, base_content: str
    ) -> list[Diag]:
        if not base_content.strip():
            return []
        key = self._base_cache_key(rel, base_content)
        cached = self._base_cache.get(key)
        if cached is None:
            with overlay_file(self._root, rel, base_content):
                cached = self._run_frontend(backend_id, rel)
            self._base_cache[key] = cached
        return cached

    def _run_frontend(self, backend_id: str, rel: str) -> list[Diag]:
        if backend_id == "python" and self._python_majors[rel] == 2:
            return run_python2(self._root, rel)
        return run_backend(backend_id, self._root, rel)


__all__ = ["ExistenceCheck", "ProjectOverlay", "Violation", "overlay_file"]
