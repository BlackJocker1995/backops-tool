"""FileAdapter shell, read-only upstream diff, and checked submission."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
from typing import Literal

from loguru import logger

from backops.core.execution.existence import (
    CheckerError,
    ExistenceCheck,
    ProjectOverlay,
)
from backops.core.execution.checks import (
    CheckChain,
    CheckContext,
    build_check_chain,
)
from backops.core.agents.tools import safe_join
from agno.tools import Toolkit
from shared.native_shell import NativeShell
from shared.runner.isolated_git import init_isolated_git_workspace, run_git
from shared.runner.task_artifacts import task_dir
from backops.core.agents.source_diff import SourceDiffReader

log = logger.bind(component="FileAdapterTool.bash")
_BYTECODE_SUFFIXES = (".pyc", ".pyo")


@dataclass(frozen=True)
class _Entry:
    mode: int
    data: bytes = b""


# Per-path stat tuple recorded alongside a scan; all four values must change
# for a write to be seen as content worth re-reading.
_STAT_KEY = tuple[int, int, int, int]


def _read_tree(
    root: Path,
    previous: dict[str, _Entry] | None = None,
    stats: dict[str, _STAT_KEY] | None = None,
    *,
    ignore_root_git: bool = False,
    ignore_bytecode: bool = False,
) -> dict[str, _Entry]:
    """Record files, links, modes, and empty directories without following links.

    When *stats* is given, a path whose recorded ``(mode, size, mtime_ns,
    inode)`` tuple is unchanged since the previous scan reuses *previous*'s
    entry instead of re-reading the file, so unchanged repository content is
    not read again on every scan. A write that preserves all four stat values
    is not detected as a change. When *ignore_root_git* is set, the top-level
    ``.git`` metadata directory is skipped so isolated Git refs can live in the
    private workspace without being hashed or tracked as source edits. When
    *ignore_bytecode* is set, ``__pycache__`` directories and ``.pyc``/``.pyo``
    files are skipped so commands such as ``py_compile`` do not pollute scope
    tracking.
    """
    entries: dict[str, _Entry] = {}
    if not root.is_dir() or root.is_symlink():
        return entries

    def _walk(dir_path: Path | str, prefix: str) -> None:
        with os.scandir(dir_path) as it:
            for entry in it:
                if ignore_root_git and not prefix and entry.name == ".git":
                    continue
                rel = f"{prefix}{entry.name}" if prefix else entry.name
                st = entry.stat(follow_symlinks=False)
                mode = st.st_mode
                if ignore_bytecode and (
                    (stat.S_ISDIR(mode) and entry.name == "__pycache__")
                    or (stat.S_ISREG(mode) and entry.name.endswith(_BYTECODE_SUFFIXES))
                ):
                    continue
                stat_key = (mode, st.st_size, st.st_mtime_ns, st.st_ino)
                cached = (
                    previous.get(rel)
                    if stats is not None and previous is not None
                    else None
                )
                if cached is not None and stats.get(rel) == stat_key:
                    entries[rel] = cached
                else:
                    if stat.S_ISLNK(mode):
                        data = os.fsencode(os.readlink(entry.path))
                    elif stat.S_ISREG(mode):
                        with open(entry.path, "rb") as fh:
                            data = fh.read()
                    else:
                        data = b""
                    entries[rel] = _Entry(mode, data)
                if stats is not None:
                    stats[rel] = stat_key
                if stat.S_ISDIR(mode):
                    _walk(entry.path, f"{rel}/")

    _walk(root, "")
    if stats is not None:
        for rel in [path for path in stats if path not in entries]:
            del stats[rel]
    return entries


def _restore_tree(
    root: Path,
    entries: dict[str, _Entry],
    *,
    current: dict[str, _Entry] | None = None,
    ignore_root_git: bool = False,
    ignore_bytecode: bool = False,
) -> None:
    """Restore a rejected command's private tree, including path-type changes."""
    if root.is_symlink() or (root.exists() and not root.is_dir()):
        root.unlink()
    root.mkdir(exist_ok=True)
    if current is None:
        current = _read_tree(
            root,
            ignore_root_git=ignore_root_git,
            ignore_bytecode=ignore_bytecode,
        )
    changed = {
        p for p in current.keys() | entries.keys() if current.get(p) != entries.get(p)
    }
    for path in sorted(changed, key=lambda p: len(Path(p).parts), reverse=True):
        target = root / path
        if target.is_symlink() or (target.exists() and not target.is_dir()):
            target.unlink()
        elif target.is_dir() and not (
            path in entries and stat.S_ISDIR(entries[path].mode)
        ):
            # New directory may still contain ignored bytecode caches (__pycache__).
            shutil.rmtree(target)
    for path in sorted(changed & entries.keys(), key=lambda p: len(Path(p).parts)):
        target = root / path
        entry = entries[path]
        target.parent.mkdir(parents=True, exist_ok=True)
        if stat.S_ISDIR(entry.mode):
            target.mkdir(exist_ok=True)
        elif stat.S_ISLNK(entry.mode):
            target.symlink_to(os.fsdecode(entry.data))
        else:
            target.write_bytes(entry.data)
        if not stat.S_ISLNK(entry.mode):
            target.chmod(stat.S_IMODE(entry.mode))


class FileAdapterToolkit(Toolkit):
    """Expose bash, view_diff, and finish_task; collect edits and validate on submission.

    Use as a context manager. Source changes stay in the task copy. Existence
    checks temporarily materialize the whole candidate in the caller's tree,
    preserving its Git history and restoring all overlaid files on every exit.
    """

    def __init__(
        self,
        workspace_path: Path,
        file_path: str,
        *,
        existence_check: ExistenceCheck | None = None,
        check_chain: CheckChain | None = None,
        create_mode: bool = False,
        corresponding_file_mode: bool = False,
        original_content: str | None = None,
        current_content: str | None = None,
        source_commit: str | None = None,
        source_commit_message: str = "",
        upstream_patch: str = "",
        timeout: float = 60,
        output_limit: int = 8000,
    ) -> None:
        super().__init__(name="file_adapter_tools")
        if create_mode and corresponding_file_mode:
            raise ValueError(
                "FileAdapter create and corresponding_file modes are mutually exclusive"
            )
        self._workspace = workspace_path.resolve()
        target = safe_join(self._workspace, file_path)
        if (
            target is None
            or target == self._workspace
            or target.is_dir()
            or ".git" in Path(file_path).parts
            or (self._workspace / file_path).is_symlink()
        ):
            raise ValueError(f"Invalid FileAdapter target path: {file_path}")
        self._file_path = target.relative_to(self._workspace).as_posix()
        self._existence_check = existence_check
        self._check_chain = check_chain
        self._create_mode = create_mode
        self._corresponding_file_mode = corresponding_file_mode
        self._locked = False
        self._original_content = original_content
        self._accepted_contents: dict[str, str] = {}
        self._accepted_tree: dict[str, _Entry] | None = None
        self._stat_cache: dict[str, _STAT_KEY] = {}
        self._git_refs: tuple[str, ...] = ()
        self.checker_error: CheckerError | None = None
        self.blocker = ""
        self.no_corresponding_file = False
        self.no_changes_needed = False
        self.summary = ""
        self.terminal_output: str | None = None
        temp_parent = self._resolve_temp_parent()
        self._directory = tempfile.TemporaryDirectory(
            prefix="backops-file_adapter-",
            dir=str(temp_parent) if temp_parent is not None else None,
        )
        try:
            self.work = Path(self._directory.name) / "work"
            if self.work.is_relative_to(self._workspace):
                raise ValueError(
                    "FileAdapter temporary directory must be outside the source tree"
                )
            shutil.copytree(
                self._workspace,
                self.work,
                symlinks=True,
                ignore=shutil.ignore_patterns(".git"),
            )
            if (
                current_content is not None
                and not create_mode
                and not corresponding_file_mode
            ):
                primary = self.work / self._file_path
                primary.parent.mkdir(parents=True, exist_ok=True)
                primary.write_text(current_content, encoding="utf-8")
            self._git_refs = self._setup_isolated_git(
                source_commit, source_commit_message
            )
            self._base = _read_tree(
                self.work,
                stats=self._stat_cache,
                ignore_root_git=bool(self._git_refs),
                ignore_bytecode=True,
            )
            self._state = self._base
            self._shell = NativeShell(
                Path(self._directory.name),
                self.work,
                timeout=timeout,
                output_limit=output_limit,
            )
            ready = self._shell.execute("true")
            if ready.returncode != 0:
                raise RuntimeError(f"Native shell startup failed: {ready.output}")
        except BaseException:
            self.close()
            raise
        self._source_diff = SourceDiffReader(
            self._workspace, source_commit, upstream_patch
        )
        self.register(self.bash)
        self.register(self._source_diff.view_diff)
        self.register(self.finish_task)

    def __enter__(self) -> FileAdapterToolkit:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def close(self) -> None:
        self._directory.cleanup()

    def _resolve_temp_parent(self) -> Path | None:
        """Keep temporary source copies inside the task dir when outside workspace."""
        root = task_dir()
        if root is None:
            return None
        candidate = (root / "tmp").resolve()
        if candidate.is_relative_to(self._workspace):
            return None
        candidate.mkdir(parents=True, exist_ok=True)
        return candidate

    def _setup_isolated_git(
        self,
        source_commit: str | None,
        source_commit_message: str,
    ) -> tuple[str, ...]:
        """Populate ``self.work/.git`` with isolated target/source refs when backed by Git."""
        if not (self._workspace / ".git").exists():
            return ()
        try:
            run_git(self._workspace, "rev-parse", "--verify", "HEAD^{tree}")
        except (subprocess.CalledProcessError, OSError):
            return ()
        resolved_source = source_commit or None
        if resolved_source:
            try:
                run_git(
                    self._workspace,
                    "rev-parse",
                    "--verify",
                    f"{resolved_source}^{{tree}}",
                )
            except (subprocess.CalledProcessError, OSError):
                log.warning(
                    "source_commit {!r} unavailable in {}; initializing target-now only",
                    resolved_source,
                    self._workspace,
                )
                resolved_source = None
        return init_isolated_git_workspace(
            self._workspace,
            self.work,
            "HEAD",
            source_commit=resolved_source,
            source_commit_message=source_commit_message,
        )

    @property
    def git_refs(self) -> tuple[str, ...]:
        """Isolated Git refs exposed inside ``self.work``."""
        return self._git_refs

    def target_path(self) -> str:
        return self._file_path

    @property
    def accepted_files(self) -> dict[str, str]:
        if not self._accepted_contents:
            raise ValueError("No FileAdapter submission has been accepted")
        return dict(self._accepted_contents)

    def validation_succeeded(self) -> bool:
        return bool(
            self.terminal_output is not None
            and not self.blocker
            and self._accepted_contents
            and _read_tree(
                self.work,
                self._state,
                self._stat_cache,
                ignore_root_git=bool(self._git_refs),
                ignore_bytecode=True,
            )
            == self._accepted_tree
        )

    def bash(self, command: str) -> str:
        """Execute Bash in the private source tree; only that task directory is writable.

        Use cat/sed/grep/find, git (for read-only inspection of any isolated
        refs shown in the prompt), and inline Python (`python3 - <<'EOF'`) or
        scratch scripts under `"$TMPDIR"` to inspect and edit repository files.
        Do not create temporary scripts or backup files inside the repository.
        Each call starts at the repository root with a fresh shell, private HOME
        and TMPDIR, a 60-second timeout, and bounded combined stdout/stderr.
        There is no network access. Only the target file is writable; other
        repository files are read-only.

        When ready to submit or report a blocker, call `finish_task` instead of
        printing control markers in bash.

        Args:
            command: Bash command or script to execute.
        """
        if self.terminal_output is not None:
            return "ERROR: submission was already accepted; no further commands are executed."
        log.debug("bash command: {}", command)
        result = self._shell.execute(command)
        ignore_git = bool(self._git_refs)
        current = _read_tree(
            self.work,
            self._state,
            self._stat_cache,
            ignore_root_git=ignore_git,
            ignore_bytecode=True,
        )
        error = self._scope_error(current)
        if error:
            _restore_tree(
                self.work,
                self._state,
                current=current,
                ignore_root_git=ignore_git,
                ignore_bytecode=True,
            )
            return f"ERROR: {error}; this command's source changes were restored.\n{result.output}"
        self._state = current
        log.debug("bash exit={} output={}", result.returncode, result.output)
        return f"<returncode>{result.returncode}</returncode>\n{result.exception_info}\n<output>\n{result.output}</output>"

    def finish_task(
        self,
        summary: str = "",
        status: Literal[
            "completed",
            "blocked",
            "no_corresponding_file",
            "no_changes_needed",
        ] = "completed",
    ) -> str:
        """Validate and submit edits, or declare a terminal status.

        Args:
            summary: Concise summary of edits, or inspected evidence explaining
                why the task is blocked / has no corresponding file / needs no
                further changes.
            status:
                - ``completed``: validate current edits and submit on pass;
                  diagnostics are returned on failure so edits can continue.
                - ``blocked``: stop without accepting edits when the upstream
                  intent cannot be adapted.
                - ``no_corresponding_file``: corresponding-file mode only, when
                  inspection confirms no corresponding file exists and the tree
                  is unmodified.
                - ``no_changes_needed``: outside create/corresponding-file modes,
                  when the tree is unmodified and remaining upstream intent is
                  inapplicable or already satisfied.
        """
        if self.terminal_output is not None:
            return "ERROR: submission was already accepted; no further commands are executed."
        if status == "completed":
            return self._submit(summary)
        if status == "blocked":
            if not summary.strip():
                return "ERROR: status='blocked' requires a summary with inspected evidence."
            self.blocker = self.summary = summary
            self.terminal_output = f"Rewrite blocked: {summary}"
            return self.terminal_output
        if status == "no_corresponding_file":
            if not self._corresponding_file_mode:
                return "ERROR: status='no_corresponding_file' is only valid in corresponding-file mode."
            if self._state != self._base:
                return (
                    "VERIFY FAILED: working tree has uncommitted edits; submit them with "
                    "status='completed' or revert them before declaring no_corresponding_file."
                )
            if not summary.strip():
                return (
                    "ERROR: status='no_corresponding_file' requires searched paths/symbols "
                    "and reason in summary."
                )
            return self._declare_no_corresponding_file(summary)
        if status == "no_changes_needed":
            return self._declare_no_changes_needed(summary)
        return (
            "ERROR: status must be completed, blocked, no_corresponding_file, "
            "or no_changes_needed."
        )

    def _scope_error(self, current: dict[str, _Entry]) -> str:
        if not self.work.is_dir() or self.work.is_symlink():
            return "the task source root must remain a directory"
        changed = {
            p
            for p in current.keys() | self._state.keys()
            if current.get(p) != self._state.get(p)
        }
        files = [
            p
            for p in sorted(changed)
            if not stat.S_ISDIR((current.get(p) or self._state[p]).mode)
        ]
        for path in changed:
            if ".git" in Path(path).parts:
                return "Git metadata cannot be created or edited"
            before, after = self._state.get(path), current.get(path)
            if after and not (stat.S_ISDIR(after.mode) or stat.S_ISREG(after.mode)):
                return f"only regular source files may be edited: {path}"
            if before and after and before.mode != after.mode:
                return f"file type and permission changes are unsupported: {path}"
        selecting = self._corresponding_file_mode and not self._locked
        if selecting and files:
            if len(files) != 1 or files[0] not in self._base or files[0] not in current:
                return "the first corresponding_file edit must change exactly one existing file"
        primary = files[0] if selecting and files else self._file_path
        allowed_dirs = {
            p.as_posix() for p in Path(primary).parents if p != Path(".")
        }
        invalid = [
            p for p in sorted(changed) if p != primary and p not in allowed_dirs
        ]
        if invalid:
            return f"only {primary} may be edited; changed: {', '.join(invalid[:8])}"
        if (
            not self._create_mode
            and not self._corresponding_file_mode
            and self._file_path not in self._base
            and self._file_path in current
        ):
            return "the target file does not exist; creating it requires create mode"
        if selecting and files:
            self._file_path = primary
            self._locked = True
            log.info("corresponding_file target locked: {}", primary)
        return ""

    @contextmanager
    def _candidate_on_disk(self, candidate: dict[str, str]):
        for path in candidate:
            target = safe_join(self._workspace, path)
            if target is None or target != self._workspace / path:
                raise ValueError(
                    f"Candidate path is outside the caller worktree: {path}"
                )
        on_change = (
            self._existence_check.invalidate
            if self._existence_check is not None
            else None
        )
        with ProjectOverlay(
            self._workspace, on_change=on_change, empty_removes=False
        ) as overlay:
            overlay.write(candidate)
            yield

    def _declare_no_corresponding_file(self, summary: str) -> str:
        self.no_corresponding_file = True
        self.summary = summary
        self.terminal_output = f"No corresponding file: {summary}"
        return self.terminal_output

    def _declare_no_changes_needed(self, summary: str) -> str:
        if self._create_mode or self._corresponding_file_mode:
            return "ERROR: status='no_changes_needed' is not valid in create or corresponding-file mode."
        if self._state != self._base:
            return (
                "VERIFY FAILED: working tree has uncommitted edits; submit them with "
                "status='completed' or revert them before declaring no_changes_needed."
            )
        if not summary.strip():
            return "ERROR: status='no_changes_needed' requires a summary of inspected locations and why no further edits apply."
        self.no_changes_needed = True
        self.summary = summary
        self.terminal_output = f"No changes needed: {summary}"
        return self.terminal_output

    def _submit(self, summary: str) -> str:
        changed = {
            p
            for p in self._base.keys() | self._state.keys()
            if self._base.get(p) != self._state.get(p)
        }
        deleted = [
            path
            for path in sorted(changed)
            if self._state.get(path) is None and not stat.S_ISDIR(self._base[path].mode)
        ]
        if deleted:
            return (
                "VERIFY FAILED: file deletion is unsupported in FileAdapter; "
                f"restore deleted file(s): {', '.join(deleted[:8])}"
            )
        candidate = {}
        for path in sorted(changed):
            entry = self._state.get(path)
            if entry is None or stat.S_ISDIR(entry.mode):
                continue
            candidate[path] = entry.data.decode("utf-8", errors="replace")
        if not candidate:
            if not self._create_mode and not self._corresponding_file_mode:
                return (
                    "VERIFY FAILED: edits leave the files unchanged; implement the upstream "
                    "change, call finish_task(status='no_changes_needed', summary=...) "
                    "if no further edits apply, or call finish_task(status='blocked', summary=...)."
                )
            return (
                "VERIFY FAILED: edits leave the files unchanged; implement the upstream "
                "change or call finish_task(status='blocked', summary=...)."
            )
        if self._create_mode and self._file_path not in candidate:
            return (
                f"VERIFY FAILED: create mode requires creating {self._file_path}; "
                "create the target file or call finish_task(status='blocked', summary=...)."
            )
        if set(candidate) != {self._file_path}:
            return (
                f"VERIFY FAILED: submission must modify only {self._file_path}; "
                f"changed: {', '.join(sorted(candidate)[:8])}"
            )
        original_content = getattr(self, "_original_content", None)
        if (
            original_content is not None
            and not self._create_mode
            and not self._corresponding_file_mode
            and candidate[self._file_path] == original_content
        ):
            return (
                "VERIFY FAILED: edits revert the file to its original pre-patch content "
                "and leave the net patch empty; preserve the already applied changes and "
                "implement the remaining upstream intent, or call "
                "finish_task(status='blocked', summary=...)."
            )
        original = self._base.get(self._file_path)
        base = original.data.decode("utf-8") if original else ""
        contexts = [CheckContext(self._file_path, base, candidate[self._file_path])]
        error = self._run_submission_chain(
            self._check_chain
            if self._check_chain is not None
            else build_check_chain(self._existence_check),
            contexts,
            candidate,
        )
        if error is not None:
            return error
        self._accepted_contents = candidate
        self._accepted_tree = self._state
        self.summary = summary
        self.terminal_output = "Finished. Candidate passed submission checks."
        return self.terminal_output

    def _run_submission_chain(
        self,
        chain: CheckChain,
        contexts: list[CheckContext],
        candidate: dict[str, str],
    ) -> str | None:
        """First chain violation over the candidates; ``None`` accepts them all.

        Existence reads the whole candidate set, so every candidate is placed
        on disk together for the entire pass.
        """

        def run() -> str | None:
            for context in contexts:
                if not chain.supports(context.file_path):
                    continue
                try:
                    violations = chain.violations(context)
                except CheckerError as exc:
                    self.checker_error = exc
                    raise
                if violations:
                    detail = "; ".join(
                        f"line {line}: [{kind}] {text}"
                        for kind, line, text in violations[:8]
                    )
                    return f"VERIFY FAILED [{context.file_path}]: {detail}"
            return None

        if self._existence_check is None:
            return run()
        with self._candidate_on_disk(candidate):
            return run()


__all__ = ["FileAdapterToolkit"]
