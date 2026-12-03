"""``checkpatch.pl --fix`` post-processor for Linux kernel patches.

Resolution order: ``$CHECKPATCH_DIR`` → target tree's ``scripts/checkpatch.pl``
(on disk or extracted from ``HEAD`` for sparse worktrees) → bundled fallback at
``shared/checkpatch/``.  Selected scripts are staged into an isolated temporary
directory via non-blocking ``O_NOFOLLOW`` descriptor opens and executed under
``NativeShell`` (Landlock + libseccomp + minimal environment).
"""

from __future__ import annotations

import difflib
import hashlib
import os
import re
import shlex
import shutil
import stat
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from shared.native_shell import CommandResult, NativeShell

log = logger.bind(component="CheckpatchFix")

_TIMEOUT_SECONDS = 30
_MAX_SCRIPT_BYTES = 2 * 1024 * 1024
_MAX_PATCH_BYTES = 8 * 1024 * 1024
_FIX_SUFFIX = ".EXPERIMENTAL-checkpatch-fixes"
_COMPANION_FILES = ("spelling.txt", "const_structs.checkpatch")


@dataclass(frozen=True)
class CheckpatchFixReport:
    """Outcome of one ``checkpatch_fix_patch`` invocation."""

    was_fixed: bool
    lines_added: int = 0
    lines_removed: int = 0
    remaining_errors: int = -1
    remaining_warnings: int = -1
    script_source: str = ""
    script_sha256: str = ""
    skipped_reason: str = ""


def _read_fd_regular_text(fd: int, label: str, *, max_bytes: int) -> str:
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(f"{label} is not a regular file")
        if st.st_size > max_bytes:
            raise ValueError(f"{label} exceeds {max_bytes} byte limit ({st.st_size})")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"{label} exceeds {max_bytes} byte limit")
            chunks.append(chunk)
    finally:
        os.close(fd)
    return b"".join(chunks).decode("utf-8")


def _open_nofollow_file(dir_fd: int, name: str) -> int:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    return os.open(name, flags, dir_fd=dir_fd)


def _open_nofollow_subdir(parent: Path, sub: str) -> int:
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    sub_flags = dir_flags | getattr(os, "O_NOFOLLOW", 0)
    parent_fd = os.open(parent, dir_flags)
    try:
        return os.open(sub, sub_flags, dir_fd=parent_fd)
    finally:
        os.close(parent_fd)


def _read_regular_in_dir(directory: Path, name: str, *, max_bytes: int) -> str:
    dir_fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        fd = _open_nofollow_file(dir_fd, name)
    finally:
        os.close(dir_fd)
    return _read_fd_regular_text(fd, str(directory / name), max_bytes=max_bytes)


def _checkpatch_base_at(directory: Path) -> Path | None:
    resolved = Path(directory).resolve()
    try:
        scripts_fd = _open_nofollow_subdir(resolved, "scripts")
    except OSError:
        return None
    try:
        fd = _open_nofollow_file(scripts_fd, "checkpatch.pl")
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return None
        finally:
            os.close(fd)
    except OSError:
        return None
    finally:
        os.close(scripts_fd)
    return resolved


def _find_bundled_base() -> Path | None:
    # Package-relative so both source checkouts and installed wheels resolve.
    return _checkpatch_base_at(Path(__file__).resolve().parents[1] / "checkpatch")


def _env_checkpatch_base() -> Path | None:
    env_dir = os.environ.get("CHECKPATCH_DIR", "")
    if not env_dir:
        return None
    base = _checkpatch_base_at(Path(env_dir))
    if base is None:
        log.debug(
            "CHECKPATCH_DIR={} has no regular scripts/checkpatch.pl — ignoring", env_dir
        )
    return base


def _copy_disk_base(base: Path, dest_scripts: Path) -> Path:
    scripts_fd = _open_nofollow_subdir(base, "scripts")
    try:
        script_text = _read_fd_regular_text(
            _open_nofollow_file(scripts_fd, "checkpatch.pl"),
            str(base / "scripts" / "checkpatch.pl"),
            max_bytes=_MAX_SCRIPT_BYTES,
        )
        companions: dict[str, str] = {}
        for name in _COMPANION_FILES:
            try:
                cfd = _open_nofollow_file(scripts_fd, name)
            except FileNotFoundError:
                log.debug(
                    "checkpatch companion file missing at {}", base / "scripts" / name
                )
                continue
            companions[name] = _read_fd_regular_text(
                cfd,
                str(base / "scripts" / name),
                max_bytes=_MAX_SCRIPT_BYTES,
            )
    finally:
        os.close(scripts_fd)

    dest_scripts.mkdir(parents=True, exist_ok=True)
    staged_script = dest_scripts / "checkpatch.pl"
    staged_script.write_text(script_text, encoding="utf-8")
    staged_script.chmod(0o755)
    for name, text in companions.items():
        target = dest_scripts / name
        target.write_text(text, encoding="utf-8")
        target.chmod(0o644)
    return staged_script


def _git_show_bounded(project: Path, rev_spec: str) -> str:
    size_proc = subprocess.run(
        ["git", "-C", str(project), "cat-file", "-s", rev_spec],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    size = int(size_proc.stdout.strip())
    if size > _MAX_SCRIPT_BYTES:
        raise ValueError(f"{rev_spec} exceeds {_MAX_SCRIPT_BYTES} byte limit ({size})")
    blob = subprocess.run(
        ["git", "-C", str(project), "show", rev_spec],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    if len(blob.stdout.encode("utf-8")) > _MAX_SCRIPT_BYTES:
        raise ValueError(
            f"{rev_spec} decoded content exceeds {_MAX_SCRIPT_BYTES} bytes"
        )
    return blob.stdout


def _stage_target_head(project: Path, dest_scripts: Path) -> Path | None:
    try:
        subprocess.run(
            ["git", "-C", str(project), "rev-parse", "--verify", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (subprocess.TimeoutExpired, OSError, subprocess.CalledProcessError):
        return None
    try:
        script_text = _git_show_bounded(project, "HEAD:scripts/checkpatch.pl")
    except (
        subprocess.TimeoutExpired,
        OSError,
        subprocess.CalledProcessError,
        ValueError,
    ) as exc:
        log.debug("HEAD:scripts/checkpatch.pl unavailable: {}", exc)
        return None

    dest_scripts.mkdir(parents=True, exist_ok=True)
    staged_script = dest_scripts / "checkpatch.pl"
    staged_script.write_text(script_text, encoding="utf-8")
    staged_script.chmod(0o755)
    for name in _COMPANION_FILES:
        try:
            companion_text = _git_show_bounded(project, f"HEAD:scripts/{name}")
        except (
            subprocess.TimeoutExpired,
            OSError,
            subprocess.CalledProcessError,
            ValueError,
        ) as exc:
            log.debug("HEAD companion scripts/{} skipped: {}", name, exc)
            continue
        target = dest_scripts / name
        target.write_text(companion_text, encoding="utf-8")
        target.chmod(0o644)
    return staged_script


def _stage_checkpatch(project: Path, sandbox: Path) -> tuple[Path | None, str]:
    """Copy the chosen checkpatch script tree into ``sandbox/scripts``."""
    dest_scripts = sandbox / "scripts"
    env_base = _env_checkpatch_base()
    if env_base is not None:
        return _copy_disk_base(env_base, dest_scripts), "env"

    worktree_base = _checkpatch_base_at(project)
    if worktree_base is not None:
        return _copy_disk_base(worktree_base, dest_scripts), "target_worktree"

    head_script = _stage_target_head(project, dest_scripts)
    if head_script is not None:
        return head_script, "target_head"

    bundled_base = _find_bundled_base()
    if bundled_base is not None:
        return _copy_disk_base(bundled_base, dest_scripts), "bundled"

    return None, ""


def _parse_total_line(output: str) -> tuple[int, int, int]:
    match = re.search(
        r"total:\s+(\d+)\s+errors?,\s+(\d+)\s+warnings?(?:,\s+(\d+)\s+checks?)?",
        output,
    )
    if match:
        return int(match.group(1)), int(match.group(2)), int(match.group(3) or 0)
    if "no obvious style problems" in output:
        return 0, 0, 0
    return -1, -1, -1


def _run_checkpatch(
    shell: NativeShell,
    checkpatch: Path,
    patch_file: Path,
    *,
    fix: bool,
    strict: bool,
) -> CommandResult:
    # Patch mode (without --file) parses unified diff hunks rather than raw source.
    args = ["perl", str(checkpatch), "--no-tree"]
    if strict:
        args.append("--strict")
    if fix:
        args.append("--fix")
    args.append(str(patch_file))
    # checkpatch exits 1 whenever any style defect is reported, even after writing fixes.
    return shell.execute(" ".join(shlex.quote(arg) for arg in args))


def _line_diff_counts(before: str, after: str) -> tuple[int, int]:
    added = 0
    removed = 0
    for line in difflib.ndiff(before.splitlines(), after.splitlines()):
        if line.startswith("+ "):
            added += 1
        elif line.startswith("- "):
            removed += 1
    return added, removed


def checkpatch_fix_patch(
    patch_text: str,
    project_path: str | Path,
    *,
    strict: bool = False,
) -> tuple[str, CheckpatchFixReport]:
    """Run ``checkpatch.pl --fix`` in ``NativeShell`` and return ``(patch, report)``.

    ``strict`` is off by default so CHK-tier rules (e.g. ``PARENTHESIS_ALIGNMENT``)
    do not re-indent existing kernel continuation styles.
    """
    if not patch_text.strip():
        return patch_text, CheckpatchFixReport(
            was_fixed=False, skipped_reason="empty patch"
        )
    try:
        patch_bytes = patch_text.encode("utf-8")
    except UnicodeEncodeError:
        log.debug("non-UTF-8 patch input; skipping checkpatch --fix")
        return patch_text, CheckpatchFixReport(
            was_fixed=False, skipped_reason="non-utf8 patch"
        )
    if len(patch_bytes) > _MAX_PATCH_BYTES:
        return patch_text, CheckpatchFixReport(
            was_fixed=False, skipped_reason="patch exceeds size limit"
        )

    project = Path(project_path).resolve()
    sandbox = Path(tempfile.mkdtemp(prefix="checkpatch_fix_"))
    try:
        try:
            staged_script, script_source = _stage_checkpatch(project, sandbox)
        except (OSError, ValueError, UnicodeDecodeError) as exc:
            log.debug("checkpatch staging failed: {}", exc)
            return patch_text, CheckpatchFixReport(
                was_fixed=False, skipped_reason=f"staging failed: {exc}"
            )
        if staged_script is None:
            log.debug(
                "checkpatch.pl not found under {} — skipping checkpatch --fix",
                project / "scripts" / "checkpatch.pl",
            )
            return patch_text, CheckpatchFixReport(
                was_fixed=False, skipped_reason="checkpatch.pl not found"
            )

        script_sha256 = hashlib.sha256(staged_script.read_bytes()).hexdigest()
        patch_file = sandbox / "patch.diff"
        patch_file.write_bytes(patch_bytes)

        def _reject(reason: str) -> tuple[str, CheckpatchFixReport]:
            return patch_text, CheckpatchFixReport(
                was_fixed=False,
                script_source=script_source,
                script_sha256=script_sha256,
                skipped_reason=reason,
            )

        try:
            shell = NativeShell(
                sandbox, sandbox, timeout=_TIMEOUT_SECONDS, output_limit=65536
            )
            result = _run_checkpatch(
                shell, staged_script, patch_file, fix=True, strict=strict
            )
        except (OSError, RuntimeError) as exc:
            log.warning("checkpatch --fix invocation failed: {}", exc)
            return _reject(f"invocation failed: {exc}")

        if result.exception_info:
            reason = (
                "timeout"
                if "timed out" in result.exception_info.lower()
                else f"invocation failed: {result.exception_info}"
            )
            log.warning("checkpatch --fix failed: {}", reason)
            return _reject(reason)

        if result.returncode not in (0, 1):
            log.warning(
                "checkpatch --fix exited {} (source={}): {}",
                result.returncode,
                script_source,
                result.output.strip()[-200:],
            )
            return _reject(f"checkpatch failed (rc={result.returncode})")

        fix_name = patch_file.name + _FIX_SUFFIX
        fix_file = sandbox / fix_name
        try:
            fixed_text = _read_regular_in_dir(
                sandbox, fix_name, max_bytes=_MAX_PATCH_BYTES
            )
        except FileNotFoundError:
            total_errs, _, _ = _parse_total_line(result.output)
            if result.returncode == 0 or "no obvious style problems" in result.output:
                return _reject("clean")
            if result.returncode == 1 and total_errs >= 0:
                return _reject("no auto-fixable violations")
            log.warning(
                "checkpatch --fix exited {} without summary or fix output (source={}): {}",
                result.returncode,
                script_source,
                result.output.strip()[-200:],
            )
            return _reject(f"checkpatch failed (rc={result.returncode})")
        except (OSError, ValueError, UnicodeDecodeError) as exc:
            log.warning("checkpatch --fix produced unreadable output: {}", exc)
            return _reject(f"invalid fix output: {exc}")

        if not fixed_text.strip() or fixed_text == patch_text:
            return _reject("fix file unchanged")

        try:
            verify = _run_checkpatch(
                shell, staged_script, fix_file, fix=False, strict=strict
            )
        except (OSError, RuntimeError) as exc:
            log.warning("checkpatch verify invocation failed: {}", exc)
            return _reject(f"verify failed: {exc}")

        if verify.exception_info or verify.returncode not in (0, 1):
            reason = (
                f"verify failed: {verify.exception_info}"
                if verify.exception_info
                else f"verify failed (rc={verify.returncode})"
            )
            log.warning("checkpatch verify pass failed: {}", reason)
            return _reject(reason)

        remaining_errors, remaining_warnings, _ = _parse_total_line(verify.output)
        if remaining_errors < 0:
            log.warning("checkpatch verify pass produced unparseable summary")
            return _reject("verify summary missing")

        lines_added, lines_removed = _line_diff_counts(patch_text, fixed_text)
        log.debug(
            "checkpatch --fix rewrote patch (+{} -{} lines, source={}, sha256={}) "
            "| remaining err={} warn={}",
            lines_added,
            lines_removed,
            script_source,
            script_sha256[:12],
            remaining_errors,
            remaining_warnings,
        )
        return fixed_text, CheckpatchFixReport(
            was_fixed=True,
            lines_added=lines_added,
            lines_removed=lines_removed,
            remaining_errors=remaining_errors,
            remaining_warnings=remaining_warnings,
            script_source=script_source,
            script_sha256=script_sha256,
        )
    finally:
        shutil.rmtree(sandbox, ignore_errors=True)


__all__ = ["CheckpatchFixReport", "checkpatch_fix_patch"]
