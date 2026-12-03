"""Per-file ``make <file>.o`` against a kernel worktree.

Ported from ``backops-linux`` ``shared/kernel_build/compile.py``. A real-gcc
authority check: make is ground truth — a healthy file always produces a
``.o``, a broken one never does — so no diagnostic allowlist is needed. It
complements the Clang syntax-only analysis, which reports only the rule IDs
in its tables and, under the fixed x86 configuration, has no compile command
at all for ``arch/<other>/`` files.

The worktree's per-arch gcc ``O=`` directory
(:func:`..kernel_build.arch.compiler_out_dir`) must hold ``.config`` +
``include/generated/autoconf.h``; :func:`compile_file` prepares it on first
use (:func:`..linux_kernel_kbuild.ensure_prepared`). Only the patched file is
written to the source tree, ``make -s O=<out_dir> ARCH=<arch> <file>.o`` runs
out-of-tree, and the pristine file is restored.

Fail-open posture: an environmental issue (no ``make``, no cross compiler for
a foreign arch, timeout, preparation failure, an object no Makefile builds
under the prepared configuration) yields ``CompileResult(ok=True,
fail_open=True)`` with a ``reason`` — it must never reject a patch, and it is
recorded rather than treated as a clean compile. A genuine ``make`` non-zero
exit is a real compile failure and is **never** swallowed. Two environmental
guards keep that posture honest:

- **KCFLAGS injection**: the Makefile-derived subsystem ``-I`` roots
  (:func:`..kernel_build.ccflags.subsystem_include_dirs`) ride along as
  ``KCFLAGS`` — a single-file ``make <file>.o`` descends only to the nearest
  Makefile-bearing ancestor, so ``ccflags-y``/``subdir-ccflags-y`` spliced in
  via a sibling ``include`` (AMD display via ``amdgpu/Makefile``) never apply.
- **Environmental missing-include fail-open**: when a failed make reports
  *only* missing ``#include`` headers, every reported ``#include`` line is
  outside the patch's added lines, and every missing header exists somewhere
  in the tree, the failure is the make environment's — ``env_missing_include``.
  The reason defers to the pristine-HEAD differential.

The pristine-tree differential (failure path only, needs *base_content*):
when the patched content fails, the pristine content is compiled under the
same single-file make — inside *pristine_overlay* when given, i.e. with every
file the candidate touches reverted — and its diagnostics are subtracted from
the patched run's, key by key (file + message, multiplicity-aware). Without
the overlay the base run sees the candidate's other files, so an error the
patch causes in a header is shared by both runs and cancels. No residual
means the candidate fails only in ways the pristine tree already fails
(ancestor-Makefile per-object flags the single-file make never applies,
``CONFIG_WERROR`` on pristine code) — ``preexisting_head_failure``. A
residual is reported as the patch's failure with its lines; ``backops-linux``
instead fail-opens whenever the base fails, which also hides a
patch-introduced error next to a pre-existing one.

The ground-truth differential (*gt_file_content*) is offline evaluation only:
a gate that cannot compile the official backport's own content has no
authority to reject it (``gt_also_fails``). The generation pipeline never
supplies it.
"""

from __future__ import annotations

import difflib
import os
import re
import shutil
import signal
import subprocess
import time
from collections import Counter
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger

from backops.core.execution.existence import linux_kernel_kbuild
from backops.core.execution.existence.kernel_build.arch import (
    compiler_out_dir,
    cross_compile_available,
    kbuild_env,
)
from backops.core.execution.existence.kernel_build.ccflags import (
    subsystem_include_dirs,
)

log = logger.bind(component="KernelCompile")

# A wedged make (recursive Kconfig prompt) could hang; bound it. Per-file
# object compiles are seconds on a warm tree, but a cold first build of any
# object triggers kbuild setup, so budget generously.
COMPILE_TIMEOUT = 120
# Cap the error text we surface so a cascading build error does not blow up
# the repair prompt. Diagnostic lines always survive the cap: the ``In file
# included from`` chain before a diagnostic shrinks to its first and last
# line, the source-excerpt / note lines after it to a few.
_MAX_DIAGNOSTICS = 12
_MAX_ERROR_CHARS = 4000
#: Lead-in lines kept before a diagnostic (the ``In file included from`` chain).
_LEAD_IN_LINES = 2
#: Source-excerpt and note lines kept after a diagnostic.
_NOTE_LINES = 4

# A GCC diagnostic line (``<path>:<line>:<col>:[ fatal] error: ...``) — make
# bookkeeping (``make[N]: *** ...``) and macro-context lines do not match.
_GCC_DIAG_RE = re.compile(r"^\S+:\d+:\d+:(?: fatal)? error: ")
# A GCC/driver fatal error line that aborts translation-unit analysis before completion.
_GCC_FATAL_RE = re.compile(r"^(?:\S+:\d+:\d+|[^:\s]+): fatal error: ")
_GCC_TERMINATED_RE = re.compile(r"^compilation terminated\b")
# A missing-#include diagnostic — subject is the header GCC could not find.
_GCC_MISSING_INCLUDE_RE = re.compile(
    r"^(?P<path>\S+):(?P<line>\d+):\d+: fatal error: (?P<header>[\w./+-]+): No such file or directory$"
)
# Location and message of one diagnostic line.
_GCC_LOCATION_RE = re.compile(
    r"^(?P<path>\S+):(?P<line>\d+):(?P<col>\d+): (?:fatal )?error: (?P<message>.*)$"
)
# A diagnostic whose subject is a symbol missing from the translation unit —
# the quoted identifier GCC could not find.
_GCC_MISSING_SYMBOL_RE = re.compile(
    r"^\S+:\d+:\d+:(?: fatal)? error: .*("
    r"implicit declaration of function|unknown type name|undeclared)"
)
# GCC quotes identifiers with ASCII quotes under LC_ALL=C and with ‘ ’ in a
# UTF-8 locale; both are accepted.
_GCC_QUOTED_IDENT_RE = re.compile(r"['‘]([A-Za-z_][A-Za-z0-9_]*)['’]")
# Make's own bookkeeping around a failed recipe — never part of a diagnostic.
_MAKE_NOISE_RE = re.compile(
    r"^(?:make(?:\[\d+\])?: \*\*\*|cc1: (?:all|some) warnings being treated as errors$)"
)
# Make's message for a goal no rule builds — a source file no
# ``obj-y``/``obj-$(CONFIG_...)`` lists under the prepared configuration
# (the goal name is the captured group).
_MAKE_NO_RULE_RE = re.compile(
    r"^make(?:\[\d+\])?: \*\*\* No rule to make target '?(\S+?)'?(?:, needed by .*)?"
    r"\.  Stop\.$"
)


@dataclass
class CompileResult:
    """Outcome of a per-file object compile.

    Attributes:
        ok: True if the object compiled. Also True when the gate fail-opened
            (an environmental issue, not a compile verdict).
        errors: GCC/make error text (multi-line, context-preserved) when the
            compile genuinely failed — only the lines the pristine content's
            own compile does not account for; empty otherwise.
        fail_open: True when the gate skipped on an environmental issue rather
            than compiling. Distinguishes "compiled clean" (``ok=True,
            fail_open=False``) from "couldn't run the check" (``ok=True,
            fail_open=True``).
        reason: Short machine-readable reason when ``fail_open`` is True
            (e.g. ``"no_make"``, ``"cross_compile_unavailable"``), or None.
        arch: The SRCARCH the file was built under.
        elapsed: Seconds of the patched compile (0 when nothing ran).
    """

    ok: bool
    errors: list[str] = field(default_factory=list)
    fail_open: bool = False
    reason: str | None = None
    arch: str = ""
    elapsed: float = 0.0
    raw_errors: list[str] = field(default_factory=list, repr=False, compare=False)
    blocking_error: str | None = field(default=None, repr=False, compare=False)


def _added_line_ranges(base: str, current: str) -> list[tuple[int, int]]:
    """1-based inclusive line ranges in *current* holding lines absent from
    *base*."""
    matcher = difflib.SequenceMatcher(None, base.splitlines(), current.splitlines())
    ranges: list[tuple[int, int]] = []
    for tag, _i1, _i2, j1, j2 in matcher.get_opcodes():
        if tag in ("insert", "replace") and j1 != j2:
            ranges.append((j1 + 1, j2))
    return ranges


def _diag_matches_file(project_path: Path, diag_path: str, file_path: str) -> bool:
    """Whether *diag_path* names *file_path*."""
    if os.path.normpath(diag_path) == os.path.normpath(file_path):
        return True
    if os.path.isabs(diag_path):
        return os.path.realpath(diag_path) == os.path.realpath(
            str(project_path / file_path)
        )
    return False


def _environmental_missing_include(
    project_path: Path,
    errors: list[str],
    added: list[tuple[int, int]] | None,
    *,
    file_path: str,
) -> bool:
    """Whether a failed Kbuild make's errors are all environmental missing includes.

    Applies only to non-``tools/`` Kbuild files (``tools/`` invocations receive
    their Makefile flags directly). True iff every GCC diagnostic line in
    *errors* is a missing ``#include`` whose include line (when in *file_path*)
    sits outside the patch's *added* ranges and whose header exists somewhere
    under *project_path*.
    """
    if added is None or linux_kernel_kbuild.is_tools_path(file_path):
        return False
    diags = [ln for ln in errors if _GCC_DIAG_RE.match(ln)]
    if not diags:
        return False
    header_in_tree: dict[str, bool] = {}
    for ln in diags:
        m = _GCC_MISSING_INCLUDE_RE.match(ln)
        if m is None:
            return False  # a non-missing-include error — the patch is suspect
        diag_path = m.group("path")
        line = int(m.group("line"))
        header = m.group("header")
        if _diag_matches_file(project_path, diag_path, file_path) and any(
            lo <= line <= hi for lo, hi in added
        ):
            return False  # the #include line is patch-added — the patch's fault
        if header not in header_in_tree:
            header_in_tree[header] = next(project_path.rglob(header), None) is not None
        if not header_in_tree[header]:
            return False  # header nowhere in tree — not a -I resolution problem
    return True


def undeclared_identifiers(errors: list[str]) -> set[str]:
    """Identifiers GCC reports as missing from the translation unit.

    The quoted subject of every missing-symbol error line; missing-#include
    diagnostics are excluded — their quoted subject is a header path, not a
    symbol.
    """
    out: set[str] = set()
    for ln in errors:
        if not _GCC_DIAG_RE.match(ln) or _GCC_MISSING_INCLUDE_RE.match(ln):
            continue
        if not _GCC_MISSING_SYMBOL_RE.match(ln):
            continue
        m = _GCC_QUOTED_IDENT_RE.search(ln)
        if m:
            out.add(m.group(1))
    return out


def _normalize_errors(root: Path, lines: list[str]) -> list[str]:
    """Strip *root* path prefixes, blank lines, and make bookkeeping lines,
    preserving full diagnostic lines for machine differentials."""
    prefix = str(root) + "/"
    out: list[str] = []
    for raw in lines:
        line = raw.rstrip().replace(prefix, "")
        if not line or _MAKE_NOISE_RE.match(line):
            continue
        out.append(line)
    return out


def _cap_condensed_errors(normalized: list[str]) -> list[str]:
    """Condense normalized stderr lines for the repair prompt."""
    blocks: list[tuple[list[str], list[str]]] = []  # (lead-in, diagnostic + notes)
    lead_in: list[str] = []
    body: list[str] | None = None
    for raw_line in normalized:
        line = raw_line[:400]
        if _GCC_DIAG_RE.match(line):
            blocks.append((lead_in, [line]))
            lead_in = []
            body = blocks[-1][1]
        elif body is not None:
            if len(body) - 1 < _NOTE_LINES:
                body.append(line)
        else:
            lead_in.append(line)
    kept: list[str] = []
    chars = 0
    for index, (chain, diagnostic) in enumerate(blocks):
        if index == _MAX_DIAGNOSTICS or chars >= _MAX_ERROR_CHARS:
            kept.append("[... truncated ...]")
            break
        if len(chain) > _LEAD_IN_LINES:
            chain = [*chain[: _LEAD_IN_LINES - 1], "    ...", chain[-1]]
        for line in (*chain, *diagnostic):
            kept.append(line)
            chars += len(line) + 1
    if not kept and normalized:
        return [ln[:400] for ln in normalized[:_MAX_DIAGNOSTICS]]
    return kept


def _has_truncating_failure(errors: list[str]) -> bool:
    """Whether *errors* represents an aborted compile before full TU analysis."""
    has_diag = False
    for line in errors:
        if _GCC_FATAL_RE.match(line) or _GCC_TERMINATED_RE.match(line):
            return True
        if _GCC_LOCATION_RE.match(line):
            has_diag = True
    return not has_diag


def _first_blocking_diagnostic(*diag_lists: list[str]) -> str | None:
    """First fatal/truncating diagnostic across *diag_lists*, falling back to
    the first diagnostic line."""
    for errors in diag_lists:
        for line in errors:
            if _GCC_FATAL_RE.match(line) or _GCC_TERMINATED_RE.match(line):
                return line[:400]
    for errors in diag_lists:
        for line in errors:
            if _GCC_LOCATION_RE.match(line):
                return line[:400]
    for errors in diag_lists:
        if errors:
            return errors[0][:400]
    return None


def _diagnostic_key(line: str) -> tuple[str, str] | None:
    """``(path, message)`` of a diagnostic line — its identity across runs,
    without line or column, which an edit shifts; ``None`` for other lines."""
    m = _GCC_LOCATION_RE.match(line)
    if m is None:
        return None
    return m.group("path"), m.group("message")


def residual_errors(patched: list[str], base: list[str]) -> list[str]:
    """Diagnostic lines of a patched compile that the pristine compile does
    not account for, each followed by its note lines and preceded by the
    ``In file included from`` chain that leads into it.

    Diagnostics are matched by :func:`_diagnostic_key` with multiplicity, so a
    pre-existing error still masks only one error of the same kind.
    """
    base_keys = Counter(key for key in map(_diagnostic_key, base) if key is not None)
    out: list[str] = []
    lead_in: list[str] = []
    keeping = False
    for line in patched:
        key = _diagnostic_key(line)
        if key is None:
            if keeping:
                out.append(line)  # note / required-from context of a kept error
            else:
                lead_in.append(line)
            continue
        if base_keys[key] > 0:
            base_keys[key] -= 1
            lead_in = []
            keeping = False
            continue
        out.extend(lead_in)
        lead_in = []
        out.append(line)
        keeping = True
    return out


def _restore(
    target: Path, pristine: bytes | None, existed: bool, rel_path: str
) -> None:
    """Restore *target* to its pre-compile state.

    Byte-write the captured pristine content; when unavailable or the write
    fails, leave the patched content and warn — the caller's overlay restores
    the snapshot afterwards, but the mismatch must be visible.
    """
    if not existed:
        target.unlink(missing_ok=True)
        return
    if pristine is None:
        log.warning(
            "compile restore left patched content in place (pristine unreadable): {}",
            rel_path,
        )
        return
    try:
        target.write_bytes(pristine)
    except OSError:
        log.warning(
            "compile restore failed to write pristine bytes (patched content"
            " left in place): {}",
            rel_path,
        )


def compile_file(
    project_path: Path,
    file_path: str,
    *,
    patched_content: str,
    arch: str = "x86",
    base_content: str | None = None,
    gt_file_content: Callable[[str], str | None] | None = None,
    pristine_overlay: Callable[[], AbstractContextManager] | None = None,
) -> CompileResult:
    """Compile *file_path* (with *patched_content*) to ``.o`` out-of-tree.

    :func:`_compile_once` plus the failure-path differentials: a patched
    failure whose pristine content (*base_content*) also fails has the
    pristine run's diagnostics subtracted (no residual →
    ``preexisting_head_failure``); an environmentally missing-include patched
    failure probes the pristine content first — the differential outranks the
    environmental skip.

    Args:
        project_path: Kernel worktree root at the target commit.
        file_path: Source file relative to *project_path*. Must end in ``.c``.
        patched_content: The fully-applied file content to compile.
        arch: Kernel SRCARCH to build under.
        base_content: The file's pre-patch content — baseline for the
            differential; ``None`` disables it.
        gt_file_content: Lazily maps ``file_path -> backport-commit content``
            for the ground-truth differential; offline evaluation only.
        pristine_overlay: Produces a context manager that reverts every file
            the candidate touches to its pristine content for the base
            compile (``checks.pristine_tree_overlay``). Without it the base run
            sees the candidate's other files, and an error the patch causes
            in a header is shared by both runs and cancels.

    Returns:
        :class:`CompileResult`. ``ok=True, fail_open=False`` = clean compile;
        ``ok=False`` = genuine compile failure with ``errors`` populated;
        ``ok=True, fail_open=True`` = environmental skip (``reason`` set).
    """
    result = _compile_once(
        project_path,
        file_path,
        patched_content=patched_content,
        arch=arch,
        base_content=base_content,
    )
    if result.ok and result.reason != "env_missing_include":
        return result
    if base_content is None:
        return result
    # Probe the pristine base under the same conditions the patched compile
    # itself saw: no -I shield when upgrading an env_missing_include
    # fail-open (its own shield was already off), shield on when confirming
    # a genuine patched failure is pre-existing (must not mask a real one) —
    # and on the pristine tree, so an error the patch causes in another
    # file does not cancel against the base run.
    with pristine_overlay() if pristine_overlay is not None else nullcontext():
        base = _compile_once(
            project_path,
            file_path,
            patched_content=base_content,
            arch=arch,
            base_content=None if result.ok else base_content,
        )
    if not base.ok:
        patched_diags = result.raw_errors or result.errors
        base_diags = base.raw_errors or base.errors
        residual = residual_errors(patched_diags, base_diags)
        if not residual:
            if _has_truncating_failure(patched_diags) or _has_truncating_failure(
                base_diags
            ):
                reason = (
                    "env_missing_include"
                    if result.reason == "env_missing_include"
                    else "truncated_preexisting_failure"
                )
                blocking = _first_blocking_diagnostic(patched_diags, base_diags)
                log.info(
                    "compile fail-open file={} arch={} reason={}"
                    " (at least one side aborted before completing translation unit: {})",
                    file_path,
                    arch,
                    reason,
                    blocking or f"{len(base_diags)} line(s)",
                )
                return CompileResult(
                    ok=True,
                    fail_open=True,
                    reason=reason,
                    arch=arch,
                    elapsed=result.elapsed,
                    raw_errors=patched_diags,
                    blocking_error=blocking,
                )
            log.info(
                "compile fail-open file={} arch={} reason=preexisting_head_failure"
                " (pristine content fails the same way: {} error line(s))",
                file_path,
                arch,
                len(base_diags),
            )
            return CompileResult(
                ok=True,
                fail_open=True,
                reason="preexisting_head_failure",
                arch=arch,
                elapsed=result.elapsed,
                raw_errors=patched_diags,
            )
        condensed_residual = _cap_condensed_errors(residual)
        log.debug(
            "compile residual file={} arch={} patched={} base={} residual={}",
            file_path,
            arch,
            len(patched_diags),
            len(base_diags),
            len(residual),
        )
        return CompileResult(
            ok=False,
            errors=condensed_residual,
            arch=arch,
            elapsed=result.elapsed,
            raw_errors=residual,
        )
    if result.reason == "env_missing_include" and not base.fail_open:
        patched_diags = result.raw_errors or result.errors
        return CompileResult(
            ok=False,
            errors=_cap_condensed_errors(patched_diags),
            arch=arch,
            elapsed=result.elapsed,
            raw_errors=patched_diags,
        )
    if result.ok:
        return result
    if gt_file_content is not None:
        gt_content = gt_file_content(file_path)
        # GT == pristine means the backport did not touch this file; the
        # base compile already adjudicated that content.
        if gt_content is not None and gt_content != base_content:
            gt = _compile_once(
                project_path,
                file_path,
                patched_content=gt_content,
                arch=arch,
                base_content=base_content,
            )
            if not gt.ok:
                log.info(
                    "compile fail-open file={} arch={} reason=gt_also_fails"
                    " (ground truth also fails: {} error line(s))",
                    file_path,
                    arch,
                    len(gt.errors),
                )
                return CompileResult(
                    ok=True,
                    fail_open=True,
                    reason="gt_also_fails",
                    arch=arch,
                    elapsed=result.elapsed,
                )
    return result


def tree_content_provider(
    project_path: Path, commit: str | None
) -> Callable[[str], str | None] | None:
    """``file_path -> content at *commit*`` via ``git show`` — the standard
    ground-truth differential source. ``None`` when *commit* is falsy."""
    if not commit:
        return None

    def _provide(file_path: str) -> str | None:
        proc = subprocess.run(
            ["git", "-C", str(project_path), "show", f"{commit}:{file_path}"],
            capture_output=True,
            text=True,
            errors="replace",
        )
        return proc.stdout if proc.returncode == 0 else None

    return _provide


def _fail_open(file_path: str, arch: str, reason: str) -> CompileResult:
    log.debug("compile fail-open file={} arch={} reason={}", file_path, arch, reason)
    return CompileResult(ok=True, fail_open=True, reason=reason, arch=arch)


def _no_object_target(stderr_lines: list[str], obj_target: str) -> bool:
    """Whether make's stderr reports ``No rule to make target`` for the
    object goal itself: no Makefile builds the file under the prepared
    configuration, so there is no compile to judge."""
    for line in stderr_lines:
        m = _MAKE_NO_RULE_RE.match(line)
        if m is not None:
            return os.path.normpath(m.group(1)) == os.path.normpath(obj_target)
    return False


def _prepare_compile_invocation(
    project_path: Path,
    file_path: str,
    arch: str,
) -> tuple[list[str], Path, str | None] | CompileResult:
    """Resolve compiler/make argv, working directory, and optional Kbuild
    ``obj_target`` for *file_path*."""
    if linux_kernel_kbuild.is_tools_path(file_path):
        try:
            ctx = linux_kernel_kbuild.tools_compile_command(
                project_path, file_path, arch=arch, compiler="gcc"
            )
        except linux_kernel_kbuild.BuildContextUnavailable:
            return _fail_open(file_path, arch, "no_tools_context")
        except linux_kernel_kbuild.KbuildError as exc:
            log.warning(
                "tools gcc context resolution failed for {}: {}", file_path, exc
            )
            return _fail_open(file_path, arch, "prepare_failed")
        obj_out = (
            compiler_out_dir(project_path, arch, "gcc")
            / "tools-obj"
            / (file_path.removesuffix(".c") + ".o")
        )
        obj_out.parent.mkdir(parents=True, exist_ok=True)
        if not ctx.compiler_bin:
            return _fail_open(file_path, arch, "compiler_unavailable")
        argv = [
            ctx.compiler_bin,
            *linux_kernel_kbuild.single_tu_flags(ctx),
            "-c",
            "-o",
            str(obj_out),
            ctx.source_abs,
        ]
        return argv, ctx.cwd, None

    try:
        linux_kernel_kbuild.ensure_prepared(project_path, arch, compiler="gcc")
    except linux_kernel_kbuild.KbuildError as exc:
        log.warning("kernel gcc environment preparation failed for {}: {}", arch, exc)
        return _fail_open(file_path, arch, "prepare_failed")

    obj_target = file_path.removesuffix(".c") + ".o"
    out_dir = compiler_out_dir(project_path, arch, "gcc")
    kc_dirs = subsystem_include_dirs(project_path, file_path)
    kcflags = " ".join(f"-I{d}" for d in kc_dirs)
    # O= must ride in argv (a command-line make variable) — kbuild only
    # honors KBUILD_OUTPUT when $(origin O) is "command line".
    make_argv = ["make", "-s", f"O={out_dir}"]
    if kcflags:
        make_argv.append(f"KCFLAGS={kcflags}")
    make_argv.append(obj_target)
    return make_argv, project_path, obj_target


def _compile_once(
    project_path: Path,
    file_path: str,
    *,
    patched_content: str,
    arch: str = "x86",
    base_content: str | None = None,
) -> CompileResult:
    """One ``make <file>.o`` (or ``tools/`` ``-c``) attempt — no differential,
    no retries.

    Stages the content into the worktree (source stays in-tree; only build
    outputs are out-of-tree) unless the file already holds it, runs the build
    command, then restores the pristine file in a ``finally``.  An unstaged
    file is left to Kbuild: rewriting identical bytes would only bump the
    mtime and force a rebuild of an object whose source and headers it
    already compiled.
    """
    if not file_path.endswith(".c"):
        return _fail_open(file_path, arch, "not_c")
    if shutil.which("make") is None:
        return _fail_open(file_path, arch, "no_make")
    # Resolve the cross toolchain before touching disk so a missing compiler
    # fails open without leaving a patched file staged.
    if cross_compile_available(arch) is None:
        return _fail_open(file_path, arch, "cross_compile_unavailable")
    prepared = _prepare_compile_invocation(project_path, file_path, arch)
    if isinstance(prepared, CompileResult):
        return prepared
    cmd_argv, cmd_cwd, obj_target = prepared

    target = project_path / file_path
    target_existed = target.exists()
    pristine = None
    if target_existed:
        try:
            pristine = target.read_bytes()
        except OSError:
            pristine = None

    # Byte-compare with what the file holds: the snapshots were read as UTF-8
    # (an undecodable byte is already U+FFFD there), so that is how they go back.
    content = patched_content.encode("utf-8")
    staged = pristine != content

    # LC_ALL=C: English diagnostics with ASCII quotes, whatever the caller's locale.
    env = {**os.environ, **kbuild_env(arch, "gcc"), "LC_ALL": "C"}

    t0 = time.monotonic()
    try:
        if staged:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        # Own process group: a timed-out make takes its gcc children with it.
        proc = subprocess.Popen(
            cmd_argv,
            cwd=str(cmd_cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            env=env,
            start_new_session=True,
        )
        try:
            _stdout, stderr = proc.communicate(timeout=COMPILE_TIMEOUT)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
            return _fail_open(file_path, arch, f"timeout_{COMPILE_TIMEOUT}s")
    except FileNotFoundError:
        return _fail_open(
            file_path,
            arch,
            "no_make" if cmd_argv[0] == "make" else "compiler_unavailable",
        )
    except OSError as exc:
        log.warning("kernel object compile could not run for {}: {}", file_path, exc)
        return _fail_open(file_path, arch, "make_failed")
    finally:
        if staged:
            _restore(target, pristine, target_existed, file_path)

    elapsed = time.monotonic() - t0
    if proc.returncode == 0:
        log.debug(
            "compile clean file={} arch={} elapsed={:.1f}s", file_path, arch, elapsed
        )
        return CompileResult(ok=True, arch=arch, elapsed=elapsed)

    raw = (stderr or "").splitlines()
    if obj_target is not None and _no_object_target(raw, obj_target):
        log.info(
            "compile fail-open file={} arch={} reason=no_object_target"
            " (no Makefile builds the object under this configuration)",
            file_path,
            arch,
        )
        return _fail_open(file_path, arch, "no_object_target")
    # Genuine compile failure — capture stderr (where GCC errors go) with
    # context lines preserved, never swallow it.
    normalized = (
        _normalize_errors(project_path, raw)
        if any(line.strip() and not _MAKE_NOISE_RE.match(line) for line in raw)
        else ["[compile failed, no stderr]"]
    )
    errors = _cap_condensed_errors(normalized)
    added = (
        _added_line_ranges(base_content, patched_content)
        if base_content is not None
        else None
    )
    if _environmental_missing_include(
        project_path, normalized, added, file_path=file_path
    ):
        log.info(
            "compile fail-open file={} arch={} reason=env_missing_include"
            " (missing includes outside patch-added lines, headers in tree)",
            file_path,
            arch,
        )
        return CompileResult(
            ok=True,
            fail_open=True,
            reason="env_missing_include",
            arch=arch,
            elapsed=elapsed,
            raw_errors=normalized,
        )
    log.debug(
        "compile FAILED file={} arch={} elapsed={:.1f}s error_lines={}",
        file_path,
        arch,
        elapsed,
        len(errors),
    )
    return CompileResult(
        ok=False,
        errors=errors,
        arch=arch,
        elapsed=elapsed,
        raw_errors=normalized,
    )


def compile_record(result: CompileResult, file_path: str) -> dict[str, object]:
    """Record of one file's object build — the compile-axis vocabulary every
    consumer (check chain, run telemetry, Linux FL scoring) shares:
    ``clean`` | ``fail_open`` (environmental skip, ``reason`` set) | ``failed``.
    """
    status = (
        "clean"
        if result.ok and not result.fail_open
        else "fail_open"
        if result.ok
        else "failed"
    )
    record: dict[str, object] = {
        "file": file_path,
        "status": status,
        "reason": result.reason,
        "arch": result.arch,
        "elapsed": round(result.elapsed, 2),
        "errors": [] if result.ok else list(result.errors),
    }
    if result.fail_open:
        blocking = result.blocking_error or _first_blocking_diagnostic(
            result.raw_errors
        )
        if blocking is not None:
            record["blocking_error"] = blocking
    return record


__all__ = [
    "COMPILE_TIMEOUT",
    "CompileResult",
    "compile_file",
    "compile_record",
    "residual_errors",
    "tree_content_provider",
    "undeclared_identifiers",
]
