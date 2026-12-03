"""Ordered chain of content checks.

A check judges one file's base→updated transition and reports ``Violation``
tuples ``(kind, line, text)``.  The chain short-circuits on the first check
that reports violations — a file that does not parse would only produce
spurious downstream diagnostics.

Group application, direct application and final validation share this chain:
syntax → existence → (Linux kernel) object compile.
"""

from __future__ import annotations

import os
import re
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from loguru import logger

from backops.core.execution.existence import (
    ExistenceCheck,
    ProjectOverlay,
    linux_kernel_kbuild,
)
from backops.core.execution.match_normalization import unchanged_line_map
from backops.core.execution.tree_sitter_scope import (
    SyntaxDiagnostic,
    _load_parser,
    syntax_diagnostics,
)
from backops.core.execution.existence.kernel_build.arch import compiler_out_dir
from backops.core.execution.existence.kernel_build.compile import (
    CompileResult,
    compile_file,
    compile_record,
)
from backops.core.languages import is_linux_kernel_tree, profile_for_path
from backops.core.models import SemanticOperator

log = logger.bind(component="CheckChain")

Violation = tuple[str, int, str]
LineRange = tuple[int, int]


@dataclass
class CheckContext:
    """Everything a check may look at for one file's base→updated transition."""

    file_path: str
    base_content: str
    updated_content: str
    # Operators of the group under judgment (empty for direct apply / final
    # validation).
    operators: Sequence[SemanticOperator] = ()
    # Updated-content tree-sitter tree cached per context so syntax check
    # parses once per transition.
    _updated_tree: Any = field(default=None, init=False, repr=False, compare=False)
    _updated_tree_parse_error: str | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _updated_tree_parsed: bool = field(
        default=False, init=False, repr=False, compare=False
    )

    def updated_tree(self) -> tuple[Any | None, str | None]:
        """``(tree, parse_error)`` of updated_content, parsed once per context.

        ``parse_error`` carries the exception text when tree-sitter failed to
        parse; the tree is ``None`` in that case.
        """
        if not self._updated_tree_parsed:
            self._updated_tree_parsed = True
            parser = _load_parser(self.file_path)
            if parser is not None:
                try:
                    self._updated_tree = parser.parse(
                        self.updated_content.encode("utf-8")
                    )
                except Exception as exc:
                    self._updated_tree_parse_error = str(exc)
        return self._updated_tree, self._updated_tree_parse_error


class Check(ABC):
    """One judgeable step in the chain."""

    name: str = "check"

    def supports(self, file_path: str) -> bool:
        return True

    @abstractmethod
    def violations(self, ctx: CheckContext) -> list[Violation]: ...


class SyntaxCheck(Check):
    """Differential tree-sitter parse check: reports only newly introduced syntax errors.

    Pre-existing syntax errors in base are mapped across unchanged lines and subtracted;
    new syntax errors on changed, added, or unmapped lines are reported.

    A Linux-kernel ``root`` defers C files to the c_linux_kernel backend: its
    Clang run expands kernel annotation macros, so its parse diagnostics are
    the file's syntax verdict (tree-sitter has no preprocessor).
    """

    name = "syntax"

    def __init__(self, root: Path | None = None, *, ecosystem: str = "") -> None:
        self._root = Path(root) if root is not None else None
        self._ecosystem = ecosystem

    def supports(self, file_path: str) -> bool:
        if _load_parser(file_path) is None:
            return False
        profile = profile_for_path(
            file_path, ecosystem=self._ecosystem, project_path=self._root
        )
        return profile is None or profile.syntax_backend == "tree_sitter"

    def violations(self, ctx: CheckContext) -> list[Violation]:
        tree, parse_error = ctx.updated_tree()
        if parse_error is not None:
            updated_diags = [SyntaxDiagnostic("parse_exception", 1, 1, parse_error)]
        else:
            updated_diags = syntax_diagnostics(
                ctx.file_path, ctx.updated_content, tree=tree
            )
        if not updated_diags:
            return []

        base = ctx.base_content
        if not base.strip():
            return [("syntax_error", d.line, d.message) for d in updated_diags]

        base_diags = syntax_diagnostics(ctx.file_path, base)
        if not base_diags:
            return [("syntax_error", d.line, d.message) for d in updated_diags]

        line_map = unchanged_line_map(base, ctx.updated_content)
        allowed: Counter[tuple[str, int]] = Counter()
        for d in base_diags:
            mapped_line = line_map.get(d.line)
            if mapped_line is not None:
                allowed[(d.kind, mapped_line)] += 1

        violations: list[Violation] = []
        for d in updated_diags:
            key = (d.kind, d.line)
            if allowed[key] > 0:
                allowed[key] -= 1
                continue
            violations.append(("syntax_error", d.line, d.message))
        return violations


class ExistenceCheckLayer(Check):
    """Check wrapper over the differential existence check (``existence/`` package)."""

    name = "existence"

    def __init__(self, check: ExistenceCheck | None) -> None:
        self._check = check

    def supports(self, file_path: str) -> bool:
        if self._check is None:
            return False
        supports_path = getattr(self._check, "supports_path", None)
        if callable(supports_path):
            return bool(supports_path(file_path))
        return bool(self._check.supports(file_path))

    def violations(self, ctx: CheckContext) -> list[Violation]:
        if self._check is None:
            return []
        return self._check.violations(
            ctx.file_path, ctx.base_content, ctx.updated_content
        )


# A GCC diagnostic line with its location, as the object build prints it.
_GCC_LOCATION_RE = re.compile(
    r"^(?P<path>\S+):(?P<line>\d+):(?P<col>\d+): (?:fatal )?error: (?P<message>.*)$"
)
# Note / ``required from here`` lines kept after a diagnostic line.
_VIOLATION_CONTEXT_LINES = 6


def _diagnostic_rel_path(line: str, rel: str, root: Path) -> str | None:
    """Repository-relative path of the file a GCC diagnostic line names, or
    ``None`` when the line is no diagnostic or the file lies outside *root*."""
    m = _GCC_LOCATION_RE.match(line)
    if m is None:
        return None
    location = Path(m.group("path"))
    if location.is_absolute():
        candidates = [location]
    else:
        # Kbuild runs gcc from the O= directory; a stand-in Makefile may run
        # it from the source root or resolve an include relative to the
        # including file.
        arch = linux_kernel_kbuild.arch_for_file(rel, root)
        candidates = [
            compiler_out_dir(root, arch, "gcc") / location,
            root / location,
            (root / rel).parent / location,
        ]
    root_real = os.path.realpath(root)
    for candidate in candidates:
        real = os.path.realpath(candidate)
        # Only an existing file can be the one gcc read; the O=-relative
        # spelling of a source-root-relative path resolves to nothing.
        if real.startswith(root_real + os.sep) and Path(real).is_file():
            return os.path.relpath(real, root_real)
    return None


def _gcc_violations(errors: list[str], rel: str, root: Path) -> list[Violation]:
    """``(kind, line, text)`` for each GCC error line in *errors*.

    *line* is the diagnostic's line when it lies in the compiled file
    ``root/rel``; an error in another file (a header) carries ``line=0`` —
    no operator's lines contain it — and its location in *text*. The note
    lines following a diagnostic travel with it.
    """
    violations: list[Violation] = []
    for index, line in enumerate(errors):
        m = _GCC_LOCATION_RE.match(line)
        if m is None:
            continue
        in_file = _diagnostic_rel_path(line, rel, root) == rel
        context: list[str] = []
        for follow in errors[index + 1 : index + 1 + _VIOLATION_CONTEXT_LINES]:
            if _GCC_LOCATION_RE.match(follow) or follow == "[... truncated ...]":
                break
            context.append(follow)
        violations.append(
            (
                "compile_error",
                int(m.group("line")) if in_file else 0,
                "\n".join([line, *context]),
            )
        )
    return violations


@contextmanager
def pristine_tree_overlay(
    project_path: Path, base_by_path: Mapping[str, str]
) -> Iterator[None]:
    """Materialize the pristine content of every candidate file for the
    duration (empty content removes a file the candidate created) and put the
    candidate back afterwards. The base compile of the object-compile
    differential runs inside it, so an error the patch causes in another file
    becomes a residual instead of cancelling against a base run that saw the
    same broken file."""
    with ProjectOverlay(Path(project_path)) as overlay:
        overlay.write(dict(base_by_path))
        yield


# Includer translation units compiled per changed header, nearest to it first.
HEADER_INCLUDER_COMPILE_LIMIT = 3


def _no_diagnostic_violation(rel: str, errors: list[str]) -> Violation:
    """A failed build whose diagnostic line was not captured is still a
    failure; the record would otherwise say ``failed`` for a file the chain
    accepted."""
    tail = " | ".join(line.strip() for line in errors[-3:] if line.strip())
    return (
        "compile_error",
        0,
        f"{rel}: object build failed; no diagnostic line was captured: {tail}",
    )


def _header_result(results: list[CompileResult]) -> CompileResult:
    """One result over a changed header's includer compiles (*results*, at
    least one): failed with their residual errors when any failed, fail-open
    with their reasons when every one fail-opened, else clean; ``elapsed`` is
    the sum over the includers."""
    elapsed = sum(result.elapsed for result in results)
    failed = [result for result in results if not result.ok]
    if failed:
        return CompileResult(
            ok=False,
            errors=[line for result in failed for line in result.errors],
            arch=results[0].arch,
            elapsed=elapsed,
        )
    if all(result.fail_open for result in results):
        reasons = list(
            dict.fromkeys(result.reason for result in results if result.reason)
        )
        blocking = next(
            (result.blocking_error for result in results if result.blocking_error),
            None,
        )
        return CompileResult(
            ok=True,
            fail_open=True,
            reason="+".join(reasons) or None,
            arch=results[0].arch,
            elapsed=elapsed,
            blocking_error=blocking,
        )
    return CompileResult(ok=True, arch=results[0].arch, elapsed=elapsed)


class ObjectCompileCheck(Check):
    """Real ``make <file>.o`` of a changed C file under its kernel architecture
    and, through its includer translation units, of a changed header.

    The object build is the final judgment on whether the file compiles: no
    diagnostic allowlist, and ``arch/<name>/`` files build under their own
    SRCARCH with the cross toolchain. A header has no object of its own: up
    to :data:`HEADER_INCLUDER_COMPILE_LIMIT` ``.c`` files that include it
    (:func:`..existence.linux_kernel_kbuild.includer_sources`, nearest first)
    are compiled as the candidate holds them, and a residual error — located
    in the header or in an includer the candidate did not change — is the
    header's violation. Assembly and every other file type stay unsupported.

    It runs only while :attr:`candidate_complete` is set — the compile is
    sound only when every other file of the candidate under judgment is on
    disk (direct-apply acceptance, the whole-patch gate and its repair
    sessions, the checkpatch re-check); the per-group checks of the operator
    loop see a tree with the other groups still pending and skip it. The
    pristine tree's own diagnostics are subtracted
    (:func:`..existence.kernel_build.compile_file` with every candidate file
    reverted, see :meth:`set_candidate`); every residual error is a
    ``compile_error`` violation. An environmental skip is recorded in
    :attr:`records` as ``fail_open``, never as clean.
    """

    name = "compile"

    def __init__(self, root: Path | None) -> None:
        self._root = Path(root) if root is not None else None
        self._kernel = self._root is not None and is_linux_kernel_tree(self._root)
        #: Set by the pipeline while the worktree holds a complete candidate.
        self.candidate_complete = False
        #: Pristine content of every file the candidate touches (``""`` for a
        #: file it creates), registered by :meth:`set_candidate`.
        self.candidate_base: dict[str, str] = {}
        #: Record of the most recent compile of each file.
        self.records: dict[str, dict[str, Any]] = {}

    def set_candidate(
        self, base_files: Mapping[str, str], current_files: Mapping[str, str]
    ) -> None:
        """Register the candidate under judgment: the pristine content of every
        file it touches. The base compile of the differential then runs on the
        pristine tree, so an error the patch causes in another file (a header
        an includer reports) is a residual instead of cancelling against a base
        run that saw the same broken file."""
        self.candidate_base = {
            path: base_files.get(path, "")
            for path, content in current_files.items()
            if content != base_files.get(path, "")
        }

    def supports(self, file_path: str) -> bool:
        return bool(
            self.candidate_complete
            and self._kernel
            and file_path.endswith((".c", ".h"))
        )

    def violations(self, ctx: CheckContext) -> list[Violation]:
        if ctx.file_path.endswith(".h"):
            return self._header_violations(ctx)
        return self._compile_c(ctx)[0]

    def _compile_c(self, ctx: CheckContext) -> tuple[list[Violation], CompileResult]:
        """``compile_file`` the C file of *ctx*, record the result, and return
        its violations."""
        assert self._root is not None  # supports() requires a kernel tree
        path = ctx.file_path
        result = compile_file(
            self._root,
            path,
            patched_content=ctx.updated_content,
            arch=linux_kernel_kbuild.arch_for_file(path, self._root),
            base_content=ctx.base_content or None,
            pristine_overlay=self._pristine_overlay,
        )
        self.records[path] = compile_record(result, path)
        if result.ok:
            return [], result
        violations = _gcc_violations(result.errors, path, self._root)
        if not violations:
            violations = [_no_diagnostic_violation(path, result.errors)]
        return violations, result

    def _header_violations(
        self,
        ctx: CheckContext,
        reuse: dict[str, CompileResult] | None = None,
    ) -> list[Violation]:
        """Compile the includer translation units of the changed header of
        *ctx*; their residual errors are the header's violations. The record
        under the header aggregates the includers (``via`` lists them).
        *reuse* holds the result of every translation unit compiled so far
        while the candidate stayed on disk — its changed ``.c`` files and the
        includers compiled for an earlier header — and receives each includer
        compiled here, so a translation unit is compiled once per judgment."""
        header = ctx.file_path
        assert self._root is not None  # supports() requires a kernel tree
        try:
            includers = linux_kernel_kbuild.includer_sources(self._root, header)
        except linux_kernel_kbuild.BuildContextUnavailable:
            self.records[header] = self._fail_open_record(header, "no_includer_context")
            return []
        except linux_kernel_kbuild.KbuildError as exc:
            log.warning("includer resolution failed for {}: {}", header, exc)
            self.records[header] = self._fail_open_record(
                header, "includer_context_failed"
            )
            return []
        compiled: list[tuple[str, CompileResult]] = []
        for command in includers[:HEADER_INCLUDER_COMPILE_LIMIT]:
            includer = os.path.relpath(command.source_abs, self._root)
            result = None if reuse is None else reuse.get(includer)
            if result is None:
                result = self._compile_includer(includer)
                if reuse is not None:
                    reuse[includer] = result
            compiled.append((includer, result))
        results = [result for _includer, result in compiled]
        record = compile_record(_header_result(results), header)
        record["via"] = [includer for includer, _result in compiled]
        self.records[header] = record
        violations: list[Violation] = []
        for result in results:
            if not result.ok:
                violations.extend(_gcc_violations(result.errors, header, self._root))
        if record["status"] == "failed" and not violations:
            violations = [
                _no_diagnostic_violation(
                    header,
                    [
                        line
                        for result in results
                        if not result.ok
                        for line in result.errors
                    ],
                )
            ]
        return violations

    def _compile_includer(self, includer: str) -> CompileResult:
        """``compile_file`` an includer of a changed header as the candidate
        holds it. Its base content is its own pristine content — itself when
        the candidate leaves it unchanged — so the base compile runs on the
        pristine tree and a header defect stays a residual."""
        assert self._root is not None
        current = (self._root / includer).read_text(encoding="utf-8", errors="replace")
        return compile_file(
            self._root,
            includer,
            patched_content=current,
            arch=linux_kernel_kbuild.arch_for_file(includer, self._root),
            base_content=self.candidate_base.get(includer) or current,
            pristine_overlay=self._pristine_overlay,
        )

    def _fail_open_record(self, path: str, reason: str) -> dict[str, object]:
        """The compile record of *path* when the gate could not compile it."""
        assert self._root is not None
        record = compile_record(
            CompileResult(
                ok=True,
                fail_open=True,
                reason=reason,
                arch=linux_kernel_kbuild.arch_for_file(path, self._root),
            ),
            path,
        )
        record["via"] = []
        return record

    def _pristine_overlay(self) -> AbstractContextManager:
        assert self._root is not None
        return pristine_tree_overlay(self._root, self.candidate_base)

    def _violation_owner(
        self, violation: Violation, compiled: str, current_files: Mapping[str, str]
    ) -> str:
        """The candidate file a violation belongs to: the file its diagnostic
        names when that is another candidate file (typically a header), else
        the compiled file."""
        assert self._root is not None
        named = _diagnostic_rel_path(
            violation[2].split("\n", 1)[0], compiled, self._root
        )
        if named is not None and named != compiled and named in current_files:
            return named
        return compiled

    def candidate_violations(
        self,
        base_files: Mapping[str, str],
        current_files: Mapping[str, str],
    ) -> dict[str, list[Violation]]:
        """Compile every changed C file of the candidate and, through its
        includers, every changed header; ``{path: violations}`` for the files
        with residual errors, each error listed once under the file that owns
        it (:meth:`_violation_owner`).  Every translation unit is compiled
        once: the changed ``.c`` files first, then the includers of the
        changed headers, shared by every header that reaches them."""
        self.set_candidate(base_files, current_files)
        failures: dict[str, list[Violation]] = {}
        seen: set[tuple[str, str]] = set()

        def attribute(owner: str, violation: Violation) -> None:
            key = (owner, violation[2])
            if key not in seen:
                seen.add(key)
                failures.setdefault(owner, []).append(violation)

        changed = [
            CheckContext(
                file_path=path,
                base_content=base_files.get(path, ""),
                updated_content=content,
            )
            for path, content in current_files.items()
            if content != base_files.get(path, "")
            and content.strip()
            and self.supports(path)
        ]
        compiled: dict[str, CompileResult] = {}
        for ctx in changed:
            if ctx.file_path.endswith(".c"):
                violations, result = self._compile_c(ctx)
                compiled[ctx.file_path] = result
                for violation in violations:
                    owner = self._violation_owner(
                        violation, ctx.file_path, current_files
                    )
                    attribute(owner, violation)
        for ctx in changed:
            if ctx.file_path.endswith(".h"):
                for violation in self._header_violations(ctx, reuse=compiled):
                    owner = self._violation_owner(
                        violation, ctx.file_path, current_files
                    )
                    attribute(owner, violation)
        return failures

    def gate_payload(self, paths: Sequence[str]) -> dict[str, Any]:
        """``{"enabled", "files"}`` over *paths*' records — the compile-axis
        vocabulary of the Linux FL scoring. ``enabled`` is ``False`` when none
        of *paths* has a record (a patch touching only files the gate cannot
        compile, such as assembly): not compiled is not passed."""
        files = [self.records[path] for path in paths if path in self.records]
        return {"enabled": bool(files), "files": files}


@dataclass
class CheckChain:
    """Ordered checks over one file transition; first failure short-circuits."""

    checks: Sequence[Check] = field(default_factory=list)

    def supports(self, file_path: str) -> bool:
        return any(check.supports(file_path) for check in self.checks)

    def violations(self, ctx: CheckContext) -> list[Violation]:
        if ctx.updated_content == ctx.base_content:
            return []
        for check in self.checks:
            if not check.supports(ctx.file_path):
                continue
            violations = check.violations(ctx)
            if violations:
                log.debug(
                    "check '{}' failed on {} ({} violation(s), next checks skipped)",
                    check.name,
                    ctx.file_path,
                    len(violations),
                )
                return violations
        return []


def build_check_chain(
    existence_check: ExistenceCheck | None,
    *,
    compile_check: ObjectCompileCheck | None = None,
) -> CheckChain:
    """The standard chain: syntax → existence → (kernel object compile).

    Profiles whose ``syntax_backend`` is ``"existence_backend"`` (such as
    ``c_linux``) defer the syntax verdict to the existence check's Clang run.
    *compile_check*, when given, is the pipeline's kernel object-compile tier
    and judges only while its ``candidate_complete`` flag is set."""
    checks: list[Check] = [
        SyntaxCheck(
            root=existence_check.root if existence_check is not None else None,
            ecosystem=(
                getattr(existence_check, "ecosystem", "")
                if existence_check is not None
                else ""
            ),
        ),
        ExistenceCheckLayer(existence_check),
    ]
    if compile_check is not None:
        checks.append(compile_check)
    return CheckChain(checks)


__all__ = [
    "ExistenceCheckLayer",
    "Check",
    "CheckChain",
    "CheckContext",
    "SyntaxCheck",
    "Violation",
    "HEADER_INCLUDER_COMPILE_LIMIT",
    "build_check_chain",
    "ObjectCompileCheck",
    "pristine_tree_overlay",
]
