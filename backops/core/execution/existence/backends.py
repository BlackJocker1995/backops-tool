"""Language-frontend backends (pyright / tsc / javac) over one file on disk.

A tool that is missing, times out, or fails raises :class:`CheckerError`.
"""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from backops.core.execution.existence import linux_kernel_kbuild
from backops.core.execution.existence.linux_kernel_kbuild import (
    BuildContextUnavailable,
)
from backops.core.languages import PROFILES, existence_backends

log = logger.bind(component="ExistenceChecker")

TIMEOUT_SECONDS = 900


class CheckerError(RuntimeError):
    """The frontend could not produce diagnostics (missing tool, timeout, crash)."""


class CheckerCrashError(CheckerError):
    """The frontend ran but failed on one file (nonzero exit, unparsable output).

    Unlike :class:`CheckerError` this is per-file: the caller records the
    file as unchecked and continues instead of aborting the run.
    """


@dataclass(frozen=True)
class Diag:
    file: str
    line: int
    kind: str
    message: str
    syntax: bool
    is_error: bool = False


def tools_dir() -> Path | None:
    raw = os.environ.get("BACKOPS_TOOLS_DIR")
    if raw:
        return Path(raw).expanduser()
    default = Path("~/.local/share/backops-v2-tools").expanduser()
    return default if default.is_dir() else None


def _resolve_tool(name: str, relative: str) -> Path:
    """``$BACKOPS_TOOLS_DIR/<relative>`` when a tools dir is configured, else PATH."""
    tools = tools_dir()
    if tools is not None:
        candidate = tools / relative
        if candidate.exists():
            return candidate
    found = shutil.which(name)
    if found:
        return Path(found)
    raise CheckerError(
        f"existence checker '{name}' is not installed: set BACKOPS_TOOLS_DIR "
        f"(expected {relative}) or put '{name}' on PATH"
    )


def _node_types_dir() -> Path:
    raw = os.environ.get("BACKOPS_NODE_TYPES")
    if raw:
        path = Path(raw).expanduser()
    else:
        tools = tools_dir()
        path = tools / "node/node_modules/@types" if tools is not None else Path()
    if not (path / "node").is_dir():
        raise CheckerError(
            "tsc needs @types/node: set BACKOPS_NODE_TYPES or install it under "
            "$BACKOPS_TOOLS_DIR/node/node_modules/@types"
        )
    return path


def _run(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            encoding="utf-8",
            errors="surrogateescape",
            timeout=TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        raise CheckerCrashError(f"timeout after {TIMEOUT_SECONDS}s: {cmd[0]}") from exc
    except OSError as exc:
        raise CheckerError(f"could not run {cmd[0]}: {exc}") from exc


def _tail(proc: subprocess.CompletedProcess) -> str:
    return (
        f"stderr={proc.stderr.strip()[-400:]!r} stdout={proc.stdout.strip()[-400:]!r}"
    )


_TOOL_VERSIONS: dict[str, str] = {}


def _record_tool_version(name: str, tool: Path, *version_args: str) -> None:
    """Log which checker build classified this run (once per process).

    Classification keys on machine ids (pyright rule, tsc TS code, javac
    -XDrawDiagnostics key), but each kind's argument-extraction shapes are
    verified per release; this line makes a drifted checker visible in the
    run log. The probe is informational only: it never checks the check.
    """
    if name in _TOOL_VERSIONS:
        return
    version = "unknown"
    try:
        proc = subprocess.run(
            [str(tool), *version_args],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        lines = (proc.stdout + proc.stderr).strip().splitlines()
        if lines:
            version = lines[0].strip()
    except (subprocess.TimeoutExpired, OSError) as exc:
        log.warning("existence checker {} version probe failed: {}", name, exc)
    _TOOL_VERSIONS[name] = version
    log.info("existence checker {} version {}", name, version)


def run_git(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    return _run(["git", *args], cwd)


def git_output(cwd: Path, *args: str) -> str:
    proc = run_git(cwd, *args)
    if proc.returncode != 0:
        raise CheckerError(
            f"git {' '.join(args[:2])} rc={proc.returncode}: {_tail(proc)}"
        )
    return proc.stdout


def git_paths(cwd: Path, *args: str) -> list[str]:
    """Paths from a git listing command; *args* must include ``-z``."""
    return [p for p in git_output(cwd, *args).split("\0") if p]


PY_RULES = frozenset(
    {
        "reportUndefinedVariable",
        "reportAttributeAccessIssue",
        "reportMissingImports",
        "reportCallIssue",
        "reportUnusedVariable",
    }
)
_PYRIGHT_CONFIG = {"typeCheckingMode": "basic", "reportMissingModuleSource": False}

_CHECK_PY2 = r"""
import ast
import json
import sys

try:
    from pyflakes.checker import Checker
except ImportError:
    Checker = None

request = json.load(sys.stdin)
source = request["source"].encode("utf-8")
filename = request["path"]
imports = []
try:
    compile(source, filename, "exec")
    tree = ast.parse(source, filename)
except SyntaxError as exc:
    result = [{
        "line": exc.lineno or 1,
        "column": exc.offset or 1,
        "code": "SyntaxError",
        "message": str(exc.msg),
        "symbol": "",
    }]
else:
    result = []
    if Checker is not None:
        messages = Checker(tree, filename=filename).messages
        for m in messages:
            msg_type = type(m).__name__
            if msg_type in (
                "UndefinedName",
                "UndefinedLocal",
                "UndefinedExport",
                "UnusedVariable",
            ):
                sym = m.message_args[0] if getattr(m, "message_args", None) else ""
                col = getattr(m, "col", 0) + 1
                result.append({
                    "line": m.lineno,
                    "column": col,
                    "code": msg_type,
                    "message": m.message % getattr(m, "message_args", ()),
                    "symbol": sym,
                })
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.append({
                "line": node.lineno,
                "kind": "import",
                "module": "",
                "level": 0,
                "names": [alias.name for alias in node.names],
            })
        elif isinstance(node, ast.ImportFrom):
            imports.append({
                "line": node.lineno,
                "kind": "from",
                "module": node.module or "",
                "level": getattr(node, "level", 0) or 0,
                "names": [alias.name for alias in node.names],
            })
json.dump({"diags": result, "imports": imports}, sys.stdout)
"""


def resolve_python2_tool() -> Path | None:
    raw = os.environ.get("BACKOPS_PYTHON2")
    if raw:
        candidate = Path(raw).expanduser()
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    candidate = Path("~/software/python2/bin/python2.7").expanduser()
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return candidate
    found = shutil.which("python2.7") or shutil.which("python2")
    return Path(found) if found else None


def run_python2(root: Path, rel: str) -> list[Diag]:
    tool = resolve_python2_tool()
    if tool is None:
        raise CheckerError(
            "python2 interpreter unavailable; configure BACKOPS_PYTHON2, "
            "~/software/python2/bin/python2.7, or PATH"
        )
    _record_tool_version("python2", tool, "--version")
    content = (root / rel).read_text(encoding="utf-8", errors="replace")
    proc = subprocess.run(
        [str(tool), "-E", "-s", "-c", _CHECK_PY2],
        input=json.dumps({"source": content, "path": rel}),
        cwd=root,
        capture_output=True,
        text=True,
        timeout=TIMEOUT_SECONDS,
    )
    if proc.returncode != 0:
        raise CheckerCrashError(
            f"python2 checker failed ({proc.returncode}): {_tail(proc)}"
        )
    try:
        payload = json.loads(proc.stdout)
    except Exception as exc:
        raise CheckerCrashError(
            f"python2 produced invalid JSON: {_tail(proc)}"
        ) from exc

    raw = payload.get("diags", [])
    raw_imports = payload.get("imports", [])
    diags: list[Diag] = []
    for item in raw:
        code = item.get("code")
        line = int(item.get("line", 1))
        msg = item.get("message", "")
        if code == "SyntaxError":
            diags.append(
                Diag(
                    file=rel,
                    line=line,
                    kind="syntax",
                    message=f"SyntaxError: {msg}",
                    syntax=True,
                )
            )
        elif code in ("UndefinedName", "UndefinedLocal", "UndefinedExport"):
            symbol = item.get("symbol", "")
            if not symbol and msg:
                m = re.search(r"'(.*?)'", msg)
                symbol = m.group(1) if m else msg
            diags.append(
                Diag(
                    file=rel,
                    line=line,
                    kind="reportUndefinedVariable",
                    message=f'"{symbol}" is not defined',
                    syntax=False,
                )
            )
        elif code == "UnusedVariable":
            symbol = item.get("symbol", "")
            if not symbol and msg:
                m = re.search(r"'(.*?)'", msg)
                symbol = m.group(1) if m else msg
            diags.append(
                Diag(
                    file=rel,
                    line=line,
                    kind="reportUnusedVariable",
                    message=f"local variable '{symbol}' is assigned but never used",
                    syntax=False,
                )
            )
    diags.extend(_py2_internal_import_diags(root, rel, raw_imports))
    return diags


def _py_module_search_roots(root: Path) -> tuple[Path, ...]:
    roots = [root]
    src = root / "src"
    if src.is_dir():
        roots.append(src)
    return tuple(roots)


def _py_top_level_is_internal(root: Path, module: str) -> bool:
    top = module.split(".")[0]
    if not top:
        return False
    return any(
        (base / top).is_dir() or (base / f"{top}.py").is_file()
        for base in _py_module_search_roots(root)
    )


def _resolve_py_module_file(root: Path, dotted: str) -> Path | None:
    if not dotted:
        return None
    parts = dotted.split(".")
    for base in _py_module_search_roots(root):
        mod_py = base.joinpath(*parts[:-1], f"{parts[-1]}.py")
        if mod_py.is_file():
            return mod_py
        pkg_init = base.joinpath(*parts, "__init__.py")
        if pkg_init.is_file():
            return pkg_init
    return None


def _resolve_relative_base(root: Path, rel: str, level: int) -> str | None:
    """Dotted package path for a relative import at *level* from *rel*."""
    rel_path = Path(rel)
    pkg_parts = list(rel_path.parent.parts)
    if pkg_parts and pkg_parts[0] == "src" and (root / "src").is_dir():
        pkg_parts = pkg_parts[1:]
    up = level - 1
    if up > len(pkg_parts):
        return None
    if up > 0:
        pkg_parts = pkg_parts[:-up]
    return ".".join(pkg_parts)


def _py_static_defined_names(mod_file: Path) -> set[str] | None:
    """Names statically bound at module scope, or ``None`` if dynamic/unparseable."""
    # shortcut: parses imported module with host Python 3 ast, so py2-only syntax skips symbol check
    try:
        tree = ast.parse(mod_file.read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError):
        return None
    names: set[str] = set()
    stack: list[ast.stmt] = list(tree.body)
    while stack:
        stmt = stack.pop()
        if isinstance(stmt, (ast.FunctionDef, ast.ClassDef)):
            if stmt.name == "__getattr__":
                return None
            names.add(stmt.name)
        elif isinstance(stmt, ast.Import):
            names.update(a.asname or a.name.split(".")[0] for a in stmt.names)
        elif isinstance(stmt, ast.ImportFrom):
            if any(a.name == "*" for a in stmt.names):
                return None
            names.update(a.asname or a.name for a in stmt.names)
        elif isinstance(stmt, ast.Assign):
            targets = list(stmt.targets)
            while targets:
                t = targets.pop()
                if isinstance(t, ast.Name):
                    names.add(t.id)
                elif isinstance(t, (ast.Tuple, ast.List)):
                    targets.extend(t.elts)
        elif isinstance(stmt, (ast.If, ast.Try, ast.With, ast.For)):
            for attr in ("body", "orelse", "finalbody"):
                stack.extend(getattr(stmt, attr, ()))
            for h in getattr(stmt, "handlers", ()):
                stack.extend(h.body)
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            fn = stmt.value.func
            if isinstance(fn, ast.Name) and fn.id in ("setattr", "exec"):
                return None
    return names


def _py2_internal_import_diags(
    root: Path, rel: str, raw_imports: list[dict]
) -> list[Diag]:
    diags: list[Diag] = []
    defined_cache: dict[Path, set[str] | None] = {}

    def missing_mod(line: int, mod: str) -> None:
        diags.append(
            Diag(
                file=rel,
                line=line,
                kind="reportMissingImports",
                message=f'Import "{mod}" could not be resolved',
                syntax=False,
            )
        )

    for imp in raw_imports:
        line = int(imp.get("line", 1))
        kind = imp.get("kind")
        module = str(imp.get("module") or "")
        level = int(imp.get("level") or 0)
        names = [str(n) for n in imp.get("names", [])]
        if kind == "import":
            for mod in names:
                if (
                    _py_top_level_is_internal(root, mod)
                    and _resolve_py_module_file(root, mod) is None
                ):
                    missing_mod(line, mod)
            continue
        if kind != "from":
            continue
        if level > 0:
            rel_base = _resolve_relative_base(root, rel, level)
            if rel_base is None:
                missing_mod(line, "." * level + module)
                continue
            full_mod = (
                f"{rel_base}.{module}" if rel_base and module else (module or rel_base)
            )
            display = "." * level + module
        else:
            if not _py_top_level_is_internal(root, module):
                continue
            full_mod = display = module
        mod_file = _resolve_py_module_file(root, full_mod) if full_mod else None
        if mod_file is None:
            missing_mod(line, display)
            continue
        if mod_file not in defined_cache:
            defined_cache[mod_file] = _py_static_defined_names(mod_file)
        defined = defined_cache[mod_file]
        if defined is None:
            continue
        for sym in names:
            if sym == "*" or sym in defined:
                continue
            if mod_file.name == "__init__.py" and (
                (mod_file.parent / f"{sym}.py").is_file()
                or (mod_file.parent / sym / "__init__.py").is_file()
            ):
                continue
            diags.append(
                Diag(
                    file=rel,
                    line=line,
                    kind="reportAttributeAccessIssue",
                    message=f'"{sym}" is unknown import symbol',
                    syntax=False,
                )
            )
    return diags


def run_pyright(root: Path, rel: str) -> list[Diag]:
    pyright = _resolve_tool("pyright", "node/node_modules/.bin/pyright")
    _record_tool_version("pyright", pyright, "--version")

    with tempfile.TemporaryDirectory(prefix="pyright-env-") as env_dir:
        env_path = Path(env_dir)
        target_env = env_path / "target"
        site_pkgs = (
            target_env
            / "lib"
            / f"python{sys.version_info.major}.{sys.version_info.minor}"
            / "site-packages"
        )
        site_pkgs.mkdir(parents=True, exist_ok=True)

        pyright_config = {
            **_PYRIGHT_CONFIG,
            "venvPath": str(env_path),
            "venv": "target",
            "extraPaths": [str(root), str(root / "src")],
            **{rule: "error" for rule in PY_RULES},
        }
        config = root / f".backops-pyright-{uuid.uuid4().hex}.json"
        config.write_text(json.dumps(pyright_config))
        try:
            proc = _run(
                [str(pyright), "--outputjson", "--project", config.name, rel], root
            )
        finally:
            config.unlink(missing_ok=True)

    # 0 = clean, 1 = errors reported
    if proc.returncode not in (0, 1):
        raise CheckerCrashError(f"pyright rc={proc.returncode}: {_tail(proc)}")
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise CheckerCrashError(
            f"pyright produced unparsable output: {_tail(proc)}"
        ) from exc
    if data.get("summary", {}).get("filesAnalyzed", 0) < 1:
        raise CheckerCrashError(f"pyright analyzed no files for {rel}: {_tail(proc)}")
    raw = data.get("generalDiagnostics", [])
    if proc.returncode == 1 and not any(d.get("severity") == "error" for d in raw):
        raise CheckerCrashError(f"pyright rc=1 reported no errors: {_tail(proc)}")
    diags = []
    for d in raw:
        rule = d.get("rule")
        if rule is None and d["severity"] != "error":
            continue
        diags.append(
            Diag(
                file=os.path.relpath(
                    os.path.realpath(d["file"]), os.path.realpath(root)
                ),
                line=d["range"]["start"]["line"] + 1,
                kind=rule or "syntax",
                message=d["message"].splitlines()[0],
                syntax=rule is None,
            )
        )
    return diags


# Plain-JS extensions: checkJs infers JS signatures from bodies (mixins,
# arguments-based APIs), so arity there is inference noise, not a declared-
# signature mismatch.
JS_ONLY_EXTS = PROFILES["javascript"].extensions
TS_CODES = frozenset(
    {
        "TS2304",  # Cannot find name
        "TS2305",  # Module has no exported member
        "TS2307",  # Cannot find module
        "TS2339",  # Property does not exist on type
        "TS2551",  # Property does not exist. Did you mean
        "TS2552",  # Cannot find name. Did you mean
        "TS2554",  # Expected N arguments, but got M
        "TS2555",  # Expected at least N arguments
        "TS2614",  # Module has no exported member (default import hint)
        "TS2724",  # Module has no exported member. Did you mean
    }
)
TS_ARITY = frozenset({"TS2554", "TS2555"})
TS_MODULE_CODES = frozenset({"TS2307", "TS2305", "TS2614", "TS2724"})
_TS_LINE = re.compile(r"^(.+?)\((\d+),(\d+)\): error (TS\d+): (.*)$")


def run_tsc(root: Path, rel: str) -> list[Diag]:
    tsc = _resolve_tool("tsc", "node/node_modules/.bin/tsc")
    _record_tool_version("tsc", tsc, "--version")
    types_dir = _node_types_dir()
    cmd = [
        str(tsc),
        "--noEmit",
        "--pretty",
        "false",
        "--allowJs",
        "--checkJs",
        "--skipLibCheck",
        "--target",
        "es2022",
        "--module",
        "preserve",
        "--moduleResolution",
        "bundler",
        "--jsx",
        "preserve",
        "--typeRoots",
        str(types_dir),
        "--types",
        "node",
        rel,
    ]
    proc = _run(cmd, root)
    diags = []
    for line in proc.stdout.splitlines():
        if line.startswith("error TS"):
            raise CheckerCrashError(f"tsc option/config failure: {line[:300]}")
        m = _TS_LINE.match(line)
        if not m:
            continue
        code = m.group(4)
        diags.append(
            Diag(
                file=os.path.normpath(m.group(1)),
                line=int(m.group(2)),
                kind=code,
                message=m.group(5),
                syntax=code.startswith("TS1") and len(code) == 6,
            )
        )
    # 0 = clean, 1/2 = errors reported
    if proc.returncode not in (0, 1, 2):
        raise CheckerCrashError(f"tsc rc={proc.returncode}: {_tail(proc)}")
    if proc.returncode != 0 and not diags:
        raise CheckerCrashError(
            f"tsc rc={proc.returncode} reported no errors: {_tail(proc)}"
        )
    return diags


# ---------------------------------------------------------------------------
# C (Linux Kernel): c_linux_kernel backend, using Clang and Linux Kbuild.
# Generic C SARIF parsing and rule tables below are compiler-specific, not
# kernel-specific; shapes verified against Ubuntu clang 18.1.3.
# Compile context is kernel-specific and is never synthesized.
# ---------------------------------------------------------------------------

# ruleId -> language-neutral category label (classify.category consumes this).
C_RULE_CATEGORY = {
    "1075": "missing_module",  # 'x.h' file not found
    "4839": "undefined_name",  # use of undeclared identifier
    "4840": "undefined_name",  # use of undeclared identifier (with fix-it hint)
    "4833": "undefined_name",  # use of undeclared label
    "5061": "undefined_name",  # call to undeclared function
    "4865": "undefined_name",  # unknown type name
    "3811": "no_member",  # no member named 'm' in 'struct s'
    "3813": "no_member",  # no member named 'm' (with fix-it hint)
    "3383": "no_member",  # field designator 'm' does not refer to any field
    "4718": "call_mismatch",  # too few arguments to function call
    "4724": "call_mismatch",  # too many arguments to function call (expected 0)
    "4728": "call_mismatch",  # too many arguments to function call (expected single)
    "4743": "call_mismatch",  # returning/initializing incompatible struct/union type
    "4767": "call_mismatch",  # incomplete definition of type
    "5148": "call_mismatch",  # void function should not return a value
    "5150": "call_mismatch",  # non-void function should return a value
    "3068": "call_mismatch",  # conflicting types
    "5187": "call_mismatch",  # incompatible pointer types
    "5189": "call_mismatch",  # incompatible integer to pointer conversion
    "5190": "call_mismatch",  # incompatible pointer to integer conversion
    "4412": "duplicate_definition",  # redefinition
}
# Category labels for diagnostics that depend on -Werror (active when SARIF
# reports level == "error"): only flagged when promoted to an error by the
# active Kbuild flags, never as bare warnings.
C_ERROR_CATEGORY = {
    "5178": "call_mismatch",  # comparison of distinct pointer types
    "5185": "call_mismatch",  # passing/returning discards qualifiers
    "6283": "call_mismatch",  # non-void function does not return a value
    "6864": "unused_binding",  # unused variable
}
# Parse-error ruleIds for unconditional syntax errors — shapes a healthy file
# never produces once the real compile command expands kernel macros.  Ids
# verified against Ubuntu clang 18.1.3 SARIF.  Bare "expected identifier"
# ("1501") stays out: a cascade product of undeclared identifiers, not a
# syntax shape.
C_SYNTAX_RULES = frozenset(
    {"14", "106", "1459", "17", "1456", "1488", "1495", "1522", "1543"}
)
_C_CASCADE_ERROR_RULES = frozenset({"1501"})
# A base TU with an unresolved include truncates its diagnostic stream, so
# the subtraction would be computed against an incomplete base: environment
# error, never a diff (the generation loop already tried to close the gap).
BASE_TRUNCATING_KINDS: dict[str, frozenset[str]] = {
    "c_linux_kernel": frozenset({"1075"})
}
_C_QUOTED = re.compile(r"'([\w./]+)'")
_C_UNKNOWN_RULES: set[str] = set()

_ANALYSIS_FLAGS = [
    "-fsyntax-only",
    "-ferror-limit=0",
    "-fdiagnostics-format=sarif",
    "-Wno-sarif-format-unstable",
]


def _analysis_argv(ctx: linux_kernel_kbuild.CommandContext) -> list[str]:
    """The compile command turned into a syntax-only SARIF analysis argv."""
    return [*linux_kernel_kbuild.single_tu_flags(ctx), *_ANALYSIS_FLAGS, ctx.source_abs]


def _sarif_results(proc: subprocess.CompletedProcess, what: str) -> list[dict]:
    text = proc.stderr.lstrip()
    if not text.startswith('{"$schema"'):
        raise CheckerCrashError(
            f"clang produced no SARIF output for {what}: {_tail(proc)}"
        )
    try:
        data, _ = json.JSONDecoder().raw_decode(text)
    except json.JSONDecodeError as exc:
        raise CheckerCrashError(
            f"clang SARIF unparsable for {what}: {_tail(proc)}"
        ) from exc
    return data.get("runs", [{}])[0].get("results", [])


def _clang_diags(root: Path, rel: str, results: list[dict]) -> list[Diag]:
    diags: list[Diag] = []
    for r in results:
        level = str(r.get("level") or "")
        if level == "note":
            continue
        rule = str(r.get("ruleId") or "")
        if not rule:
            continue
        is_error = level == "error"
        if (
            not is_error
            and rule not in C_RULE_CATEGORY
            and rule not in C_SYNTAX_RULES
            and rule not in _C_UNKNOWN_RULES
        ):
            _C_UNKNOWN_RULES.add(rule)
            log.warning("clang ruleId {} not in the C tables; ignored", rule)
        location = (r.get("locations") or [{}])[0].get("physicalLocation", {})
        uri = location.get("artifactLocation", {}).get("uri", "")
        path = uri[7:] if uri.startswith("file://") else uri
        if path:
            path = os.path.relpath(os.path.realpath(path), os.path.realpath(root))
        else:
            path = rel
        region = location.get("region", {})
        message = r.get("message", {}).get("text", "").splitlines()[0]
        diags.append(
            Diag(
                file=path,
                line=int(region.get("startLine", 0)),
                kind=rule,
                message=message,
                syntax=rule in C_SYNTAX_RULES,
                is_error=is_error,
            )
        )
    return diags


def _run_clang_once(
    clang: Path, root: Path, rel: str, ctx: linux_kernel_kbuild.CommandContext
) -> list[Diag]:
    proc = _run([str(clang), *_analysis_argv(ctx)], ctx.cwd)
    if proc.returncode not in (0, 1):
        raise CheckerCrashError(f"clang rc={proc.returncode} for {rel}: {_tail(proc)}")
    results = _sarif_results(proc, rel)
    if proc.returncode == 1 and not results:
        raise CheckerCrashError(
            f"clang rc=1 reported no results for {rel}: {_tail(proc)}"
        )
    return _clang_diags(root, rel, results)


def _missing_includes(diags: list[Diag]) -> list[str]:
    """Include specifiers of unresolved ``#include`` lines (ruleId 1075)."""
    specs: list[str] = []
    for d in diags:
        if d.kind != "1075":
            continue
        m = _C_QUOTED.search(d.message)
        if m:
            specs.append(m.group(1))
    return sorted(set(specs))


def _object_target_for_command(
    ctx: linux_kernel_kbuild.CommandContext, root_real: str
) -> str | None:
    for idx, arg in enumerate(ctx.argv):
        if arg == "-o" and idx + 1 < len(ctx.argv):
            out = ctx.argv[idx + 1].removeprefix("./")
            if out.endswith(".o") and not Path(out).is_absolute() and ".." not in Path(out).parts:
                return out
    src_real = os.path.realpath(ctx.source_abs)
    if src_real.startswith(root_real + os.sep) and ctx.source_abs.endswith(".c"):
        return str(Path(os.path.relpath(src_real, root_real)).with_suffix(".o"))
    return None


def run_c_linux_kernel(root: Path, rel: str) -> list[Diag]:
    """C (Linux Kernel): analyze ``root/rel`` with its Kbuild compile context.

    A header is analyzed through its includer TUs' commands.  A missing
    include triggers the Kbuild generation loop (bounded); whatever remains
    unresolved is returned — the check turns a base occurrence into an
    environment error and an edit occurrence into a violation.  A file under
    ``arch/<name>/`` is analyzed under that architecture's configuration.
    """
    linux_kernel_kbuild.require_linux_kernel_tree(root)
    arch = linux_kernel_kbuild.arch_for_file(rel, root)
    clang = _resolve_tool("clang", "llvm/bin/clang")
    _record_tool_version("clang", clang, "--version")
    try:
        if rel.endswith(".h"):
            commands = linux_kernel_kbuild.includer_sources(root, rel)
        else:
            commands = [linux_kernel_kbuild.compile_command(root, rel)]
    except linux_kernel_kbuild.KbuildError as exc:
        raise CheckerError(f"c_linux_kernel Kbuild: {exc}") from exc
    # BuildContextUnavailable propagates: the check records it per file.
    owner_dirs = sorted({c.owner_dir for c in commands})
    root_real = os.path.realpath(root)
    object_targets = list(
        dict.fromkeys(
            target
            for c in commands
            if (target := _object_target_for_command(c, root_real)) is not None
        )
    )
    diags: list[Diag] = []
    for round_idx in range(linux_kernel_kbuild.GENERATION_ROUNDS + 1):
        diags = []
        for ctx in commands:
            diags += _run_clang_once(clang, root, rel, ctx)
        missing = _missing_includes(diags)
        if not missing or round_idx == linux_kernel_kbuild.GENERATION_ROUNDS:
            return diags
        if not any(
            linux_kernel_kbuild.generate_missing_header(
                root, owner_dirs, spec, arch, object_targets=object_targets
            )
            for spec in missing
        ):
            return diags
    return diags


JAVA_KEY_PREFIXES = (
    "compiler.err.cant.resolve",
    "compiler.err.doesnt.exist",
    "compiler.err.cant.apply.symbol",
    "compiler.err.not.def.public.cant.access",
    "compiler.err.override",
    "compiler.err.does.not.override.abstract",
    "compiler.err.already.defined",
)
JAVA_SYNTAX_PREFIXES = (
    "compiler.err.expected",
    "compiler.err.illegal.start.of",
    "compiler.err.premature.eof",
    "compiler.err.not.stmt",
    "compiler.err.orphaned",
    "compiler.err.else.without.if",
    "compiler.err.class.method.or.field.expected",
)
# -XDrawDiagnostics prints only the basename, so sourcepath files sharing the
# checked file's basename are attributed to it; their diagnostics appear in
# both the base and the post run and cancel.
_JAVAC_LINE = re.compile(r"^(.+?\.java):(\d+):(\d+): (compiler\.err\.[\w.]+): ?(.*)$")
PACKAGE_RE = re.compile(r"^\s*package\s+([\w.]+)\s*;", re.M)
_ROOTS_CACHE: dict[tuple[str, str], set[str]] = {}


def java_source_roots(root: Path, rel: str) -> list[str]:
    head = git_output(root, "rev-parse", "HEAD").strip()
    key = (str(root), head)
    if key not in _ROOTS_CACHE:
        tracked = git_paths(root, "ls-files", "-z", "--", "*.java")
        _ROOTS_CACHE[key] = _package_roots(root, tracked)
    untracked = git_paths(
        root, "ls-files", "-z", "--others", "--exclude-standard", "--", "*.java"
    )
    return sorted(_ROOTS_CACHE[key] | _package_roots(root, [*untracked, rel]))


def _package_roots(root: Path, rels: list[str]) -> set[str]:
    roots: set[str] = set()
    probed: set[str] = set()
    for rel in rels:
        parent = os.path.dirname(rel)
        if parent in probed:
            continue
        probed.add(parent)
        try:
            text = (root / rel).read_text(encoding="utf-8", errors="ignore")[:4000]
        except OSError:
            continue
        m = PACKAGE_RE.search(text)
        pkg_path = m.group(1).replace(".", "/") if m else ""
        if not pkg_path:
            roots.add(parent or ".")
        elif parent == pkg_path:
            roots.add(".")
        elif parent.endswith("/" + pkg_path):
            roots.add(parent[: -len(pkg_path) - 1])
    return roots


def _argfile_quote(arg: str) -> str:
    """javac splits @argfiles on whitespace; quoted arguments keep spaces."""
    return '"' + arg.replace("\\", "\\\\").replace('"', '\\"') + '"'


def run_javac(root: Path, rel: str) -> list[Diag]:
    javac = _resolve_tool("javac", "jdk/bin/javac")
    _record_tool_version("javac", javac, "-version")
    roots = java_source_roots(root, rel)
    with tempfile.TemporaryDirectory(prefix="javac-out-") as out:
        args = [
            "-d",
            out,
            "-proc:none",
            "-implicit:none",
            "-XDrawDiagnostics",
            "-XDshould-stop.ifError=FLOW",
            "-Xmaxerrs",
            "100000",
            "-nowarn",
            "-Xlint:none",
            "-encoding",
            "UTF-8",
            "-sourcepath",
            os.pathsep.join(roots),
            rel,
        ]
        argfile = Path(out) / "args"
        argfile.write_text("\n".join(map(_argfile_quote, args)), encoding="utf-8")
        proc = _run([str(javac), f"@{argfile}"], root)
    # 0 = clean, 1 = compile errors
    if proc.returncode not in (0, 1):
        raise CheckerCrashError(f"javac rc={proc.returncode}: {_tail(proc)}")
    matches = [m for m in map(_JAVAC_LINE.match, proc.stderr.splitlines()) if m]
    if proc.returncode == 1 and not matches:
        raise CheckerCrashError(f"javac rc=1 reported no errors: {_tail(proc)}")
    name = os.path.basename(rel)
    return [
        Diag(
            file=rel,
            line=int(m.group(2)),
            kind=m.group(4),
            message=m.group(5),
            syntax=m.group(4).startswith(JAVA_SYNTAX_PREFIXES),
        )
        for m in matches
        if os.path.basename(m.group(1)) == name
    ]


# Runners per existence backend; a registry-declared backend
# without a runner (or vice versa) is an import-time error.
_RUNNERS: dict[str, Callable[[Path, str], list[Diag]]] = {
    "python": run_pyright,
    "javascript": run_tsc,
    "java": run_javac,
    "c_linux_kernel": run_c_linux_kernel,
}
if set(_RUNNERS) != existence_backends():
    raise ValueError(
        "existence frontends declared by the language registry "
        f"({sorted(existence_backends())}) do not match the installed "
        f"runners ({sorted(_RUNNERS)})"
    )


def run_backend(backend_id: str, root: Path, rel: str) -> list[Diag]:
    return _RUNNERS[backend_id](root, rel)


def is_existence_class(backend_id: str, d: Diag) -> bool:
    if d.syntax:
        return False
    if backend_id == "python":
        return d.kind in PY_RULES
    if backend_id == "javascript":
        if d.kind in TS_ARITY and d.file.endswith(JS_ONLY_EXTS):
            return False
        return d.kind in TS_CODES
    if backend_id == "c_linux_kernel":
        if d.kind in C_RULE_CATEGORY:
            return True
        return d.is_error and d.kind not in _C_CASCADE_ERROR_RULES
    return d.kind.startswith(JAVA_KEY_PREFIXES)


__all__ = [
    "BuildContextUnavailable",
    "CheckerError",
    "CheckerCrashError",
    "Diag",
    "is_existence_class",
    "run_backend",
]
