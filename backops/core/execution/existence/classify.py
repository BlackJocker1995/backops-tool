"""Classify an introduced existence diagnostic as violation / external / in_tree.

Dispatch keys on the checker's machine identifier carried by ``Diag.kind`` —
pyright's ``rule`` (from ``--outputjson``), tsc's ``TSxxxx`` diagnostic code,
javac's ``-XDrawDiagnostics`` key.  Message text is extracted only for the argument
each kind carries (module specifier, symbol name); an argument that fails to
extract fails closed (``violation``), so a checker reword tightens the check
instead of silently passing it.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from backops.core.execution.existence.backends import (
    C_ERROR_CATEGORY,
    C_RULE_CATEGORY,
    PACKAGE_RE,
    TS_MODULE_CODES,
    CheckerError,
    Diag,
    git_paths,
    run_git,
)
from backops.core.execution.tree_sitter_scope import (
    _load_parser,
    _smallest_enclosing_node,
)
from backops.core.languages import existence_backends


@dataclass
class ClassifyContext:
    root: Path
    source_commit: str
    file_path: str
    content: str
    post_diags: tuple[Diag, ...] = ()

    @cached_property
    def java_post_tree(self) -> _JavaTree:
        """The edited target tree as on disk, untracked files included."""
        paths = git_paths(
            self.root,
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
            "--",
            "*.java",
        )
        present = [p for p in paths if (self.root / p).is_file()]
        return _JavaTree([*present, self.file_path])

    @cached_property
    def py_binding_targets(
        self,
    ) -> tuple[tuple[frozenset[tuple[int, str]], ...], frozenset[tuple[int, str]]]:
        """``(sequence_unpack_targets, single_targets)`` of ``(line, name)`` pairs."""
        return _py_parse_binding_targets(self.content, self.file_path)


# ---------------------------------------------------------------------------
# Python (pyright). Rules arrive from --outputjson; messages carry the args.
# Shapes verified against pyright 1.1.414 (see AGENTS.md, Existence Checkers).
# ---------------------------------------------------------------------------

# reportMissingImports
_PY_IMPORT_MODULE = re.compile(r'^Import "([\w.]+)" could not be resolved')
# reportAttributeAccessIssue argument shapes
_PY_UNKNOWN_IMPORT = re.compile(r'^"(\w+)" is unknown import symbol')
_PY_MODULE_ATTR = re.compile(r'^"(\w+)" is not a known attribute of module "([\w.]+)"')
_PY_CLASS_ATTR = re.compile(r'^Cannot (?:access|assign to|delete) attribute "(\w+)"')
# reportCallIssue names its callee on overload mismatches; arity messages
# ("Expected 2 arguments...", "Argument missing for parameter...") name no entity.
_PY_OVERLOAD_CALLEE = re.compile(r'^No overloads for "(\w+)"')
# reportUnusedVariable (pyright and python2 pyflakes checker)
_PY_UNUSED_VARIABLE = re.compile(
    r'^(?:Variable "(\w+)" is not accessed'
    r"|local variable '(\w+)' is assigned(?: to)? but never used)$"
)
_PY_SEQUENCE_TARGET_TYPES = frozenset(
    {"pattern_list", "tuple_pattern", "list_pattern", "tuple", "list"}
)
_PY_UNPACK_DESCEND_TYPES = _PY_SEQUENCE_TARGET_TYPES | frozenset(
    {
        "list_splat_pattern",
        "parenthesized_pattern",
        "list_splat",
        "parenthesized_expression",
    }
)


def _py_definition_regex(name: str) -> str:
    """Per-line PCRE for statements defining *name* (use re.M on whole content).

    Textual approximation of the grammar's definition positions (def / class
    / assignment / import), used for in-file search and ``git grep`` over
    whole trees where no parser runs.  Its one explicit exclusion mirrors the
    grammar: a ``name=value`` line ending in a comma is a keyword argument in
    an exploded argument list (or an exploded parameter default), which binds
    nothing.  The mirror-image gap is accepted: a real tuple assignment
    ``name = value,`` is missed, so the tree rule can under-classify to
    ``external`` but never fabricates a definition.
    """
    n = re.escape(name)
    return (
        rf"^\s*(?:async\s+)?(?:def|class)\s+{n}\b"
        rf"|^\s*(?:(?:self|cls)\.)?{n}\s*(?::|=(?!=))(?!.*,[ \t]*$)"
        rf"|^\s*(?:from\s+\S+\s+)?import\s+.*\b{n}\b"
    )


def _py_top_level_internal(root: Path, module: str) -> bool:
    """Whether *module* is a package of this tree, not a third-party import.

    Probes the two standard layouts — package dirs / modules directly under
    the root, and under ``root/src`` (the src-layout packaging convention).
    """
    if module.startswith("."):
        return True
    top = module.split(".")[0]
    for base in (root, root / "src"):
        if (base / top).is_dir() or (base / f"{top}.py").is_file():
            return True
    return False


def _git_grep(root: Path, regex: str, rev: str | None, pathspec: str) -> bool:
    """Search *rev*, or the working tree including untracked files."""
    scope = [rev] if rev else []
    flags = [] if rev else ["--untracked"]
    proc = run_git(
        root, "grep", "-q", "-P", *flags, "-e", regex, *scope, "--", pathspec
    )
    if proc.returncode not in (0, 1):
        raise CheckerError(
            f"git grep rc={proc.returncode} (rev={rev or 'worktree'}): {proc.stderr.strip()[-400:]}"
        )
    return proc.returncode == 0


def _py_tree_rule(ctx: ClassifyContext, name: str) -> str:
    """Judge a reference by where *name* is defined.

    pyright's attribute and overload diagnostics depend on inference
    (metaclass attributes, mocks, setUp-assigned fields, stub overload sets),
    so a name defined anywhere in the edited tree is ``in_tree``; defined only
    upstream is backport drift; defined in neither tree is an entity the
    project never owned (stdlib / typeshed).
    """
    regex = _py_definition_regex(name)
    if re.search(regex, ctx.content, re.M) or _git_grep(ctx.root, regex, None, "*.py"):
        return "in_tree"
    if ctx.source_commit and _git_grep(ctx.root, regex, ctx.source_commit, "*.py"):
        return "violation"
    return "external"


def _py_from_import_module(content: str, file_path: str, line: int) -> str | None:
    """Module of the ``from ... import`` statement enclosing *line*, if any.

    A parse-tree fact: the enclosing statement is found however far the
    ``from`` header sits above the diagnostic line — exploded parenthesized
    import lists of any length included, where a fixed look-back window
    would miss the header and silently misclassify.  ``None`` when the line
    lies in no import statement or no parser is available; the caller treats
    that fail-closed.
    """
    parser = _load_parser(file_path)
    if parser is None:
        return None
    try:
        tree = parser.parse(content.encode("utf-8"))
    except Exception:
        return None
    source = content.encode("utf-8")
    src_lines = source.split(b"\n")
    offset = sum(len(ln) + 1 for ln in src_lines[: line - 1])
    if offset >= len(source):
        offset = max(0, len(source) - 1)
    node = _smallest_enclosing_node(tree.root_node, offset, offset)
    while node is not None and node.type != "import_from_statement":
        node = node.parent
    if node is None:
        return None
    module = node.child_by_field_name("module_name")
    if module is None:
        return None
    return source[module.start_byte : module.end_byte].decode("utf-8", "replace")


def _py_unused_variable_name(message: str) -> str | None:
    m = _PY_UNUSED_VARIABLE.match(message)
    if m is None:
        return None
    return m.group(1) or m.group(2)


def _py_collect_pattern_identifiers(
    node: object, source: bytes, out: set[tuple[int, str]]
) -> None:
    node_type = getattr(node, "type", "")
    if node_type == "identifier":
        line = node.start_point[0] + 1
        name = source[node.start_byte : node.end_byte].decode("utf-8", "replace")
        out.add((line, name))
        return
    if node_type not in _PY_UNPACK_DESCEND_TYPES:
        return
    for child in getattr(node, "named_children", ()):
        _py_collect_pattern_identifiers(child, source, out)


def _py_parse_binding_targets(
    content: str, file_path: str
) -> tuple[tuple[frozenset[tuple[int, str]], ...], frozenset[tuple[int, str]]]:
    parser = _load_parser(file_path)
    if parser is None:
        return (), frozenset()
    source = content.encode("utf-8")
    try:
        tree = parser.parse(source)
    except Exception:
        return (), frozenset()

    unpack_targets: list[frozenset[tuple[int, str]]] = []
    single_targets: set[tuple[int, str]] = set()
    stack = [tree.root_node]
    while stack:
        node = stack.pop()
        target = None
        if node.type in ("assignment", "for_statement", "for_in_clause"):
            target = node.child_by_field_name("left")
        elif node.type == "as_pattern":
            alias = node.child_by_field_name("alias")
            if alias is not None and alias.named_children:
                target = alias.named_children[0]
        if target is not None:
            while target.type in ("parenthesized_pattern", "parenthesized_expression"):
                if len(target.named_children) != 1:
                    break
                target = target.named_children[0]
            if target.type in _PY_SEQUENCE_TARGET_TYPES:
                bindings: set[tuple[int, str]] = set()
                _py_collect_pattern_identifiers(target, source, bindings)
                if len(bindings) >= 2:
                    unpack_targets.append(frozenset(bindings))
                elif len(bindings) == 1:
                    single_targets.update(bindings)
            else:
                bindings = set()
                _py_collect_pattern_identifiers(target, source, bindings)
                single_targets.update(bindings)
        stack.extend(node.named_children)
    return tuple(unpack_targets), frozenset(single_targets)


def _py_unpacking_has_accessed_sibling(ctx: ClassifyContext, d: Diag) -> bool:
    """Whether *d* names a positional slot of a sequence unpack with an accessed sibling."""
    name = _py_unused_variable_name(d.message)
    if name is None:
        return False
    unpack_targets, single_targets = ctx.py_binding_targets
    target_pos = (d.line, name)
    if target_pos in single_targets:
        return False
    matching = [target for target in unpack_targets if target_pos in target]
    if not matching:
        return False
    unused_positions: set[tuple[int, str]] = {target_pos}
    for diag in ctx.post_diags:
        if diag.kind == "reportUnusedVariable":
            diag_name = _py_unused_variable_name(diag.message)
            if diag_name is not None:
                unused_positions.add((diag.line, diag_name))
    return all(
        any(
            not sib_name.startswith("_")
            and (sib_line, sib_name) not in unused_positions
            for sib_line, sib_name in bindings
        )
        for bindings in matching
    )


def _py_classify(d: Diag, ctx: ClassifyContext) -> str:
    """An unbound name is a file-scope fact and always counts; members and
    overload-mismatch callees are judged by the tree rule on the referenced
    name; module-level verdicts follow whether the module is in the project."""
    msg = d.message
    if d.kind == "reportUnusedVariable":
        # A positional slot in a sequence-unpacking target whose sibling
        # binding is accessed is part of a consumed destructuring binding;
        # a binding where no bound variable is accessed is a violation.
        if _py_unpacking_has_accessed_sibling(ctx, d):
            return "in_tree"
        return "violation"
    if d.kind == "reportUndefinedVariable":
        return "violation"
    if d.kind == "reportMissingImports":
        m = _PY_IMPORT_MODULE.match(msg)
        if m and not _py_top_level_internal(ctx.root, m.group(1)):
            return "external"
        return "violation"  # an internal module, or an unreadable argument
    if d.kind == "reportAttributeAccessIssue":
        m = _PY_MODULE_ATTR.match(msg)
        if m:
            if not _py_top_level_internal(ctx.root, m.group(2)):
                return "external"
            return _py_tree_rule(ctx, m.group(1))
        m = _PY_UNKNOWN_IMPORT.match(msg)
        if m:
            module = _py_from_import_module(ctx.content, ctx.file_path, d.line)
            if module is not None and not _py_top_level_internal(ctx.root, module):
                return "external"
            return "violation"
        m = _PY_CLASS_ATTR.match(msg)
        if m:
            return _py_tree_rule(ctx, m.group(1))
        return "violation"
    if d.kind == "reportCallIssue":
        m = _PY_OVERLOAD_CALLEE.match(msg)
        if m:
            return _py_tree_rule(ctx, m.group(1))
        return "violation"
    return "violation"


# ---------------------------------------------------------------------------
# JavaScript / TypeScript (tsc). Codes arrive from the CLI line format
# "file(l,c): error TSxxxx: message". Shapes verified against TypeScript 5.9.
# ---------------------------------------------------------------------------

# Module specifier each module-level code carries. tsc quotes a specifier that
# itself contains quotes twice ('"fs"'), so the captured group is stripped.
_TS_MODULE_OF_CODE = {
    "TS2307": re.compile(r"^Cannot find module '([^']+)'"),
    "TS2305": re.compile(r"^Module '([^']+)' has no exported member"),
    "TS2614": re.compile(r"^Module '([^']+)' has no default import"),
    "TS2724": re.compile(r"^'([^']+)' has no exported member named"),
}
# The member or name each code reports in its message.
_TS_MEMBER_OF_CODE = {
    "TS2305": re.compile(r"has no exported member '([\w$]+)'"),
    "TS2724": re.compile(r"has no exported member named '([\w$]+)'"),
    "TS2304": re.compile(r"^Cannot find name '([\w$]+)'"),
    "TS2552": re.compile(r"^Cannot find name '([\w$]+)'"),
    "TS2339": re.compile(r"^Property '([\w$]+)' does not exist"),
    "TS2551": re.compile(r"^Property '([\w$]+)' does not exist"),
}


def _ts_module_specifier(d: Diag) -> str | None:
    pattern = _TS_MODULE_OF_CODE.get(d.kind)
    if pattern is None:
        return None
    m = pattern.match(d.message)
    return m.group(1).strip('"') if m else None


def _ts_classify(d: Diag, ctx: ClassifyContext) -> str:
    if d.kind not in TS_MODULE_CODES:
        return "violation"
    module = _ts_module_specifier(d)
    if module is None:
        return "violation"
    return "violation" if module.startswith((".", "/")) else "external"


# ---------------------------------------------------------------------------
# Java (javac). Kinds and message fragments are -XDrawDiagnostics keys and
# argument lists, not localized prose.
# ---------------------------------------------------------------------------

_IMPORT_RE = re.compile(r"^\s*import\s+(static\s+)?([\w.]+?)(\.\*)?\s*;", re.M)
_SUBJECT_RE = re.compile(r"^kindname\.(\w+), (\w+),")
_LOCATION_RE = re.compile(r"\(compiler\.misc\.location: kindname\.(\w+), ")
_GENERIC_ARGS = re.compile(r"<[^<>]*>")
_SOURCE_TREES: dict[tuple[str, str], _JavaTree] = {}


def _location(message: str) -> tuple[str, str] | None:
    """``(kind, name)`` of a javac location; the name may carry generic arguments."""
    m = _LOCATION_RE.search(message)
    if not m:
        return None
    depth = 0
    for i in range(m.end(), len(message)):
        c = message[i]
        if c == "<":
            depth += 1
        elif c == ">":
            depth -= 1
        elif c in ",)" and depth == 0:
            return m.group(1), message[m.end() : i]
    return m.group(1), message[m.end() :]


def _erase_generics(name: str) -> str:
    while True:
        stripped = _GENERIC_ARGS.sub("", name)
        if stripped == name:
            return stripped
        name = stripped


class _JavaTree:
    """Index of .java paths in one tree: class files and package dirs."""

    def __init__(self, paths: list[str]) -> None:
        self.by_name: dict[str, list[str]] = {}
        self.dirs: set[str] = set()
        for p in paths:
            if not p.endswith(".java"):
                continue
            self.by_name.setdefault(os.path.basename(p), []).append(p)
            self.dirs.add(os.path.dirname(p))

    def has_class(self, name: str) -> bool:
        """True when *name* or an enclosing dotted prefix maps to a .java file.

        Nested classes (``Outer.Inner``, ``Outer$Inner``) live in the outer file.
        """
        parts = _erase_generics(name).split("$")[0].split(".")
        for i in range(len(parts), 0, -1):
            suffix = "/".join(parts[:i]) + ".java"
            candidates = self.by_name.get(parts[i - 1] + ".java", ())
            if any(p == suffix or p.endswith("/" + suffix) for p in candidates):
                return True
        return False

    def has_package(self, pkg: str) -> bool:
        rel = pkg.replace(".", "/")
        return any(d == rel or d.endswith("/" + rel) for d in self.dirs)


def _source_tree(root: Path, commit: str) -> _JavaTree:
    key = (str(root), commit)
    if key not in _SOURCE_TREES:
        paths = (
            git_paths(root, "ls-tree", "-r", "-z", "--name-only", commit)
            if commit
            else []
        )
        _SOURCE_TREES[key] = _JavaTree(paths)
    return _SOURCE_TREES[key]


def _verdict(in_post: bool, in_source: bool) -> str:
    if in_post:
        return "in_tree"
    return "violation" if in_source else "external"


def _java_classify(d: Diag, ctx: ClassifyContext) -> str:
    """Judge by the upstream source tree vs the edited target tree.

    An entity defined upstream but absent from the target is backport drift; one
    absent from both is not a project entity. A missing member of a class the
    target does have always counts.
    """
    post = ctx.java_post_tree
    source = _source_tree(ctx.root, ctx.source_commit)

    if d.kind == "compiler.err.doesnt.exist":
        pkg = d.message.strip()
        if post.has_package(pkg):
            return "in_tree"
        if source.has_package(pkg):
            return "violation"
        imports = _IMPORT_RE.findall(ctx.content)
        for static, target, wildcard in imports:
            if not wildcard and target.rsplit(".", 1)[-1] == pkg:
                owner = target.rsplit(".", 1)[0] if static else target
                return _verdict(post.has_class(owner), source.has_class(owner))
        if post.has_class(pkg) or source.has_class(pkg):
            return "violation"
        return "external"
    if not d.kind.startswith("compiler.err.cant.resolve"):
        return "violation"

    subj = _SUBJECT_RE.match(d.message)
    if not subj:
        return "violation"
    kind, name = subj.groups()
    loc = _location(d.message)
    if kind == "class" and loc and loc[0] == "package":
        fqcn = f"{loc[1]}.{name}"
        return _verdict(post.has_class(fqcn), source.has_class(fqcn))

    own_pkg_m = PACKAGE_RE.search(ctx.content)
    own_pkg = own_pkg_m.group(1) if own_pkg_m else ""
    imports = _IMPORT_RE.findall(ctx.content)
    for static, target, wildcard in imports:
        if wildcard:
            continue
        if target.rsplit(".", 1)[-1] == name:
            owner = target.rsplit(".", 1)[0] if static else target
            return _verdict(post.has_class(owner), source.has_class(owner))
    wild_owners = [target for _s, target, wildcard in imports if wildcard]
    if kind == "class":
        candidates = [f"{own_pkg}.{name}"] if own_pkg else []
        candidates += [f"{w}.{name}" for w in wild_owners]
        if any(post.has_class(c) for c in candidates):
            return "in_tree"
        if any(source.has_class(c) for c in candidates):
            return "violation"
    # an unresolvable wildcard owner makes an unqualified reference unattributable
    if any(not post.has_class(w) and not post.has_package(w) for w in wild_owners):
        return "external"
    if loc and loc[0] == "class" and not post.has_class(loc[1]):
        return "violation" if source.has_class(loc[1]) else "external"
    return "violation"


def _c_linux_kernel_classify(d: Diag, ctx: ClassifyContext) -> str:
    """A kernel TU with ``-nostdinc`` resolves the whole tree through Kbuild's
    include roots: there is no external universe, so every existence-class
    diagnostic names something this tree must provide — always a violation.
    Cross-file definitions are declarations in included headers, visible to
    the TU; patch-defined names are exempted before classify runs."""
    return "violation"


_CLASSIFIERS = {
    "python": _py_classify,
    "javascript": _ts_classify,
    "java": _java_classify,
    "c_linux_kernel": _c_linux_kernel_classify,
}
# Every registry-declared backend must have a classifier.
if set(_CLASSIFIERS) != existence_backends():
    raise ValueError(
        "existence backends declared by the language registry "
        f"({sorted(existence_backends())}) do not match the classifiers "
        f"({sorted(_CLASSIFIERS)})"
    )


def classify(backend_id: str, d: Diag, ctx: ClassifyContext) -> str:
    return _CLASSIFIERS[backend_id](d, ctx)


# ---------------------------------------------------------------------------
# Names and categories. Category labels are the check's public vocabulary: the
# repair context (context_builder.classify_reason) consumes exactly these.
# ---------------------------------------------------------------------------

_PY_CATEGORY = {
    "reportMissingImports": "missing_module",
    "reportUndefinedVariable": "undefined_name",
    "reportCallIssue": "call_mismatch",
    "reportUnusedVariable": "unused_binding",
}
_TS_CATEGORY = {
    "TS2307": "missing_module",
    "TS2305": "unknown_import",
    "TS2614": "unknown_import",
    "TS2724": "unknown_import",
    "TS2304": "undefined_name",
    "TS2552": "undefined_name",
    "TS2339": "no_member",
    "TS2551": "no_member",
}
# Kinds whose message names the unresolved entity itself (a module specifier)
# rather than a member of it.
_MODULE_KINDS = frozenset(
    {"reportMissingImports", "TS2307", "compiler.err.doesnt.exist"}
)
_QUOTED_DOUBLE = re.compile(r'"(\w+)"')

EXISTENCE_CATEGORIES = frozenset(
    {
        "missing_module",
        "unknown_import",
        "undefined_name",
        "no_member",
        "call_mismatch",
        "inaccessible",
        "undefined_symbol",
        "unused_binding",
        "duplicate_definition",
    }
)
MISSING_INCLUDE_CATEGORIES = frozenset({"missing_module", "unknown_import"})
INCOMPATIBLE_TYPE_CATEGORIES = frozenset({"call_mismatch"})
UNUSED_BINDING_CATEGORIES = frozenset({"unused_binding"})


# Kinds whose message carries the unresolved entity in single quotes
# ('flask.h', 'foo', 'struct s').
_C_NAME_KINDS = frozenset(
    {"1075", "4839", "4840", "5061", "4865", "3811", "3813", "3383"}
)
_C_QUOTED_SINGLE = re.compile(r"'([\w./]+)'")


def subject_name(backend_id: str, d: Diag) -> str | None:
    """The identifier a diagnostic is about, for the patch-defined allowlist."""
    if backend_id == "c_linux_kernel":
        if d.kind not in _C_NAME_KINDS:
            return None
        m = _C_QUOTED_SINGLE.search(d.message)
        return m.group(1) if m else None
    if backend_id == "python":
        if d.kind in ("reportUndefinedVariable", "reportAttributeAccessIssue"):
            m = _QUOTED_DOUBLE.search(d.message)
            return m.group(1) if m else None
        return None
    if backend_id == "javascript":
        pattern = _TS_MEMBER_OF_CODE.get(d.kind)
        if pattern is None:
            return None
        m = pattern.search(d.message)
        return m.group(1) if m else None
    if backend_id == "java" and d.kind.startswith("compiler.err.already.defined"):
        return None
    m = _SUBJECT_RE.match(d.message)
    return m.group(2) if m else None


def names_entity(backend_id: str, d: Diag) -> bool:
    """Whether the message identifies the unresolved entity (identifier or module)."""
    return d.kind in _MODULE_KINDS or subject_name(backend_id, d) is not None


def category(backend_id: str, d: Diag) -> str:
    """A language-neutral label for the violation kind shown to repair agents."""
    if backend_id == "c_linux_kernel":
        return C_RULE_CATEGORY.get(
            d.kind, C_ERROR_CATEGORY.get(d.kind, "undefined_symbol")
        )
    if backend_id == "python":
        if d.kind == "reportAttributeAccessIssue":
            return (
                "unknown_import" if _PY_UNKNOWN_IMPORT.match(d.message) else "no_member"
            )
        return _PY_CATEGORY.get(d.kind, "no_member")
    if backend_id == "javascript":
        return _TS_CATEGORY.get(d.kind, "call_mismatch")
    if d.kind.startswith("compiler.err.already.defined"):
        return "duplicate_definition"
    if d.kind == "compiler.err.doesnt.exist":
        return "missing_module"
    if d.kind.startswith("compiler.err.cant.apply"):
        return "call_mismatch"
    if d.kind.startswith(
        ("compiler.err.not.def", "compiler.err.override.weaker.access")
    ):
        return "inaccessible"
    if d.kind.startswith(
        ("compiler.err.override", "compiler.err.does.not.override.abstract")
    ):
        return "call_mismatch"
    return "undefined_symbol"


__all__ = [
    "EXISTENCE_CATEGORIES",
    "INCOMPATIBLE_TYPE_CATEGORIES",
    "MISSING_INCLUDE_CATEGORIES",
    "UNUSED_BINDING_CATEGORIES",
    "ClassifyContext",
    "category",
    "classify",
    "names_entity",
    "subject_name",
]
