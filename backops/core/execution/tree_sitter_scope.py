"""Tree-sitter helpers for Backops.

Parsers are loaded from the language registry; when a grammar is
unavailable, helpers return ``None`` so the text-level fallback stays in
charge.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
from functools import lru_cache
from typing import Any

from backops.core.languages import profile_for_path
from tree_sitter import Parser


@lru_cache(maxsize=None)
def _load_parser(file_path: str) -> Parser | None:
    profile = profile_for_path(file_path)
    if profile is None or profile.parser_module is None:
        return None

    # Parser construction (module import, Language/Parser objects) is
    # deterministic per language profile, so the lru_cache also keeps
    # ``None`` results: a language without an importable parser stays
    # without one for the whole process.
    try:
        lang_mod = importlib.import_module(profile.parser_module)
        ts = importlib.import_module("tree_sitter")
        factory = getattr(lang_mod, profile.parser_factory, None)
        if not callable(factory):
            factory = getattr(lang_mod, "language", None)
        if not callable(factory):
            return None
        lang_obj = ts.Language(factory())
        return ts.Parser(lang_obj)
    except Exception:
        return None


_DECLARATOR_NAME_LEAVES = frozenset(
    {"identifier", "type_identifier", "field_identifier"}
)


def declarator_name_nodes(node) -> list:
    """Identifier leaves that name *node*, through C declarator chains.

    C declarations and definitions name their entities through nested
    declarators (``static int (*get_handler(int sig))(void *)`` nests
    function/pointer/parenthesized declarators) and may repeat the
    ``declarator`` field (``int a, b;``, ``typedef ... foo_t, *bar_t;``).
    ``parenthesized_declarator`` wraps its inner declarator without a field
    name.  Returns every naming leaf in document order; for grammars without
    declarators only a plain ``name`` field leaf matches.  Callers slice the
    source text.
    """
    if node is None:
        return []
    names: list = []
    # Parse trees are acyclic; the depth budget only bounds runaway chains.
    # Node objects are transient (id reuse after garbage collection makes an
    # id-based visited set skip live nodes), so no visited set is used.
    stack: list[tuple[Any, int]] = [(node, 0)]
    while stack:
        current, depth = stack.pop()
        if current is None or depth > 32:
            continue
        kind = getattr(current, "type", "")
        if kind in _DECLARATOR_NAME_LEAVES:
            names.append(current)
            continue
        if kind == "parenthesized_declarator":
            stack.extend((child, depth + 1) for child in current.named_children)
            continue
        inner = current.children_by_field_name("declarator")
        if inner:
            stack.extend((child, depth + 1) for child in reversed(inner))
            continue
        name = current.child_by_field_name("name")
        if name is not None and name.type in _DECLARATOR_NAME_LEAVES:
            names.append(name)
    return sorted(names, key=lambda n: n.start_byte)


def _smallest_enclosing_node(node, start_byte: int, end_byte: int):
    if node is None:
        return None

    node_start = getattr(node, "start_byte", -1)
    node_end = getattr(node, "end_byte", -1)
    if node_start > start_byte or node_end < end_byte:
        return None

    for child in getattr(node, "children", []) or []:
        match = _smallest_enclosing_node(child, start_byte, end_byte)
        if match is not None:
            return match
    return node


def _node_excerpt(content: str, node, max_chars: int = 80) -> str:
    source_bytes = content.encode("utf-8")
    start = max(0, min(len(source_bytes), getattr(node, "start_byte", 0)))
    end = max(start, min(len(source_bytes), getattr(node, "end_byte", start)))
    excerpt = source_bytes[start:end].decode("utf-8", errors="replace").strip()
    if not excerpt:
        return ""
    # Collapse to a single line so log output stays readable
    excerpt = " ".join(excerpt.split())
    if len(excerpt) <= max_chars:
        return excerpt
    return f"{excerpt[:max_chars]}..."


@dataclass(frozen=True)
class SyntaxDiagnostic:
    kind: str
    line: int
    column: int
    message: str


def _collect_syntax_nodes(node, is_python: bool):
    """Walk tree and yield (kind, node, custom_msg) without traversing inside ERROR nodes."""
    if node is None:
        return
    node_type = getattr(node, "type", "")
    if node_type == "ERROR":
        yield "parse_error", node, None
        return
    if getattr(node, "is_missing", False):
        yield "missing_node", node, None
        return
    if node_type == "try_statement" and not any(
        getattr(child, "type", "")
        in ("except_clause", "catch_clause", "finally_clause")
        for child in getattr(node, "children", []) or []
    ):
        yield (
            "try_without_handler",
            node,
            "try statement has no except, catch, or finally clause",
        )
    elif (
        is_python
        and node_type == "block"
        and not any(
            getattr(child, "type", "") != "comment"
            for child in getattr(node, "named_children", []) or []
        )
    ):
        yield (
            "empty_python_block",
            node,
            "empty block has no executable statements (expected pass)",
        )
    for child in getattr(node, "children", []) or []:
        yield from _collect_syntax_nodes(child, is_python)


def syntax_diagnostics(
    file_path: str, content: str, tree: Any | None = None
) -> list[SyntaxDiagnostic]:
    """Collect fine-grained syntax diagnostics for *content* using tree-sitter.

    *tree* may carry a tree already parsed from *content* (shared by the
    check chain); it is parsed here when ``None``.
    """
    if not content.strip():
        return []

    profile = profile_for_path(file_path)
    parser = _load_parser(file_path)
    if parser is None:
        name = profile.name if profile is not None else "unknown"
        return [
            SyntaxDiagnostic(
                "parser_unavailable", 1, 1, f"tree-sitter parser unavailable for {name}"
            )
        ]

    if tree is None:
        try:
            tree = parser.parse(content.encode("utf-8"))
        except Exception as exc:
            return [SyntaxDiagnostic("parse_exception", 1, 1, str(exc))]

    root = tree.root_node
    is_python = file_path.endswith((".py", ".pyi"))
    content_lines = content.splitlines()
    diagnostics: list[SyntaxDiagnostic] = []
    seen: set[tuple[str, int]] = set()

    for kind, node, custom_msg in _collect_syntax_nodes(root, is_python):
        start_point = getattr(node, "start_point", (0, 0))
        line = int(start_point[0]) + 1 if isinstance(start_point, tuple) else 1
        col = int(start_point[1]) + 1 if isinstance(start_point, tuple) else 1
        dedup_key = (kind, line)
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        if custom_msg is not None:
            msg = f"SyntaxError at line {line}: {custom_msg}"
        else:
            excerpt = _node_excerpt(content, node)
            if excerpt:
                msg = f"SyntaxError at line {line}: {excerpt}"
            else:
                nearby = " | ".join(
                    ln.strip()
                    for ln in content_lines[max(0, line - 3) : line + 1]
                    if ln.strip()
                )
                if nearby:
                    msg = f"SyntaxError at line {line}: parse error (near: {nearby[:120]})"
                else:
                    msg = f"SyntaxError at line {line}: parse error"

        diagnostics.append(
            SyntaxDiagnostic(kind=kind, line=line, column=col, message=msg)
        )

    return diagnostics


def tree_sitter_syntax_error(file_path: str, content: str) -> str | None:
    """Return parse error details when tree-sitter detects syntax errors."""
    diags = syntax_diagnostics(file_path, content)
    return diags[0].message if diags else None


__all__ = [
    "SyntaxDiagnostic",
    "declarator_name_nodes",
    "syntax_diagnostics",
    "tree_sitter_syntax_error",
]
