"""Defined-name extraction using per-language tree-sitter definition tables."""

from __future__ import annotations

from typing import Any

from backops.core.execution.definition_extraction import _has_ancestor, _iter_nodes
from backops.core.execution.tree_sitter_scope import (
    _load_parser,
    declarator_name_nodes,
)
from backops.core.languages import LanguageProfile, profile_for_path


def _profile_for(file_path: str) -> LanguageProfile | None:
    profile = profile_for_path(file_path)
    if profile is None or profile.parser_module is None:
        return None
    return profile


def _def_name(node, source: bytes) -> str | None:
    """The name a definition node introduces, or ``None`` when it introduces none."""
    name_node = node.child_by_field_name("name")
    if name_node is not None:
        return source[name_node.start_byte : name_node.end_byte].decode(
            "utf-8", "replace"
        )
    for child in node.children:
        if child.type in ("identifier", "property_identifier", "type_identifier"):
            return source[child.start_byte : child.end_byte].decode("utf-8", "replace")
    return None


def _is_local_variable_declaration(node, profile: LanguageProfile) -> bool:
    """True when *node* declares or assigns a function-local variable."""
    if node.type in (
        "assignment",
        "augmented_assignment",
        "variable_declarator",
        # C grammar: a declaration, its enumerators, struct fields and the
        # struct/enum/union tags it declares inside a function body bind
        # locals (``local_scope_nodes`` guards the ancestor check; Java
        # field_declaration never scopes through one).
        "declaration",
        "enumerator",
        "field_declaration",
        "struct_specifier",
        "enum_specifier",
        "union_specifier",
    ):
        if profile.local_scope_nodes and _has_ancestor(node, profile.local_scope_nodes):
            return True
        if node.parent is not None and node.parent.type == "local_variable_declaration":
            return True
    return False


def defined_names(
    file_path: str, content: str, tree: Any | None = None
) -> set[str] | None:
    """Every name *content* defines; ``None`` when the language has no parser.

    *tree* may carry a tree already parsed from *content* (shared by the
    check chain); it is parsed here when ``None``.
    """
    profile = _profile_for(file_path)
    if profile is None:
        return None
    if tree is None:
        parser = _load_parser(file_path)
        if parser is None:
            return None
        tree = parser.parse(content.encode("utf-8"))
    def_types = profile.signature_def_nodes
    source = content.encode("utf-8")
    names: set[str] = set()
    for node in _iter_nodes(tree.root_node):
        if node.type not in def_types:
            continue
        if _is_local_variable_declaration(node, profile):
            continue
        if node.type == "assignment":
            # Only bare-name targets (``x = 1``) define a name.
            target = node.child_by_field_name("left")
            if target is None or target.type != "identifier":
                continue
        if profile.family == "c":
            # C names entities through declarator chains and repeated
            # declarator fields (``int a, b;``) — one name per chain leaf.
            for leaf in declarator_name_nodes(node):
                names.add(
                    source[leaf.start_byte : leaf.end_byte].decode("utf-8", "replace")
                )
            continue
        name = _def_name(node, source)
        if name:
            names.add(name)
    return names


__all__ = ["defined_names"]
