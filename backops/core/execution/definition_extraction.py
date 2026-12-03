"""Tree-sitter text helpers, top-level definition extraction and fragment name extraction.

Per-language node tables live in the language registry
(``backops.core.languages``); this module holds the extraction algorithms
that walk a parse tree with those tables.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from backops.core.execution.tree_sitter_scope import _load_parser, declarator_name_nodes
from backops.core.languages import LanguageProfile, profile_for_path


def _ts_parse(code: str, file_path: str) -> tuple[Any, LanguageProfile | None]:
    """Parse *code* using tree-sitter.

    Returns ``(tree, profile)`` or ``(None, None)`` when the language is not
    registered or its parser is unavailable.
    """
    profile = profile_for_path(file_path)
    if profile is None or profile.parser_module is None:
        return None, None
    parser = _load_parser(file_path)
    if parser is None:
        return None, None
    try:
        tree = parser.parse(bytes(code, "utf8"))
    except (OSError, ValueError, TypeError):
        return None, None
    return tree, profile


def _node_text(node: Any, code: str) -> str:
    return code[node.start_byte : node.end_byte]


def ts_extract_definitions(code: str, file_path: str) -> list[tuple[str, str]]:
    """Extract ``(module_path, defined_name)`` pairs using tree-sitter.

    *module_path* is derived from *file_path* (e.g. ``"pkg/mod"`` for
    ``"pkg/mod.py"``).  Only top-level definitions are returned.
    """
    tree, profile = _ts_parse(code, file_path)
    if tree is None or profile is None:
        return []

    def_nodes = profile.top_level_def_nodes
    module_path = (
        file_path.replace("/", ".").rsplit(".", 1)[0] if "." in file_path else file_path
    )

    result_nodes: list[Any] = []
    pending = list(reversed(tree.root_node.children))
    while pending:
        child = pending.pop()
        if profile.family == "c" and child.type in {
            "preproc_if",
            "preproc_ifdef",
            "preproc_elif",
            "preproc_elifdef",
            "preproc_else",
        }:
            # Conditional preprocessing does not introduce a C scope. Collect
            # declarations from every branch without selecting a build config.
            pending.extend(reversed(child.named_children))
            continue
        if profile.family in ("javascript", "typescript") and (
            child.type == "export_statement"
        ):
            result_nodes.extend(child.children)
            continue
        result_nodes.append(child)

    results: list[tuple[str, str]] = []
    source = code.encode("utf-8")
    for child in result_nodes:
        if child.type not in def_nodes:
            continue
        if profile.family == "c":
            for leaf in declarator_name_nodes(child):
                name = source[leaf.start_byte : leaf.end_byte].decode("utf-8")
                results.append((module_path, name))
            continue
        name = _first_identifier(child, code)
        if name:
            results.append((module_path, name))
    return results


def _first_identifier(node: Any, code: str) -> str:
    """Declared name of *node*, recursing through C/C++ declarators and qualified names; ``""`` if none."""
    # Declarator interiors first: a macro-wrapped C definition
    # (``SYSCALL_DEFINE0(getpid) { ... }``) carries the macro name in the
    # type position, so the declarator chain names the entity, not the
    # first identifier-looking child.
    for child in node.children:
        if child.type == "parenthesized_declarator":
            inner = _first_identifier(child, code)
            if inner:
                return inner
            continue
        if child.type in {
            "variable_declarator",
            "function_declarator",
            "pointer_declarator",
            "array_declarator",
            "init_declarator",
        }:
            name = _first_identifier(child, code)
            if name:
                return name
    for child in node.children:
        if child.type == "namespace_identifier":
            # Only treat as the name when directly under namespace_definition;
            # inside qualified_identifier it is the scope, not the leaf.
            if node.type == "namespace_definition":
                return _node_text(child, code)
            continue
        if child.type in {"identifier", "type_identifier"}:
            return _node_text(child, code)
        if child.type in {"qualified_identifier", "scoped_type_identifier"}:
            name = _first_identifier(child, code)
            if name:
                return name
    return ""


# Fragment name extraction for operator dependency ordering.  Separate from
# ``ts_extract_definitions`` (the patch-defined allowlist source): it also
# counts members, class-level fields and import bindings.

# Cross-grammar node-shape tables for pattern / parameter binding (shared by
# the JS and Java grammars; Python binds through its own binding sites).
_NAME_LEAF_TYPES: frozenset[str] = frozenset(
    {
        "identifier",
        "type_identifier",
        "field_identifier",
        "property_identifier",
        "private_property_identifier",
        "shorthand_property_identifier",
        "shorthand_property_identifier_pattern",
    }
)

# Pattern node -> field holding the bound sub-pattern.
_PATTERN_FIELD: dict[str, str] = {
    "pair_pattern": "value",
    "assignment_pattern": "left",
    "object_assignment_pattern": "left",
    "default_parameter": "name",
    "typed_default_parameter": "name",
    "required_parameter": "pattern",
    "optional_parameter": "pattern",
    "formal_parameter": "name",
    "catch_formal_parameter": "name",
    "variable_declarator": "name",
    # C declarator interiors name their entity through the ``declarator``
    # field (grammar-verified); abstract declarators name nothing.
    "pointer_declarator": "declarator",
    "array_declarator": "declarator",
    "function_declarator": "declarator",
    "init_declarator": "declarator",
}
_PATTERN_CONTAINERS: frozenset[str] = frozenset(
    {
        "pattern_list",
        "tuple_pattern",
        "list_pattern",
        "list_splat_pattern",
        "dictionary_splat_pattern",
        "typed_parameter",
        "as_pattern_target",
        "object_pattern",
        "array_pattern",
        "rest_pattern",
        "parameters",
        "lambda_parameters",
        "formal_parameters",
        "inferred_parameters",
    }
)

_JAVA_MEMBER_MODIFIERS: frozenset[str] = frozenset(
    {"public", "protected", "private", "static"}
)

# C definition kinds whose function-body occurrences bind locals, not
# definitions: declarations with their enumerators, struct fields and the
# struct/enum/union tags they declare (tags have block scope in C).
# Grammar-verified node types; guarded by local_scope_nodes.
_C_LOCAL_DEF_NODES = frozenset(
    {
        "declaration",
        "enumerator",
        "field_declaration",
        "struct_specifier",
        "enum_specifier",
        "union_specifier",
    }
)


def _iter_nodes(root: Any, prune: frozenset[str] = frozenset()) -> Iterator[Any]:
    """Pre-order walk of *root* that skips subtrees of *prune* node types."""
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type in prune:
            continue
        yield node
        stack.extend(reversed(node.children))


def _pattern_names(node: Any) -> list[Any]:
    """Name leaves bound by a pattern / parameter node."""
    if node is None:
        return []
    if node.type in _NAME_LEAF_TYPES:
        return [node]
    if node.type == "parenthesized_declarator":
        # The wrapped declarator carries no field name.
        return [leaf for child in node.named_children for leaf in _pattern_names(child)]
    field = _PATTERN_FIELD.get(node.type)
    if field is not None:
        return _pattern_names(node.child_by_field_name(field))
    if node.type in _PATTERN_CONTAINERS:
        return [leaf for child in node.named_children for leaf in _pattern_names(child)]
    return []


def _has_ancestor(node: Any, types: frozenset[str]) -> bool:
    parent = node.parent
    while parent is not None:
        if parent.type in types:
            return True
        parent = parent.parent
    return False


def _import_name_nodes(node: Any, profile: LanguageProfile) -> list[Any]:
    """Names an import statement binds in the importing file."""
    if profile.family == "c":
        # ``#include`` binds no name in the including file.
        return []
    if profile.family == "python":
        names: list[Any] = []
        for child in node.children_by_field_name("name"):
            if child.type == "aliased_import":
                names.append(child.child_by_field_name("alias"))
            elif child.named_children:
                names.append(child.named_children[0])
        return [n for n in names if n is not None]
    if profile.family == "java":
        if node.type != "import_declaration" or any(
            c.type == "asterisk" for c in node.children
        ):
            return []
        for child in node.named_children:
            if child.type == "identifier":
                return [child]
            if child.type == "scoped_identifier":
                return [child.child_by_field_name("name")]
        return []
    names = []
    for sub in _iter_nodes(node):
        if sub.type == "import_clause":
            names.extend(c for c in sub.named_children if c.type == "identifier")
        elif sub.type == "namespace_import":
            names.extend(c for c in sub.named_children if c.type == "identifier")
        elif sub.type == "import_specifier":
            names.append(
                sub.child_by_field_name("alias") or sub.child_by_field_name("name")
            )
    return [n for n in names if n is not None]


def _js_error_method_name(node: Any) -> Any:
    """Name of a bare ``name(params) { ... }`` class-member fragment.

    Outside a class body such a member parses as an ERROR wrapping a call
    followed by a statement block.
    """
    following = node.next_named_sibling
    if following is None or following.type != "statement_block":
        return None
    for child in node.named_children:
        if child.type == "call_expression":
            callee = child.child_by_field_name("function")
            if callee is not None and callee.type == "identifier":
                return callee
            return None
    return None


def _definition_name_nodes(tree: Any, profile: LanguageProfile) -> list[Any]:
    """Name nodes of every definition a fragment introduces."""
    named_defs = profile.named_defs
    import_nodes = profile.import_nodes
    local_scopes = profile.local_scope_nodes
    names: list[Any] = []
    for node in _iter_nodes(tree.root_node):
        kind = node.type
        if kind in import_nodes:
            names.extend(_import_name_nodes(node, profile))
            continue
        if (
            profile.family == "c"
            and kind in _C_LOCAL_DEF_NODES
            and _has_ancestor(node, local_scopes)
        ):
            # A declaration (with its enumerators and struct fields) inside a
            # function body or for-statement binds locals, not definitions.
            continue
        field = named_defs.get(kind)
        if field is not None:
            for name in node.children_by_field_name(field):
                if name.type in _NAME_LEAF_TYPES:
                    names.append(name)
                else:
                    # C names entities through declarator chains; the field
                    # node itself is a function/pointer/parenthesized
                    # declarator, not the identifier leaf.
                    names.extend(
                        leaf
                        for leaf in declarator_name_nodes(name)
                        if leaf.type in _NAME_LEAF_TYPES
                    )
        elif profile.family == "c" and kind == "declaration":
            names.extend(
                leaf
                for leaf in declarator_name_nodes(node)
                if leaf.type in _NAME_LEAF_TYPES
            )
        elif profile.family == "typescript" and kind == "enum_body":
            names.extend(
                c for c in node.named_children if c.type == "property_identifier"
            )
        elif profile.family == "python" and kind == "assignment":
            if not _has_ancestor(node, local_scopes):
                names.extend(_pattern_names(node.child_by_field_name("left")))
        elif profile.family in ("javascript", "typescript") and (
            kind == "variable_declarator"
        ):
            if not _has_ancestor(node, local_scopes):
                names.extend(_pattern_names(node))
        elif profile.family in ("javascript", "typescript") and kind == "ERROR":
            method_name = _js_error_method_name(node)
            if method_name is not None:
                names.append(method_name)
        elif profile.family == "java" and kind in (
            "field_declaration",
            "constant_declaration",
            "local_variable_declaration",
        ):
            if kind == "local_variable_declaration" and not any(
                c.type == "modifiers"
                and any(m.type in _JAVA_MEMBER_MODIFIERS for m in c.children)
                for c in node.children
            ):
                continue
            for declarator in node.children_by_field_name("declarator"):
                names.extend(_pattern_names(declarator))
    return names


def _binding_name_nodes(tree: Any, profile: LanguageProfile) -> list[Any]:
    """Name nodes bound locally (parameters, local variables, loop targets)."""
    sites = profile.binding_sites
    names: list[Any] = []
    for node in _iter_nodes(tree.root_node, profile.import_nodes):
        field = sites.get(node.type)
        if field is None:
            if profile.family in ("javascript", "typescript") and node.type == "ERROR":
                if _js_error_method_name(node) is not None:
                    call = next(
                        c for c in node.named_children if c.type == "call_expression"
                    )
                    arguments = call.child_by_field_name("arguments")
                    if arguments is not None:
                        names.extend(
                            c
                            for c in arguments.named_children
                            if c.type == "identifier"
                        )
            continue
        target = node.children_by_field_name(field) if field else [node]
        for part in target:
            names.extend(_pattern_names(part))
    return names


def _unique_texts(nodes: list[Any], code: str) -> list[str]:
    seen: set[str] = set()
    names: list[str] = []
    for node in sorted(nodes, key=lambda n: n.start_byte):
        name = _node_text(node, code)
        if name and name not in seen:
            seen.add(name)
            names.append(name)
    return names


def ts_extract_defined_names(code: str, file_path: str) -> list[str]:
    """Names a fragment in a profiled language defines.

    Functions, classes, methods, members, module- or class-level variables
    and import bindings; parameters and function-local variables are not
    definitions.  De-duplicated, in source order; ``[]`` for languages
    without a tree-sitter profile.
    """
    tree, profile = _ts_parse(code, file_path)
    if tree is None or profile is None:
        return []
    return _unique_texts(_definition_name_nodes(tree, profile), code)


def ts_extract_referenced_identifiers(code: str, file_path: str) -> list[str]:
    """Identifier names a fragment in a profiled language references.

    Identifier-like leaves (including attribute / property names and type
    identifiers) outside import statements, minus defining and binding
    positions.  Keywords, strings and comments are not identifier nodes.
    Fragments tolerate ERROR nodes.  De-duplicated, in source order; ``[]``
    for languages without a tree-sitter profile.
    """
    tree, profile = _ts_parse(code, file_path)
    if tree is None or profile is None:
        return []
    excluded = {
        node.id
        for node in (
            *_definition_name_nodes(tree, profile),
            *_binding_name_nodes(tree, profile),
        )
    }
    leaf_types = profile.ref_leaf_types
    refs = [
        node
        for node in _iter_nodes(tree.root_node, profile.import_nodes)
        if node.type in leaf_types and node.id not in excluded
    ]
    return _unique_texts(refs, code)
