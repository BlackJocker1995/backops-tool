"""Per-language fact registry: one profile per language, registered once.

Every language-specific table the pipeline consumes lives here (extraction
node tables, keywords, existence-frontend mapping, comment syntax); no
other module keeps a per-language table keyed by extension or language name.
Adding a language = adding one profile.  Registration is validated at
import: a profile with a parser must carry every extraction table (a
missing one would be a silent absence), extensions are disjoint, ``family``
must name a registered profile, and the existence layer cross-checks its
runners and classifiers against the declared frontends.

Node-type names are grammar facts, verified against the tree-sitter
grammars; keyword lists come from the language references.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path

_COMMENT_STYLES = frozenset({"hash", "c_style"})
_SYNTAX_BACKENDS = frozenset({"tree_sitter", "existence_backend"})
_PATCH_POSTPROCESSORS = frozenset({"checkpatch"})
_REQUIRED_KERNEL_TREE_FILES = (
    "Makefile",
    "Kconfig",
    "Kbuild",
    "scripts/Makefile.build",
    "scripts/Kbuild.include",
    "init/main.c",
    "include/linux/kernel.h",
)


def is_linux_kernel_tree(root: Path) -> bool:
    """Return whether *root* has Linux kernel source/build structure."""
    return all((root / rel).is_file() for rel in _REQUIRED_KERNEL_TREE_FILES)


@dataclass(frozen=True)
class LanguageProfile:
    """Every language-specific fact one pipeline language carries.

    ``family`` is the language id whose tables this profile shares (``tsx``
    parses with its own entry point but shares ``typescript``'s node shapes;
    ``c_linux`` shares ``c``'s tree-sitter tables while selecting the Linux
    kernel toolchain).  ``scheme`` separates profiles that share extensions
    across distinct project environments (e.g. generic ``c`` vs ``c_linux``).
    ``existence_backend`` names the available checker backend, not necessarily
    a language: ``c`` has ``None`` while ``c_linux`` uses ``c_linux_kernel``.
    """

    name: str
    family: str
    extensions: tuple[str, ...]
    parser_module: str | None  # None = no parser (declared absence)
    parser_factory: str  # factory inside parser_module

    # --- tree-sitter extraction layer (execution.definition_extraction) ---
    top_level_def_nodes: frozenset[str]  # module-scope definitions
    named_defs: Mapping[str, str]  # definition node -> name field
    binding_sites: Mapping[str, str]  # binding node -> pattern field ("" = node itself)
    import_nodes: frozenset[str]
    local_scope_nodes: frozenset[str]  # ancestors making a binding function-local
    ref_leaf_types: frozenset[str]  # leaf nodes counting as identifier references

    # --- defined-name layer (execution.signatures.defined_names) ---
    signature_def_nodes: frozenset[str]  # any-depth definitions for defined_names
    keywords: frozenset[str]  # the language's reserved words (reference lists)

    # --- existence frontend layer (execution.existence) ---
    existence_backend: str | None

    # --- text layer (match_normalization, span_matching) ---
    comment_style: str  # "hash" (# line comments) | "c_style" (// and /* */)
    block_opener_suffixes: frozenset[str]  # line suffixes opening an indented block

    # --- scheme-level behavior (syntax verdict, patch post-processing) ---
    syntax_backend: str = "tree_sitter"  # "tree_sitter" | "existence_backend"
    patch_postprocessor: str | None = None
    scheme: str = "default"


# Keyword lists (language references).

_PY_KEYWORDS = frozenset(
    """
    False None True and as assert async await break class continue def del
    elif else except finally for from global if import in is lambda
    nonlocal not or pass raise return try while with yield
    """.split()
)
_JS_KEYWORDS = frozenset(
    """
    break case catch class const continue debugger default delete do else
    export extends finally for function if import in instanceof let new
    return super switch this throw try typeof var void while with yield
    """.split()
)
_JAVA_KEYWORDS = frozenset(
    """
    abstract assert boolean break byte case catch char class const
    continue default do double else enum extends final finally float for
    goto if implements import instanceof int interface long native new
    package private protected public return short static strictfp super
    switch synchronized this throw throws transient try void volatile
    while
    """.split()
)

# Node-shape tables shared by the js/ts profiles.

_JS_NAMED_DEFS: dict[str, str] = {
    "function_declaration": "name",
    "generator_function_declaration": "name",
    "class_declaration": "name",
    "method_definition": "name",
    "field_definition": "property",
}
_TS_NAMED_DEFS: dict[str, str] = {
    **_JS_NAMED_DEFS,
    "abstract_class_declaration": "name",
    "interface_declaration": "name",
    "type_alias_declaration": "name",
    "enum_declaration": "name",
    "enum_assignment": "name",
    "public_field_definition": "name",
    "method_signature": "name",
    "abstract_method_signature": "name",
    "property_signature": "name",
}

_JS_BINDING_SITES: dict[str, str] = {
    "formal_parameters": "",
    "variable_declarator": "",
    "arrow_function": "parameter",
    "catch_clause": "parameter",
    "for_in_statement": "left",
    "pair_pattern": "key",
}


# Profiles.

_PYTHON = LanguageProfile(
    name="python",
    family="python",
    extensions=(".py",),
    parser_module="tree_sitter_python",
    parser_factory="language",
    top_level_def_nodes=frozenset({"function_definition", "class_definition"}),
    named_defs={"function_definition": "name", "class_definition": "name"},
    binding_sites={
        "parameters": "",
        "lambda_parameters": "",
        "assignment": "left",
        "for_statement": "left",
        "for_in_clause": "left",
        "keyword_argument": "name",
        "named_expression": "name",
        "as_pattern": "alias",
    },
    import_nodes=frozenset(
        {"import_statement", "import_from_statement", "future_import_statement"}
    ),
    local_scope_nodes=frozenset({"function_definition", "lambda"}),
    ref_leaf_types=frozenset({"identifier"}),
    signature_def_nodes=frozenset(
        {
            "function_definition",
            "class_definition",
            "assignment",
            "augmented_assignment",
        }
    ),
    keywords=_PY_KEYWORDS,
    existence_backend="python",
    comment_style="hash",
    block_opener_suffixes=frozenset({":"}),
)

_JAVASCRIPT = LanguageProfile(
    name="javascript",
    family="javascript",
    extensions=(".js", ".jsx", ".mjs", ".cjs"),
    parser_module="tree_sitter_javascript",
    parser_factory="language",
    top_level_def_nodes=frozenset(
        {
            "function_declaration",
            "class_declaration",
            "lexical_declaration",
            "variable_declaration",
        }
    ),
    named_defs=_JS_NAMED_DEFS,
    binding_sites=_JS_BINDING_SITES,
    import_nodes=frozenset({"import_statement"}),
    local_scope_nodes=frozenset({"statement_block", "class_static_block"}),
    ref_leaf_types=frozenset(
        {
            "identifier",
            "property_identifier",
            "private_property_identifier",
            "shorthand_property_identifier",
        }
    ),
    signature_def_nodes=frozenset(
        {
            "function_declaration",
            "class_declaration",
            "method_definition",
            "variable_declarator",
        }
    ),
    keywords=_JS_KEYWORDS,
    existence_backend="javascript",
    comment_style="c_style",
    block_opener_suffixes=frozenset(),
)

_TYPESCRIPT = LanguageProfile(
    name="typescript",
    family="typescript",
    extensions=(".ts", ".mts", ".cts"),
    parser_module="tree_sitter_typescript",
    parser_factory="language_typescript",
    top_level_def_nodes=frozenset(
        {
            "function_declaration",
            "class_declaration",
            "lexical_declaration",
            "variable_declaration",
            "type_alias_declaration",
            "interface_declaration",
            "enum_declaration",
        }
    ),
    named_defs=_TS_NAMED_DEFS,
    binding_sites=_JS_BINDING_SITES,
    import_nodes=frozenset({"import_statement"}),
    local_scope_nodes=frozenset({"statement_block", "class_static_block"}),
    ref_leaf_types=frozenset(
        {
            "identifier",
            "type_identifier",
            "property_identifier",
            "private_property_identifier",
            "shorthand_property_identifier",
        }
    ),
    signature_def_nodes=frozenset(
        {
            "function_declaration",
            "class_declaration",
            "method_definition",
            "variable_declarator",
            "interface_declaration",
            "type_alias_declaration",
            "enum_declaration",
            "abstract_class_declaration",
        }
    ),
    keywords=_JS_KEYWORDS,
    existence_backend="javascript",
    comment_style="c_style",
    block_opener_suffixes=frozenset(),
)

# tsx shares typescript's node shapes through its own parser entry point.
_TSX = replace(
    _TYPESCRIPT,
    name="tsx",
    extensions=(".tsx",),
    parser_factory="language_tsx",
)

_JAVA = LanguageProfile(
    name="java",
    family="java",
    extensions=(".java",),
    parser_module="tree_sitter_java",
    parser_factory="language",
    top_level_def_nodes=frozenset(
        {
            "class_declaration",
            "interface_declaration",
            "enum_declaration",
            "record_declaration",
            "annotation_type_declaration",
        }
    ),
    named_defs={
        "class_declaration": "name",
        "interface_declaration": "name",
        "enum_declaration": "name",
        "record_declaration": "name",
        "annotation_type_declaration": "name",
        "annotation_type_element_declaration": "name",
        "method_declaration": "name",
        "enum_constant": "name",
    },
    binding_sites={
        "formal_parameters": "",
        "catch_formal_parameter": "",
        "variable_declarator": "",
        "inferred_parameters": "",
        "enhanced_for_statement": "name",
        "resource": "name",
        "lambda_expression": "parameters",
    },
    import_nodes=frozenset({"import_declaration", "package_declaration"}),
    # Java bindings never scope through an ancestor node; empty is correct.
    local_scope_nodes=frozenset(),
    ref_leaf_types=frozenset({"identifier", "type_identifier"}),
    signature_def_nodes=frozenset(
        {
            "method_declaration",
            "class_declaration",
            "interface_declaration",
            "enum_declaration",
            "record_declaration",
            "field_declaration",
            "constructor_declaration",
        }
    ),
    keywords=_JAVA_KEYWORDS,
    existence_backend="java",
    comment_style="c_style",
    block_opener_suffixes=frozenset(),
)

_C_KEYWORDS = frozenset(
    """
    auto break case char const continue default do double else enum extern
    float for goto if inline int long register restrict return short signed
    sizeof static struct switch typedef union unsigned void volatile while
    _Bool _Complex _Imaginary
    """.split()
)

# Generic C uses Tree-sitter syntax checking and has no existence backend
# or patch postprocessor. Linux Kernel C (``c_linux``) shares C's Tree-sitter
# grammar and extraction tables (``family="c"``), while wiring the
# ``c_linux_kernel`` Kbuild/Clang backend, Clang syntax diagnostics, and
# ``checkpatch`` post-processing.
_C = LanguageProfile(
    name="c",
    family="c",
    extensions=(".c", ".h"),
    parser_module="tree_sitter_c",
    parser_factory="language",
    top_level_def_nodes=frozenset(
        {
            "function_definition",
            "declaration",
            "type_definition",
            "preproc_def",
            "preproc_function_def",
        }
    ),
    named_defs={
        "function_definition": "declarator",
        "type_definition": "declarator",
        "struct_specifier": "name",
        "enum_specifier": "name",
        "union_specifier": "name",
        "enumerator": "name",
        "field_declaration": "declarator",
        "preproc_def": "name",
        "preproc_function_def": "name",
    },
    binding_sites={
        "parameter_declaration": "declarator",
        "declaration": "declarator",
    },
    import_nodes=frozenset({"preproc_include"}),
    local_scope_nodes=frozenset({"compound_statement", "for_statement"}),
    ref_leaf_types=frozenset({"identifier", "type_identifier", "field_identifier"}),
    signature_def_nodes=frozenset(
        {
            "function_definition",
            "declaration",
            "type_definition",
            "struct_specifier",
            "enum_specifier",
            "union_specifier",
            "enumerator",
            "field_declaration",
            "preproc_def",
            "preproc_function_def",
        }
    ),
    keywords=_C_KEYWORDS,
    existence_backend=None,
    comment_style="c_style",
    block_opener_suffixes=frozenset(),
    syntax_backend="tree_sitter",
    patch_postprocessor=None,
    scheme="default",
)

_C_LINUX = replace(
    _C,
    name="c_linux",
    existence_backend="c_linux_kernel",
    syntax_backend="existence_backend",
    patch_postprocessor="checkpatch",
    scheme="linux_kernel",
)

PROFILES: dict[str, LanguageProfile] = {
    profile.name: profile
    for profile in (
        _PYTHON,
        _JAVASCRIPT,
        _TYPESCRIPT,
        _TSX,
        _JAVA,
        _C,
        _C_LINUX,
    )
}

_BY_EXTENSION: dict[str, LanguageProfile] = {
    ext: profile
    for profile in PROFILES.values()
    if profile.scheme == "default"
    for ext in profile.extensions
}

# Fields that must be non-empty for any profile with a parser; a missing one
# would make that consumer layer a silent absence.
_REQUIRED_WITH_PARSER = (
    "top_level_def_nodes",
    "named_defs",
    "binding_sites",
    "import_nodes",
    "ref_leaf_types",
    "signature_def_nodes",
    "keywords",
)


def _validate_registry() -> None:
    claimed: dict[tuple[str, str], str] = {}
    for profile in PROFILES.values():
        for ext in profile.extensions:
            key = (profile.scheme, ext)
            if key in claimed:
                raise ValueError(
                    f"extension {ext!r} is claimed by both language "
                    f"{claimed[key]!r} and {profile.name!r}"
                )
            claimed[key] = profile.name
        if profile.family not in PROFILES:
            raise ValueError(
                f"language {profile.name!r}: family {profile.family!r} "
                "is not a registered language"
            )
        if profile.comment_style not in _COMMENT_STYLES:
            raise ValueError(
                f"language {profile.name!r}: unknown comment style "
                f"{profile.comment_style!r}"
            )
        if profile.syntax_backend not in _SYNTAX_BACKENDS:
            raise ValueError(
                f"language {profile.name!r}: unknown syntax backend "
                f"{profile.syntax_backend!r}"
            )
        if (
            profile.syntax_backend == "existence_backend"
            and profile.existence_backend is None
        ):
            raise ValueError(
                f"language {profile.name!r}: syntax_backend='existence_backend' "
                "requires an existence_backend"
            )
        if (
            profile.patch_postprocessor is not None
            and profile.patch_postprocessor not in _PATCH_POSTPROCESSORS
        ):
            raise ValueError(
                f"language {profile.name!r}: unknown patch postprocessor "
                f"{profile.patch_postprocessor!r}"
            )
        if profile.parser_module is None:
            continue
        missing = [
            field for field in _REQUIRED_WITH_PARSER if not getattr(profile, field)
        ]
        if missing:
            raise ValueError(
                f"language {profile.name!r} declares parser "
                f"{profile.parser_module!r} but carries no {missing[0]}; "
                "that layer would be a silent absence"
            )


_validate_registry()


def profile_for_path(
    file_path: str,
    *,
    ecosystem: str = "",
    project_path: Path | None = None,
) -> LanguageProfile | None:
    """Resolve the active profile for *file_path*.

    Default-scheme extensions are disjoint.  When *file_path* resolves to
    generic ``c``, ``c_linux`` is selected if ``ecosystem == "c_linux"`` or
    ``project_path`` has Linux kernel source/build structure.
    """
    lower = file_path.lower()
    base: LanguageProfile | None = None
    for suffix, profile in _BY_EXTENSION.items():
        if lower.endswith(suffix):
            base = profile
            break
    if base is None:
        return None
    if base.name == "c" and (
        ecosystem == "c_linux"
        or (project_path is not None and is_linux_kernel_tree(Path(project_path)))
    ):
        return PROFILES["c_linux"]
    return base


def existence_backends() -> frozenset[str]:
    """Distinct existence-backend IDs the registry declares."""
    return frozenset(
        profile.existence_backend
        for profile in PROFILES.values()
        if profile.existence_backend is not None
    )


def existence_backend_for_path(
    file_path: str,
    *,
    ecosystem: str = "",
    project_path: Path | None = None,
) -> str | None:
    """Available backend for *file_path*, ``None`` when absent."""
    profile = profile_for_path(
        file_path, ecosystem=ecosystem, project_path=project_path
    )
    return profile.existence_backend if profile else None


def patch_postprocessors_for_paths(
    file_paths: Iterable[str],
    *,
    ecosystem: str = "",
    project_path: Path | None = None,
) -> tuple[str, ...]:
    """Return ordered distinct patch postprocessors active for *file_paths*."""
    selected: list[str] = []
    for file_path in file_paths:
        profile = profile_for_path(
            file_path, ecosystem=ecosystem, project_path=project_path
        )
        if profile is None or profile.patch_postprocessor is None:
            continue
        if profile.patch_postprocessor not in selected:
            selected.append(profile.patch_postprocessor)
    return tuple(selected)


__all__ = [
    "LanguageProfile",
    "PROFILES",
    "existence_backend_for_path",
    "existence_backends",
    "is_linux_kernel_tree",
    "patch_postprocessors_for_paths",
    "profile_for_path",
]
