"""C language profile: tree-sitter extraction on kernel-style sources.

Node/field shapes verified against tree-sitter-c 0.24.2 (declarator chains,
preprocessor nodes, macro-wrapped definitions).  The behaviors asserted here
are the same layers every parsed language carries: definitions, references,
control flow, signatures, differential syntax.
"""

from __future__ import annotations

import pytest

from backops.core.execution.checks import CheckContext, SyntaxCheck
from backops.core.execution.definition_extraction import (
    ts_extract_defined_names,
    ts_extract_definitions,
    ts_extract_referenced_identifiers,
)
from backops.core.execution.signatures import defined_names
from backops.core.execution.existence.introduced import patch_defined_symbols_by_file
from backops.core.languages import PROFILES


KERNEL_STYLE = """\
#include <linux/kernel.h>
#include "local.h"
#define MAX_N 64
#define SQUARE(x) ((x) * (x))
static int counter = 0;
extern int remote_thing;
struct point { int x; int y; };
enum color { RED, GREEN = 2 };
typedef struct { int a; } foo_t;
typedef int (*handler_t)(void *);
int add(int left, int right);
int (*get_handler(int sig))(void *);
static void noop(void) {}
SYSCALL_DEFINE0(getpid)
{
    return 0;
}
int use(void) {
    int local = counter + RED;
    struct point p = { .x = 1, .y = 2 };
    handler_t h = NULL;
    int q = 0, r = 1;
    for (int i = 0; i < MAX_N; i++)
        q += SQUARE(i);
    if (q < 0)
        goto out;
out:
    return local + p.x + q + r;
}
"""


def test_c_profile_is_fully_registered() -> None:
    profile = PROFILES["c"]
    assert profile.parser_module == "tree_sitter_c"
    # _REQUIRED_WITH_PARSER is enforced at import; reaching here with a
    # parser means every extraction table carried.
    assert profile.top_level_def_nodes
    assert profile.named_defs
    assert profile.binding_sites
    assert profile.import_nodes
    assert profile.local_scope_nodes
    assert profile.ref_leaf_types
    assert profile.signature_def_nodes


def test_top_level_definitions() -> None:
    names = {name for _, name in ts_extract_definitions(KERNEL_STYLE, "f.c")}
    assert {"MAX_N", "SQUARE", "counter", "remote_thing"} <= names
    assert {"foo_t", "handler_t", "add", "get_handler", "noop", "use"} <= names
    # The macro-wrapped definition names getpid, not SYSCALL_DEFINE0.
    assert "getpid" in names
    assert "SYSCALL_DEFINE0" not in names


@pytest.mark.parametrize("path", ["src/api.c", "include/api.h"])
def test_top_level_c_declarators_and_preprocessor_branches(path) -> None:
    code = """/* 声明 */
#ifndef API_H
#define API_H
typedef int number_t, *number_ptr;
int first, *second, (*callback)(int argument);
#if FEATURE
int enabled(void) { int local; return 1; }
#elif OTHER
int alternative(void);
#else
#ifdef NESTED
int nested;
#endif
int fallback(void);
#endif
#endif
"""
    expected = {
        "API_H",
        "number_t",
        "number_ptr",
        "first",
        "second",
        "callback",
        "enabled",
        "alternative",
        "nested",
        "fallback",
    }
    assert {name for _, name in ts_extract_definitions(code, path)} == expected
    lines = code.splitlines()
    patch = f"--- /dev/null\n+++ b/{path}\n@@ -0,0 +1,{len(lines)} @@\n" + "".join(
        f"+{line}\n" for line in lines
    )
    assert expected <= frozenset().union(*patch_defined_symbols_by_file(patch).values())


def test_defined_names_include_aggregates_and_macros() -> None:
    names = set(ts_extract_defined_names(KERNEL_STYLE, "f.c"))
    # struct / enum / typedef entities, enum constants, struct fields, macros
    assert {"point", "color", "RED", "GREEN", "foo_t", "handler_t", "MAX_N"} <= names
    assert {"x", "y"} <= names  # struct fields
    # Locals and parameters are bindings, not definitions.
    assert "local" not in names
    assert "q" not in names and "r" not in names and "h" not in names
    assert "left" not in names and "right" not in names
    # i is the for-statement's loop-local declaration.
    assert "i" not in names


def test_references_are_uses() -> None:
    refs = set(ts_extract_referenced_identifiers(KERNEL_STYLE, "f.c"))
    assert {"counter", "RED", "MAX_N", "SQUARE"} <= refs
    assert "use" not in refs  # defining positions are excluded
    assert "add" not in refs


def test_signature_defined_names_file_scope() -> None:
    names = defined_names(
        "f.c", "int q = 0, r = 1;\nstatic int __init f(void) { return 0; }\n"
    )
    assert names == {"q", "r", "f"}


def test_signature_locals_are_not_definitions() -> None:
    body = "int g(void) {\n    int z = 1;\n    enum { L1, L2 } tag;\n    struct s { int f; } inst;\n    for (int i = 0; i < 3; i++)\n        z += i;\n    return z;\n}\n"
    assert defined_names("f.c", body) == {"g"}


def test_syntax_check_flags_broken_edit() -> None:
    base = "int f(void) { return 0; }\n"
    updated = "int f(void) { return 0 }\n"
    ctx = CheckContext(
        file_path="f.c", base_content=base, updated_content=updated, operators=[]
    )
    ((kind, _line, _text),) = SyntaxCheck().violations(ctx)
    assert kind == "syntax_error"


def test_defined_names_handles_deeply_nested_c_ast() -> None:
    branches = "\n".join(f"else if (x == {i}) {{ return {i}; }}" for i in range(1200))
    code = f"int deep_fn(int x) {{\n    if (x == 0) {{ return 0; }}\n    {branches}\n    return -1;\n}}\n"
    assert defined_names("deep.c", code) == {"deep_fn"}
