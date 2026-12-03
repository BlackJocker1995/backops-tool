"""Tests for fragment name extraction and operator dependency ordering."""

from __future__ import annotations

import pytest

from backops.core.execution.definition_extraction import (
    ts_extract_defined_names,
    ts_extract_definitions,
    ts_extract_referenced_identifiers,
)
from backops.core.execution.op_dependencies import (
    build_dependency_order,
    group_by_file,
)
from backops.core.models import SemanticOperator, TextLevel, make_operator


def _op(
    new_code: str = "x",
    file_path: str = "mod.py",
    *,
    op_type: str = "replace",
    old_code: str = "old",
) -> SemanticOperator:
    if op_type == "delete":
        new_code = ""
    if op_type == "insert":
        old_code = ""
    return make_operator(
        op_type,
        file_path=file_path,
        text=TextLevel(
            old_code=old_code, new_code=new_code, pre_context="pre", post_context="post"
        ),
    )


class TestDefinedNames:
    def test_python_definitions(self) -> None:
        code = (
            "import os.path\n"
            "from pkg import helper as h, other\n"
            "LIMIT = 3\n"
            "a, b = 1, 2\n"
            "class Repo(Base):\n"
            "    kind: str = 'git'\n"
            "    def save(self, path, retries=1):\n"
            "        local = path\n"
            "        return local\n"
        )
        assert ts_extract_defined_names(code, "m.py") == [
            "os",
            "h",
            "other",
            "LIMIT",
            "a",
            "b",
            "Repo",
            "kind",
            "save",
        ]

    def test_java_definitions(self) -> None:
        code = (
            "import com.acme.Helper;\n"
            "import java.util.*;\n"
            "public class Cart extends Base {\n"
            "  private int count = 0;\n"
            "  public int total(Order order) { int local = 1; return local; }\n"
            "}\n"
            "enum Color { RED, GREEN }\n"
        )
        assert ts_extract_defined_names(code, "Cart.java") == [
            "Helper",
            "Cart",
            "count",
            "total",
            "Color",
            "RED",
            "GREEN",
        ]

    def test_java_member_fragments(self) -> None:
        assert ts_extract_defined_names(
            "    private static final int LIMIT = 10;\n", "A.java"
        ) == ["LIMIT"]
        assert ts_extract_defined_names("    int r = compute(a);\n", "A.java") == []
        method = "    public int compute(int x) {\n        return x;\n    }\n"
        assert ts_extract_defined_names(method, "A.java") == ["compute"]

    def test_javascript_definitions(self) -> None:
        code = (
            "import D, { a as b2, c } from './m';\n"
            "const X = 1, { y, z: w } = obj;\n"
            "function f(p) { const tmp = 2; return tmp; }\n"
            "class K { m() { return 1; } static s = 2; }\n"
        )
        assert ts_extract_defined_names(code, "m.js") == [
            "D",
            "b2",
            "c",
            "X",
            "y",
            "w",
            "f",
            "K",
            "m",
            "s",
        ]

    def test_javascript_bare_method_fragment(self) -> None:
        assert ts_extract_defined_names(
            "  compute(x) {\n    return x * 2;\n  }\n", "m.js"
        ) == ["compute"]

    def test_typescript_definitions(self) -> None:
        code = (
            "interface Options { verbose: boolean; run(): void }\n"
            "type Id = string;\n"
            "enum Mode { Fast, Slow = 2 }\n"
            "class Runner implements Options { private level: number = 1; run(): void {} }\n"
        )
        assert ts_extract_defined_names(code, "r.ts") == [
            "Options",
            "verbose",
            "run",
            "Id",
            "Mode",
            "Fast",
            "Slow",
            "Runner",
            "level",
        ]
        assert ts_extract_defined_names(
            "export const App = () => null;\n", "App.tsx"
        ) == ["App"]

    def test_unknown_language_has_no_names(self) -> None:
        assert ts_extract_defined_names("def f; end", "f.rb") == []
        assert ts_extract_defined_names("func f() {}", "f.go") == []
        assert ts_extract_referenced_identifiers("func f() { g() }", "f.go") == []

    def test_c_extracts_names(self) -> None:
        assert ts_extract_defined_names("int f(void) { return 0; }", "f.c") == ["f"]
        assert "g" in ts_extract_referenced_identifiers(
            "int f(void) { return g(); }", "f.c"
        )

    def test_allowlist_extractor_unchanged(self) -> None:
        code = "class Foo:\n    def bar(self):\n        pass\nX = 1\n"
        assert [name for _m, name in ts_extract_definitions(code, "m.py")] == ["Foo"]


class TestReferencedIdentifiers:
    def test_python_references(self) -> None:
        code = (
            "def save(self, path, retries=1):\n"
            "    result = store(path, key=token).value\n"
            "    for i in range(retries):\n"
            "        log(f'{i}')\n"
            "    return self.flush()\n"
        )
        assert ts_extract_referenced_identifiers(code, "m.py") == [
            "store",
            "path",
            "token",
            "value",
            "range",
            "retries",
            "log",
            "i",
            "self",
            "flush",
        ]

    def test_java_references_include_types_and_members(self) -> None:
        code = "  public String name(Foo f) { return helper(f.x).y; }\n"
        assert ts_extract_referenced_identifiers(code, "A.java") == [
            "String",
            "Foo",
            "helper",
            "f",
            "x",
            "y",
        ]

    def test_typescript_references_skip_imports_and_bindings(self) -> None:
        code = "import { Opts } from './opts';\nfunction run(opts: Opts, { level }: Cfg) { return opts.verbose; }\n"
        assert ts_extract_referenced_identifiers(code, "r.ts") == [
            "Opts",
            "Cfg",
            "opts",
            "verbose",
        ]

    def test_fragment_with_errors_still_yields_names(self) -> None:
        assert "ready" in ts_extract_referenced_identifiers("    if ready(", "m.py")
        assert ts_extract_referenced_identifiers(
            "  compute(x) {\n    return helper(x);\n  }\n", "m.js"
        ) == [
            "helper",
            "x",
        ]


class TestDefBeforeUse:
    def test_def_before_use_across_languages(self) -> None:
        use_py = _op("    total = compute_total(order)")
        def_py = _op(
            "def compute_total(order):\n    return sum(order.items)", op_type="insert"
        )
        assert build_dependency_order([use_py, def_py]) == [def_py, use_py]

        use_java = _op("        int total = computeTotal(order);", "src/Cart.java")
        def_java = _op(
            "    private int computeTotal(Order order) {\n        return order.sum();\n    }",
            "src/Cart.java",
            op_type="insert",
        )
        assert build_dependency_order([use_java, def_java]) == [def_java, use_java]

        use_js = _op("  return formatDate(value, DATE_FORMAT);", "src/date.js")
        def_js = _op(
            'const DATE_FORMAT = "YYYY-MM-DD";', "src/date.js", op_type="insert"
        )
        assert build_dependency_order([use_js, def_js]) == [def_js, use_js]

        use_ts = _op(
            "function run(opts: Options) {\n  return opts.verbose;\n}", "src/run.ts"
        )
        def_ts = _op(
            "interface Options {\n  verbose: boolean;\n}",
            "src/run.ts",
            op_type="insert",
        )
        assert build_dependency_order([use_ts, def_ts]) == [def_ts, use_ts]

    def test_import_binding_before_use(self) -> None:
        use = _op("    return slugify(title)")
        imp = _op("from text_utils import slugify", op_type="insert")
        assert build_dependency_order([use, imp]) == [imp, use]

    def test_chain_dependency(self) -> None:
        call = _op("result = Report.render(build_rows())")
        rows = _op("def build_rows():\n    return [Row()]", op_type="insert")
        row = _op("class Row:\n    pass", op_type="insert")
        report = _op("class Report:\n    pass", op_type="insert")
        out = build_dependency_order([call, rows, row, report])
        assert out.index(row) < out.index(rows) < out.index(call)
        assert out.index(report) < out.index(call)

    def test_local_variable_is_not_an_export(self) -> None:
        defn = _op("function f() {\n  const tmp = 1;\n  return tmp;\n}", "a.js")
        use = _op("console.log(tmp);", "a.js")
        assert build_dependency_order([use, defn]) == [use, defn]


class TestRemovalChannels:
    def test_delete_of_stale_use_precedes_same_name_redefinition(self) -> None:
        replace = _op("def fetch(url, timeout):\n", old_code="def fetch(url):\n")
        delete = _op(op_type="delete", old_code="    callbacks.append(fetch)")
        assert build_dependency_order([replace, delete]) == [delete, replace]

    def test_rename_chain_untouched(self) -> None:
        r1 = _op("def read():\n    return 0", old_code="def load():\n    return 0")
        stale_use = _op(op_type="delete", old_code="x = read()")
        r2 = _op("def fetch():\n    return 0", old_code="def read():\n    return 0")
        assert build_dependency_order([r1, stale_use, r2]) == [r1, stale_use, r2]

    def test_definition_delete_follows_use_removal(self) -> None:
        del_def = _op(op_type="delete", old_code="MAX_RETRIES = 3")
        use_replace = _op(
            "    attempts = min(count, self.max_retries)",
            old_code="    attempts = min(count, MAX_RETRIES)",
        )
        assert build_dependency_order([del_def, use_replace]) == [use_replace, del_def]

    def test_kept_use_does_not_couple(self) -> None:
        del_def = _op(op_type="delete", old_code="FLAG = 1")
        keeper = _op("y = FLAG", old_code="x = FLAG")
        assert build_dependency_order([del_def, keeper]) == [del_def, keeper]

    def test_java_definition_delete_follows_use_removal(self) -> None:
        del_def = _op(
            "",
            "A.java",
            op_type="delete",
            old_code="    private static final int MAX = 3;",
        )
        use_replace = _op(
            "        return size > capacity;",
            "A.java",
            old_code="        return size > MAX;",
        )
        assert build_dependency_order([del_def, use_replace]) == [use_replace, del_def]


class TestOrderingInvariants:
    def test_cycle_keeps_physical_order(self) -> None:
        a = _op("def func_a():\n    return func_b()")
        b = _op("def func_b():\n    return func_a()")
        assert build_dependency_order([a, b]) == [a, b]

        c = _op("def fc():\n    return fa()")
        fa = _op("def fa():\n    return fb()")
        fb = _op("def fb():\n    return fc()")
        assert build_dependency_order([fa, fb, c]) == [fa, fb, c]

    def test_no_edges_preserves_order(self) -> None:
        ops = [_op("x = 1"), _op("y = 2"), _op("z = 3")]
        assert build_dependency_order(ops) == ops

    def test_cross_file_def_before_use(self) -> None:
        use = _op("total = compute(x)", "a.py")
        defn = _op("def compute(x):\n    return x", "b.py")
        assert build_dependency_order([use, defn]) == [defn, use]

    def test_file_groups_keep_first_appearance_order(self) -> None:
        use_a = _op("v = make_a()", "a.py")
        use_b = _op("w = make_b()", "b.py")
        def_a = _op("def make_a():\n    pass", "a.py")
        def_b = _op("def make_b():\n    pass", "b.py")
        assert build_dependency_order([use_a, use_b, def_a, def_b]) == [
            def_a,
            use_a,
            def_b,
            use_b,
        ]

    def test_unknown_language_keeps_physical_order(self) -> None:
        use = _op("r = compute(a);", "f.go")
        defn = _op("func compute(a int) int { return a }", "f.go")
        assert build_dependency_order([use, defn]) == [use, defn]

    def test_c_definition_before_use(self) -> None:
        use = _op("int r = compute(1);", "f.c")
        defn = _op("int compute(int x) { return x; }", "f.c")
        assert build_dependency_order([use, defn]) == [defn, use]

    def test_empty_and_single(self) -> None:
        op = _op("x = 1")
        assert build_dependency_order([]) == []
        assert build_dependency_order([op]) == [op]

    def test_duplicate_object_raises(self) -> None:
        op = _op("x = 1")
        with pytest.raises(ValueError, match="duplicate object references"):
            build_dependency_order([op, op])


class TestGroupByFile:
    def test_group_by_file_properties(self) -> None:
        assert group_by_file([]) == []
        ops = [_op("x = 1"), _op("y = 2"), _op("z = 3")]
        assert group_by_file(ops) == [ops]

        a1 = _op("x = 1", "a.py")
        b1 = _op("y = 1", "b.py")
        a2 = _op("x = 2", "a.py")
        assert group_by_file([a1, b1, a2]) == [[a1, a2], [b1]]

        use = _op("r = helper()", "a.py")
        other = _op("z = 1", "b.py")
        defn = _op("def helper():\n    pass", "a.py")
        groups = group_by_file(build_dependency_order([use, other, defn]))
        assert groups == [[defn, use], [other]]


class TestCrossFileGroupOrder:
    def test_defining_file_precedes_consuming_file(self) -> None:
        consumer = _op("r = helper()", "uses.py")
        producer = _op("def helper():\n    pass", "defines.py")
        groups = group_by_file(build_dependency_order([consumer, producer]))
        assert groups == [[producer], [consumer]]

    def test_interleaved_files_stay_grouped_and_ordered_by_dependency(self) -> None:
        consumer = _op("r = helper(local())", "uses.py")
        producer = _op("def helper(value):\n    return value", "defines.py")
        local = _op("def local():\n    return 1", "uses.py")
        groups = group_by_file(build_dependency_order([consumer, producer, local]))
        assert groups == [[producer], [local, consumer]]

    def test_unrelated_files_keep_first_appearance_order(self) -> None:
        first = _op("a = compute_a()", "first.py")
        second = _op("b = compute_b()", "second.py")
        groups = group_by_file(build_dependency_order([first, second]))
        assert groups == [[first], [second]]

    def test_consumer_follows_cyclic_definers(self) -> None:
        caller = _op("repo.save(item, from_state='saving')", "caller.py")
        proxy_a = _op(
            "def save(self, item, from_state=None):\n    return super().save(item, from_state=from_state)",
            "proxy_a.py",
        )
        proxy_b = _op(
            "def save(self, item, from_state=None):\n    return super().save(item, from_state=from_state)",
            "proxy_b.py",
        )
        groups = group_by_file(build_dependency_order([caller, proxy_a, proxy_b]))
        assert groups == [[proxy_a], [proxy_b], [caller]]

    def test_cross_file_definition_delete_follows_use_removal(self) -> None:
        del_def = _op(op_type="delete", old_code="MAX_RETRIES = 3", file_path="a.py")
        use_replace = _op(
            "attempts = min(count, self.max_retries)",
            old_code="attempts = min(count, MAX_RETRIES)",
            file_path="b.py",
        )
        groups = group_by_file(build_dependency_order([del_def, use_replace]))
        assert groups == [[use_replace], [del_def]]

    def test_headers_precede_c_sources_preserving_relative_order(self) -> None:
        c1 = _op("void f(int x) {}", "fs/nilfs2/dir.c")
        c2 = _op("void g(int x) {}", "fs/nilfs2/namei.c")
        h1 = _op("void f(int x);", "fs/nilfs2/nilfs.h")
        h2 = _op("void g(int x);", "fs/nilfs2/other.h")
        ordered = build_dependency_order([c1, h1, c2, h2])
        assert ordered == [h1, h2, c1, c2]
        assert group_by_file(ordered) == [[h1], [h2], [c1], [c2]]
