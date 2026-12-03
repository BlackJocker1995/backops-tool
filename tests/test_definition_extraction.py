"""Tests for top-level definition extraction across languages.

Covers ``ts_extract_definitions`` for the languages the pipeline targets
(Python / JS / Java) — the same families the existence checkers cover.
"""

from __future__ import annotations

from backops.core.execution.definition_extraction import ts_extract_definitions


class TestExtractDefinitions:
    def test_python_function_and_class(self):
        code = "def foo():\n    pass\n\nclass Bar:\n    pass\n"
        defs = ts_extract_definitions(code, "pkg/mod.py")
        assert ("pkg.mod", "foo") in defs
        assert ("pkg.mod", "Bar") in defs

    def test_javascript_function_and_variable(self):
        code = "function f() {}\nlet x = 1;\n"
        defs = ts_extract_definitions(code, "test.js")
        names = {name for _, name in defs}
        assert "f" in names
        assert "x" in names

    def test_java_class(self):
        code = "public class Main { }\n"
        defs = ts_extract_definitions(code, "Main.java")
        assert ("Main", "Main") in defs
