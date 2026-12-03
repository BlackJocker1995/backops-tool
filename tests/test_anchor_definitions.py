"""Shared definition node selection used by GumTree locate."""

from backops.core.anchor_definitions import _def_node_types


def test_def_node_types_includes_methods_for_java_and_js():
    assert "method_declaration" in _def_node_types("App.java")
    assert "method_definition" in _def_node_types("app.js")
    assert "function_definition" in _def_node_types("app.py")
