"""Comment masking: strings and regex literals survive, offsets and line breaks stay aligned."""

from __future__ import annotations

import pytest

from backops.core.execution.span_matching import (
    resolve_exact_bounded_delete_span,
    resolve_exact_bounded_replace_span,
)
from backops.core.execution.match_normalization import mask_comments


def _kept(text: str, language: str) -> str:
    masked = mask_comments(text, language)
    assert len(masked) == len(text)
    assert masked.count("\n") == text.count("\n")
    return " ".join(masked.split())


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            'const url = "http://example.com"; // note',
            'const url = "http://example.com";',
        ),
        ("const s = 'a//b'; /* c */ go();", "const s = 'a//b'; go();"),
        ("const re = /https?:\\/\\//; // gone", "const re = /https?:\\/\\//;"),
        ("/**\n * Doc // inside\n */\nvoid f() {}", "void f() {}"),
    ],
)
def test_c_style_masking_keeps_strings_and_regex_literals(text, expected):
    assert _kept(text, "c_style") == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('url = "http://x#frag"  # gone', 'url = "http://x#frag"'),
        ('doc = """\n# kept\n"""  # gone', 'doc = """ # kept """'),
    ],
)
def test_python_masking_keeps_strings(text, expected):
    assert _kept(text, "hash") == expected


def test_replace_span_tells_apart_lines_that_differ_after_a_slash_slash_in_a_string():
    content = 'a = fetch("http://one");\nb = 1;\na = fetch("http://two");\nc = 2;\n'
    span = resolve_exact_bounded_replace_span(
        content,
        region_start=0,
        region_end=len(content),
        old_code='a = fetch("http://two");',
        file_path="client.ts",
    )
    assert span is not None
    assert content[span[0] : span[1]].startswith('a = fetch("http://two");')
    assert "one" not in content[span[0] : span[1]]


def test_delete_span_absorbs_a_multi_line_javadoc_that_old_code_contains():
    content = (
        "class A {\n"
        "  void keep() {}\n"
        "  /**\n"
        "   * Removed helper.\n"
        "   */\n"
        "  void helper() {}\n"
        "  void other() {}\n"
        "}\n"
    )
    start = content.index("  /**")
    end = content.index("  void other")
    span = resolve_exact_bounded_delete_span(
        content,
        region_start=start,
        region_end=end,
        old_code="  /**\n   * Removed helper.\n   */\n  void helper() {}\n",
        file_path="A.java",
    )
    assert span is not None
    assert (
        content[span[0] : span[1]]
        == "  /**\n   * Removed helper.\n   */\n  void helper() {}\n"
    )
