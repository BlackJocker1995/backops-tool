"""Executor dispatch across replace/insert/delete, asserted on produced content."""

from __future__ import annotations

import pytest

from backops.core.execution.context_resolver import ContextResolver
from backops.core.execution.applier import Applier
from backops.core.execution.executor import Executor
from backops.core.execution.gumtree_locate import AnchorResolution
from backops.core.execution.match_normalization import rebase_to_indent
from backops.core.models import SemanticOperator, TextLevel, make_operator
from backops.core.operator_extraction.operator_builder import build_operators


def _make_operator(
    op_type: str = "replace",
    file_path: str = "test.py",
    old_code: str = "old",
    new_code: str = "new",
    pre_context: str = "pre",
    post_context: str = "post",
    **extra: object,
) -> SemanticOperator:
    return make_operator(
        op_type,
        file_path=file_path,
        text=TextLevel(
            old_code=old_code,
            new_code=new_code,
            pre_context=pre_context,
            post_context=post_context,
        ),
        **extra,
    )


def _executor() -> Executor:
    return Executor(project_path=None)


def _applier() -> Applier:
    return Applier(ContextResolver())


class TestPayloadValidation:
    def test_operator_validation_rules(self):
        cases = [
            (
                "delete",
                {"old_code": "old", "new_code": "forbidden"},
                "delete.*new_code",
            ),
            (
                "move",
                {
                    "old_code": "foo()",
                    "new_code": "bar()",
                    "dest_pre_context": "a",
                    "dest_post_context": "b",
                },
                "old_code == new_code",
            ),
            (
                "move",
                {
                    "old_code": "foo()",
                    "new_code": "foo()",
                    "dest_pre_context": "",
                    "dest_post_context": "b",
                },
                "dest_pre_context",
            ),
        ]
        for op_type, kwargs, pattern in cases:
            with pytest.raises(ValueError, match=pattern):
                _make_operator(op_type=op_type, **kwargs)
        # A side made only of blank lines is a legitimate edit: blank lines
        # are added, removed, or put where code was.
        assert (
            _make_operator(op_type="insert", old_code="", new_code="").op_type
            == "insert"
        )
        assert (
            _make_operator(op_type="delete", old_code="", new_code="").op_type
            == "delete"
        )
        assert (
            _make_operator(op_type="replace", old_code="", new_code="x").op_type
            == "replace"
        )
        assert (
            _make_operator(op_type="replace", old_code="x", new_code="").op_type
            == "replace"
        )
        assert (
            _make_operator(op_type="replace", old_code="\n", new_code="").op_type
            == "replace"
        )

        with pytest.raises(ValueError, match="create_file.*new_code"):
            make_operator(
                "create_file", file_path="new.py", text=TextLevel(new_code="\n")
            )
        with pytest.raises(ValueError, match="delete_file.*file_path"):
            make_operator("delete_file", file_path=" ", text=TextLevel())

    def test_operator_context_properties(self):
        ctxless = _make_operator(
            op_type="insert", old_code="", new_code="x", pre_context="", post_context=""
        )
        assert not _executor().check_operator("a = 1\nb = 2\n", ctxless).ok

        single_ctx = _make_operator(
            op_type="insert", old_code="", new_code="x", post_context=""
        )
        assert single_ctx.op_type == "insert"


class TestReplaceExecution:
    def test_replace_substitutes_text(self):
        content = "pre\nold_line\npost\n"
        op = _make_operator(
            old_code="old_line",
            new_code="new_line",
            pre_context="pre",
            post_context="post",
        )

        result = _executor().check_operator(content, op)

        assert result.ok
        assert result.final_content == "pre\nnew_line\npost\n"

    def test_replace_rebases_indented_new_code_to_target_indent(self):
        content = "pre\n    old_line\npost\n"
        op = _make_operator(
            old_code="old_line",
            new_code="        new_line",
            pre_context="pre",
            post_context="post",
        )

        result = _executor().check_operator(content, op)

        assert result.ok
        assert result.final_content == "pre\n    new_line\npost\n"

    def test_replace_preserves_shallower_branch_lines_across_indent_levels(self):
        # Payload starts inside an except body (12 spaces) and crosses out to
        # else: (8 spaces) before returning inside else (12 spaces).
        new_code = (
            "            changed_parts.append(path[:e.start] + repercent.encode())\n"
            "            path = path[e.end:]\n"
            "        else:\n"
            '            return b"".join(changed_parts) + path'
        )
        for indent in ("        ", "            ", "                "):
            content = (
                "def uri_to_iri(path):\n"
                "    try:\n"
                "        pass\n"
                "    except UnicodeDecodeError as e:\n"
                f"{indent}path = path[:e.start] + path[e.end:]\n"
                f"{indent[:-4]}else:\n"
                f"{indent}return path\n"
                "\n"
                "def next_fn():\n"
                "    pass\n"
            )
            op = _make_operator(
                old_code=(
                    "            path = path[:e.start] + path[e.end:]\n"
                    "        else:\n"
                    "            return path"
                ),
                new_code=new_code,
                pre_context="    except UnicodeDecodeError as e:",
                post_context="\n\ndef next_fn():",
            )

            result = _executor().check_operator(content, op)

            assert result.ok, result.failures
            assert result.final_content == (
                "def uri_to_iri(path):\n"
                "    try:\n"
                "        pass\n"
                "    except UnicodeDecodeError as e:\n"
                f"{indent}changed_parts.append(path[:e.start] + repercent.encode())\n"
                f"{indent}path = path[e.end:]\n"
                f"{indent[:-4]}else:\n"
                f'{indent}return b"".join(changed_parts) + path\n'
                "\n"
                "def next_fn():\n"
                "    pass\n"
            )

    def test_replace_preserves_shallower_c_closing_brace_when_reindented(self):
        content = (
            "void f(int x) {\n"
            "    if (x) {\n"
            "        if (y) {\n"
            "            step_a();\n"
            "        } else {\n"
            "            step_b();\n"
            "        }\n"
            "    }\n"
            "}\n"
        )
        op = _make_operator(
            file_path="mod.c",
            old_code="        step_a();\n    } else {\n        step_b();",
            new_code="        step_one();\n        step_two();\n    } else {\n        step_other();",
            pre_context="if (y) {",
            post_context="        }\n    }\n}",
        )

        result = _executor().check_operator(content, op)

        assert result.ok, result.failures
        assert result.final_content == (
            "void f(int x) {\n"
            "    if (x) {\n"
            "        if (y) {\n"
            "            step_one();\n"
            "            step_two();\n"
            "        } else {\n"
            "            step_other();\n"
            "        }\n"
            "    }\n"
            "}\n"
        )

    def test_rebase_to_indent_handles_outdents_tabs_and_clamping(self):
        payload = "        a()\n\n    else:\n        b()"
        assert rebase_to_indent(payload, "        ") == payload
        assert rebase_to_indent(payload, "            ") == (
            "            a()\n\n        else:\n            b()"
        )
        assert rebase_to_indent(payload, "    ") == "    a()\n\nelse:\n    b()"
        # Clamps to column 0 when target indent is shallower than the outdent.
        assert rebase_to_indent(payload, "  ") == "  a()\n\nelse:\n  b()"
        assert rebase_to_indent("\t\ta();\n\t}\n\t\tb();", "\t\t\t") == (
            "\t\t\ta();\n\t\t}\n\t\t\tb();"
        )
        assert rebase_to_indent("if x:\n    y()", "    ") == "    if x:\n        y()"
        assert (
            rebase_to_indent("        a()\\n    else:\\n        b()", "            ")
            == "            a()\n        else:\n            b()"
        )
        # Mixed whitespace preserves relative lines when target indent is unchanged.
        assert (
            rebase_to_indent("\t    a();\n\t\tb();", "\t    ") == "\t    a();\n\t\tb();"
        )

    def test_replace_ambiguous_candidates_abstain(self):
        content = "pre\nother\npost_a\npre\n\nold_line\npost_b\n"
        op = _make_operator(
            old_code="old_line",
            new_code="new_line",
            pre_context="pre",
            post_context="post_b",
        )

        result = _executor().check_operator(content, op)

        assert not result.ok
        assert result.failures[0][0].reason_type == "context_ambiguous"

    def test_replace_failure_on_missing_context(self):
        content = "completely\ndifferent\ncontent\n"
        op = _make_operator(
            old_code="old_line",
            new_code="new_line",
            pre_context="pre",
            post_context="post",
        )

        result = _executor().check_operator(content, op)

        assert not result.ok
        assert result.final_content is None
        assert result.failures[0][0].reason_type == "context_mismatch"


class TestSingleSidedRejection:
    FUNC = "def f():\n    a = 1\n    b = 2\n    return a\n"

    def test_pre_only_replace_abstains_with_context_not_found(self):
        op = _make_operator(
            old_code="    return a",
            new_code="    return b",
            pre_context="    b = 2",
            post_context="",
        )

        result = _executor().check_operator(self.FUNC, op)

        assert not result.ok
        assert result.failures[0][0].reason_type == "context_not_found"


class TestDeleteExecution:
    def test_delete_removes_text(self):
        content = "pre\n    result = compute(value)\npost\n"
        op = _make_operator(
            op_type="delete",
            old_code="    result = compute(value)",
            new_code="",
            pre_context="pre",
            post_context="post",
        )

        result = _executor().check_operator(content, op)

        assert result.ok
        assert "compute" not in result.final_content
        assert "pre" in result.final_content
        assert "post" in result.final_content


class TestInsertExecution:
    def test_insert_adds_text_at_context(self):
        content = "before\nafter\n"
        op = _make_operator(
            op_type="insert",
            old_code="",
            new_code="inserted_line",
            pre_context="before",
            post_context="after",
        )

        result = _executor().check_operator(content, op)

        assert result.ok
        final = result.final_content
        assert (
            final.index("before") < final.index("inserted_line") < final.index("after")
        )

    def test_single_context_insert_abstains(self):
        content = "x = 1\nreturn\ny = 2\nreturn\n"
        op = _make_operator(
            op_type="insert",
            old_code="",
            new_code="z = 3",
            pre_context="return",
            post_context="",
        )

        result = _executor().check_operator(content, op)

        assert not result.ok
        assert result.failures[0][0].reason_type == "context_ambiguous"


class TestBlankLineEdits:
    """Blank lines are part of an edit: added, kept, or removed as the hunk says."""

    def test_insert_keeps_its_trailing_blank_line(self):
        content = "a\nb\n"
        op = _make_operator(
            op_type="insert",
            old_code="",
            new_code="x\n",
            pre_context="a",
            post_context="b",
        )

        result = _executor().check_operator(content, op)

        assert result.final_content == "a\nx\n\nb\n"

    def test_insert_after_a_blank_context_line_lands_after_it(self):
        content = "a\n\nb\n"
        op = _make_operator(
            op_type="insert",
            old_code="",
            new_code="x",
            pre_context="a\n",
            post_context="b",
        )

        result = _executor().check_operator(content, op)

        assert result.final_content == "a\n\nx\nb\n"

    def test_insert_before_a_blank_line_keeps_the_blank_line(self):
        content = "a\n\nb\n"
        op = _make_operator(
            op_type="insert",
            old_code="",
            new_code="x",
            pre_context="a",
            post_context="b",
        )

        result = _executor().check_operator(content, op)

        assert result.final_content == "a\nx\n\nb\n"

    def test_blank_only_insert_adds_a_blank_line_once(self):
        op = _make_operator(
            op_type="insert",
            old_code="",
            new_code="",
            pre_context="a",
            post_context="b",
        )

        first = _executor().check_operator("a\nb\n", op)
        assert first.final_content == "a\n\nb\n"

        replay = _executor().check_operator(first.final_content, op)
        assert replay.ok and replay.final_content == first.final_content
        assert replay.noop_indices == [0]

    def test_blank_only_delete_removes_a_blank_line_once(self):
        op = _make_operator(
            op_type="delete",
            old_code="",
            new_code="",
            pre_context="a",
            post_context="b",
        )

        first = _executor().check_operator("a\n\nb\n", op)
        assert first.final_content == "a\nb\n"

        replay = _executor().check_operator(first.final_content, op)
        assert replay.ok and replay.final_content == first.final_content
        assert replay.noop_indices == [0]

    def test_replace_removes_the_blank_line_its_old_side_ends_with(self):
        content = "a\nx\n\nb\n"
        op = _make_operator(
            old_code="x\n", new_code="y", pre_context="a", post_context="b"
        )

        result = _executor().check_operator(content, op)

        assert result.final_content == "a\ny\nb\n"

    def test_replace_with_a_blank_only_new_side_leaves_a_blank_line(self):
        content = "a\nx\nb\n"
        op = _make_operator(
            old_code="x", new_code="", pre_context="a", post_context="b"
        )

        result = _executor().check_operator(content, op)

        assert result.final_content == "a\n\nb\n"

    def test_replace_with_a_blank_only_old_side_puts_code_where_the_blank_was(self):
        content = "a\n\nb\n"
        op = _make_operator(
            old_code="", new_code="x", pre_context="a", post_context="b"
        )

        result = _executor().check_operator(content, op)

        assert result.final_content == "a\nx\nb\n"

    def test_added_block_with_blank_lines_reproduces_the_post_image(self):
        before = "def a():\n    pass\n\n\ndef c():\n    pass\n"
        after = "def a():\n    pass\n\n\ndef b():\n    pass\n\n\ndef c():\n    pass\n"
        diff = (
            "--- a/f.py\n+++ b/f.py\n@@ -1,4 +1,7 @@\n"
            " def a():\n     pass\n \n \n"
            "+def b():\n+    pass\n+\n+\n"
            " def c():\n     pass\n"
        )

        state = _executor().apply_chain(before, build_operators(diff, "blank_lines"))

        assert not state.failures
        assert state.running == after


class TestNoopApplication:
    def test_unchanged_apply(self):
        op = _make_operator(
            old_code="x = 1", new_code="x = 1", pre_context="pre", post_context="post"
        )

        content = "pre\nx = 1\npost\n"
        result = _executor().check_operator(content, op)
        assert result.ok and result.final_content == content
        assert result.noop_indices == [0]
        record = result.applications[str(op.stable_id)]
        assert (record.location_method, record.status) == ("context_match", "no_op")

    def test_deduplicated_insert(self):
        content = "import os\nimport sys\n\n\ndef f():\n    pass\n"
        op = _make_operator(
            op_type="insert",
            old_code="",
            new_code="import sys",
            pre_context="import os",
            post_context="def f():",
        )

        result = _executor().check_operator(content, op)
        assert result.ok and result.final_content == content
        assert result.noop_indices == [0]
        record = result.applications[str(op.stable_id)]
        assert (record.location_method, record.status) == ("context_match", "no_op")


class TestResolveAndApply:
    def test_replace_resolves_and_applies(self):
        content = "pre\nold\npost\n"
        op = _make_operator(
            old_code="old", new_code="new", pre_context="pre", post_context="post"
        )

        edit = _applier().resolve_and_apply(content, op)

        assert edit is not None
        assert edit.apply(content) == "pre\nnew\npost\n"

    def test_delete_resolves_to_empty_replacement(self):
        content = "pre\n    result = compute(value)\npost\n"
        op = _make_operator(
            op_type="delete",
            old_code="    result = compute(value)",
            new_code="",
            pre_context="pre",
            post_context="post",
        )

        edit = _applier().resolve_and_apply(content, op)

        assert edit is not None
        assert edit.text == ""
        assert "compute" not in edit.apply(content)

    def test_insert_resolves_and_applies(self):
        content = "before\nafter\n"
        op = _make_operator(
            op_type="insert",
            old_code="",
            new_code="inserted",
            pre_context="before",
            post_context="after",
        )

        edit = _applier().resolve_and_apply(content, op)

        assert edit is not None
        assert edit.apply(content) == "before\ninserted\nafter\n"

    def test_insert_at_eof_without_trailing_newline_adds_separator(self):
        content = "x = 1"
        op = _make_operator(
            op_type="insert",
            old_code="",
            new_code="y = 2",
            pre_context="x = 1",
            post_context="",
        )
        resolution = AnchorResolution(span=None, insert_at=len(content), indent="")

        edit, reason = Executor._edit_from_resolution(content, op, resolution)

        assert reason is None
        assert edit is not None
        assert edit.apply(content) == "x = 1\ny = 2"

    def test_move_is_not_a_single_edit(self):
        op = _make_operator(
            op_type="move",
            old_code="old",
            new_code="old",
            dest_pre_context="post",
            dest_post_context="end",
        )

        with pytest.raises(ValueError, match="move"):
            _applier().resolve_and_apply("pre\nold\npost\nend\n", op)
