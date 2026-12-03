"""delete_file / create_file execution and context operators on absent files."""

from __future__ import annotations

from backops.core.execution.executor import Executor
from backops.core.models import TextLevel, make_operator

JAVA_BODY = (
    "package demo;\n"
    "\n"
    "public class Fresh {\n"
    "    int value() {\n"
    "        return 1;\n"
    "    }\n"
    "}\n"
)

JS_BODY = "export function greet(name) {\n  return `hi ${name}`;\n}\n"

PY_BODY = "def fresh():\n    return 1\n"


def create(path, body):
    return make_operator("create_file", file_path=path, text=TextLevel(new_code=body))


def delete_file(path):
    return make_operator("delete_file", file_path=path, text=TextLevel())


def insert(path, new, *, pre, post=""):
    return make_operator(
        "insert",
        file_path=path,
        text=TextLevel(new_code=new, pre_context=pre, post_context=post),
    )


def replace(path, old, new, *, pre, post):
    return make_operator(
        "replace",
        file_path=path,
        text=TextLevel(old_code=old, new_code=new, pre_context=pre, post_context=post),
    )


class RecordingCheck:
    root = None

    def __init__(self, fn=lambda updated: []):
        self.fn = fn
        self.calls: list[tuple[str, str, str]] = []

    def supports(self, path):
        return True

    def violations(self, path, base, updated):
        self.calls.append((path, base, updated))
        return self.fn(updated)


class TestCreateFile:
    def test_absent_file_is_created_and_every_line_is_added(self):
        check = RecordingCheck()
        result = Executor(existence_check=check).check_operator(
            None, create("src/Fresh.java", JAVA_BODY)
        )

        assert result.ok
        assert result.final_content == JAVA_BODY
        assert result.added_ranges == [[(1, 7)]]
        assert check.calls == [("src/Fresh.java", "", JAVA_BODY)]

    def test_identical_existing_file_is_a_noop(self):
        result = Executor().check_operator(JS_BODY, create("greet.js", JS_BODY))

        assert result.ok
        assert result.noop_indices == [0]
        assert result.final_content == JS_BODY

    def test_different_existing_file_fails_with_file_exists(self):
        result = Executor().check_operator(
            "def other():\n    pass\n", create("fresh.py", PY_BODY)
        )

        assert not result.ok
        assert result.final_content is None
        [reason] = result.failures[0]
        assert reason.reason_type == "file_exists"
        assert "def other()" in reason.region_content

    def test_existing_empty_file_is_not_overwritten(self):
        result = Executor().check_operator("", create("fresh.py", PY_BODY))

        assert result.failures[0][0].reason_type == "file_exists"

    def test_violation_in_created_file_is_attributed_to_create(self):
        check = RecordingCheck(
            lambda updated: [("missing_module", 1, 'Cannot find module "x"')]
        )
        result = Executor(existence_check=check).check_operator(
            None, create("greet.js", JS_BODY)
        )

        assert not result.ok
        assert list(result.per_op_violations) == [0]


class TestDeleteFile:
    def test_present_file_is_deleted(self):
        check = RecordingCheck()
        result = Executor(existence_check=check).check_operator(
            JAVA_BODY, delete_file("Fresh.java")
        )

        assert result.ok
        assert result.final_content == ""
        assert result.added_ranges == [[]]
        assert result.noop_indices == []
        assert check.calls == []

    def test_present_empty_file_is_deleted(self):
        result = Executor().check_operator("", delete_file("empty.py"))

        assert result.ok
        assert result.final_content == ""
        assert result.noop_indices == []

    def test_absent_file_is_a_noop(self):
        result = Executor().check_operator(None, delete_file("gone.js"))

        assert result.ok
        assert result.noop_indices == [0]
        assert result.final_content is None


class TestAnchorOpsOnAbsentFile:
    def test_every_context_op_fails_with_file_missing(self):
        ops = [
            insert("gone.js", "  log();", pre="function greet(name) {"),
            replace("gone.js", "return 1;", "return 2;", pre="int value() {", post="}"),
        ]

        result = Executor().check_operator_group(None, ops)

        assert set(result.failures) == {0, 1}
        for reasons in result.failures.values():
            assert [r.reason_type for r in reasons] == ["file_missing"]
            assert "gone.js" in reasons[0].detail

    def test_context_op_after_delete_file_sees_a_missing_file(self):
        ops = [
            delete_file("fresh.py"),
            insert("fresh.py", "    x = 2", pre="def fresh():"),
        ]

        result = Executor().check_operator_group(PY_BODY, ops)

        assert result.failures[1][0].reason_type == "file_missing"


class TestLifecycleGroups:
    def test_scan_continues_past_a_file_missing_failure(self):
        ops = [
            insert("Fresh.java", "        log();", pre="int value() {"),
            create("Fresh.java", JAVA_BODY),
            insert(
                "Fresh.java",
                "    // demo",
                pre="public class Fresh {",
                post="int value() {",
            ),
        ]

        result = Executor().check_operator_group(None, ops)

        assert set(result.failures) == {0}
        assert result.final_content is None
        assert result.added_ranges == [[], [(1, 3), (5, 8)], [(4, 4)]]

    def test_delete_then_create_recreates_the_file(self):
        ops = [delete_file("greet.js"), create("greet.js", JS_BODY)]

        result = Executor().check_operator_group("module.exports = 1;\n", ops)

        assert result.ok
        assert result.final_content == JS_BODY
        assert result.added_ranges == [[], [(1, 3)]]

    def test_create_then_edit_attributes_lines_to_each_op(self):
        ops = [
            create("fresh.py", PY_BODY),
            insert("fresh.py", "    x = 2", pre="def fresh():", post="return 1"),
        ]

        result = Executor().check_operator_group(None, ops)

        assert result.ok
        assert result.final_content == "def fresh():\n    x = 2\n    return 1\n"
        assert result.added_ranges == [[(1, 1), (3, 3)], [(2, 2)]]
