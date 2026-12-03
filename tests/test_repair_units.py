"""Repair-side units: models, operator_adapter toolkit/prompt, file_adapter toolkit/prompt."""

from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace

import pytest

from backops.core.operator_adapter._utils import compute_bounded_region
from backops.core.operator_adapter.agent import OperatorAdapter
from backops.core.operator_adapter.prompts import build_group_repair_user_prompt
from backops.core.operator_adapter.toolkit import OperatorAdapterToolkit
from backops.core.file_adapter.agent import FileAdapter
from backops.core.file_adapter.prompts import build_file_adapter_user_prompt
from backops.core.execution.executor import Executor
from backops.core.execution.existence import CheckerError
from backops.core.models import (
    FileAdapterContext,
    CodeSnapshot,
    FailureReason,
    TextLevel,
    make_operator,
)
from backops.core.agents.prompts import format_operator_details
from backops.core.agents.tools import MAX_LINE_CHARS, render_line_view

SAMPLE_FILE = """\
import os
import sys

class Foo:
    def hello(self):
        print('hello')

    def world(self):
        print('world')
"""

BASE = "import os\n\n\ndef a():\n    return_value = 1\n    return return_value\n\n\ndef b():\n    return 2\n# end\n"


def op(op_type="replace", *, old="", new="", pre="", post="", path="mod.py", **extra):
    return make_operator(
        op_type,
        file_path=path,
        text=TextLevel(old_code=old, new_code=new, pre_context=pre, post_context=post),
        **extra,
    )


# One block moved below its sibling call, per language.
MOVE_CASES = {
    "python": dict(
        path="mod.py",
        content="def f():\n    setup()\n    check()\n    run()\n    return 0\n",
        block="    setup()\n",
        pre="def f():",
        post="    check()",
        dest_pre="    check()",
        dest_post="    run()",
        new_dest="    run()\n    return 0",
        new_block="    if ready:\n        setup()\n",
    ),
    "java": dict(
        path="A.java",
        content="class A {\n    void f() {\n        init();\n        validate();\n        run();\n    }\n}\n",
        block="        init();\n",
        pre="    void f() {",
        post="        validate();",
        dest_pre="        validate();",
        dest_post="        run();",
        new_dest="        run();\n    }",
        new_block="        if (ready) {\n            init();\n        }\n",
    ),
    "javascript": dict(
        path="mod.js",
        content="function f() {\n  init();\n  validate();\n  run();\n}\n",
        block="  init();\n",
        pre="function f() {",
        post="  validate();",
        dest_pre="  validate();",
        dest_post="  run();",
        new_dest="  run();\n}",
        new_block="  if (ready) {\n    init();\n  }\n",
    ),
}


def move_op(case):
    return op(
        "move",
        old=case["block"],
        new=case["block"],
        pre=case["pre"],
        post=case["post"],
        path=case["path"],
        dest_pre_context=case["dest_pre"],
        dest_post_context=case["dest_post"],
    )


class FakeCheck:
    root = None

    def __init__(self, result=None, error=None):
        self.result = result or []
        self.error = error

    def supports(self, path):
        return True

    def violations(self, path, base, updated):
        if self.error is not None:
            raise self.error
        return list(self.result)


class TestModels:
    def test_check_reason_types(self):
        reason = FailureReason(
            reason_type="existence_violation",
            detail="missing",
            items=[{"kind": "missing_module", "line": 2, "text": "x"}],
        )
        assert reason.items[0]["kind"] == "missing_module"
        assert FailureReason(reason_type="noop_apply").detail == ""
        for reason_type in (
            "dest_context_not_found",
            "dest_inside_origin",
            "file_missing",
            "file_exists",
        ):
            assert FailureReason(reason_type=reason_type).reason_type == reason_type

    def test_invalid_reason_type(self):
        with pytest.raises(Exception):
            FailureReason(reason_type="import_still_used", detail="gone")

    def test_snapshot_fork_is_deep(self):
        snap = CodeSnapshot(files={"a.py": "pass"})
        forked = snap.fork()
        forked.files["a.py"] = "x = 1"
        assert snap.files["a.py"] == "pass"


class TestBoundedRegion:
    def test_region_found(self):
        operator = op(
            old="    pass", new="    x = 1", pre="class Foo:", post="class Bar:"
        )
        assert compute_bounded_region(
            operator, "class Foo:\n    pass\nclass Bar:\n    pass\n"
        ) == (1, 3)

    def test_region_missing(self):
        operator = op(
            old="    pass", new="    x = 1", pre="class Missing:", post="class Gone:"
        )
        assert compute_bounded_region(operator, "def foo():\n    pass\n") == (0, 0)

    def test_move_destination_region(self):
        case = MOVE_CASES["python"]
        operator = move_op(case)
        assert compute_bounded_region(operator, case["content"]) == (1, 3)
        assert compute_bounded_region(operator, case["content"], destination=True) == (
            3,
            4,
        )
        plain = op(old="    pass", new="    x = 1", pre="class Foo:", post="class Bar:")
        assert compute_bounded_region(
            plain, "class Foo:\n    pass\nclass Bar:\n", destination=True
        ) == (0, 0)

    def test_file_operators_have_no_region(self):
        assert compute_bounded_region(op("create_file", new="x = 1\n"), BASE) == (0, 0)
        assert compute_bounded_region(op("delete_file"), BASE) == (0, 0)


def _toolkit(ops, executor=None, *, content=BASE, path="mod.py"):
    return OperatorAdapterToolkit(
        operators=ops,
        file_content=content,
        file_path=path,
        executor=executor or Executor(),
    )


class TestRepairToolkit:
    def test_edit_context_requires_verbatim_and_non_overlapping_text(self):
        operator = op(
            old="    return_value = 1",
            new="    return_value = 2",
            pre="def missing():",
            post="    return return_value",
        )
        toolkit = _toolkit([operator])

        assert toolkit.edit_operator(0, {"pre_context": "def nowhere():"}).startswith(
            "ERROR"
        )
        assert "overlaps old_code" in toolkit.edit_operator(
            0, {"pre_context": "def a():\n    return_value = 1"}
        )
        assert toolkit.edit_operator(0, {"pre_context": "def a():"}).startswith("OK")
        assert operator.text.pre_context == "def missing():"
        assert toolkit.get_updated_operators()[0].text.pre_context == "def a():"
        assert toolkit.edit_operator(0, {"pre_context": "def a():"}).startswith(
            "NO_CHANGE"
        )

    def test_submission_reflects_edits(self):
        operator = op(
            old="    return_value = 1",
            new="    return_value = 2",
            pre="def missing():",
            post="    return return_value",
        )
        toolkit = _toolkit([operator])

        assert toolkit.finish_task().startswith("APPLY FAILED")
        toolkit.edit_operator(0, {"pre_context": "def a():"})
        assert toolkit.finish_task().startswith("GROUP OK")

    def test_rejected_submissions_can_repeat_until_the_candidate_is_fixed(self):
        toolkit = _toolkit(
            [
                op(
                    old="    return 2",
                    new="    return 3",
                    pre="def missing():",
                    post="# end",
                )
            ]
        )
        assert toolkit.finish_task().startswith("APPLY FAILED")
        assert toolkit.finish_task().startswith("APPLY FAILED")
        assert toolkit.terminal_output is None
        toolkit.edit_operator(0, {"pre_context": "def b():"})
        assert toolkit.finish_task().startswith("GROUP OK")

    def test_edit_context_accepts_text_inserted_by_a_predecessor(self):
        first = op("insert", new="MARK = 1\n", pre="import os", post="def a():")
        second = op("insert", new="AFTER = 2\n", pre="import os", post="def a():")
        toolkit = _toolkit([first, second])

        result = toolkit.edit_operator(1, {"pre_context": "MARK = 1"})

        assert result.startswith("OK: operator #1 updated atomically.")

    def test_group_ok_submits_the_current_candidate(self):
        toolkit = _toolkit(
            [op(old="    return 2", new="    return 3", pre="def b():", post="# end")]
        )
        result = toolkit.finish_task("Adapted the return value.")
        assert result.startswith("GROUP OK")
        assert "Submitted." in result
        assert toolkit.submitted_operators[0].text.new_code == "    return 3"
        assert toolkit.terminal_output == result

    def test_edits_after_accepted_submission_are_rejected(self):
        toolkit = _toolkit(
            [op(old="    return 2", new="    return 3", pre="def b():", post="# end")]
        )
        assert toolkit.finish_task().startswith("GROUP OK")
        assert toolkit.edit_operator(0, {"new_code": "return 4"}).startswith("ERROR")
        assert toolkit.edit_operator(0, {"pre_context": "def a():"}).startswith("ERROR")
        assert toolkit.submitted_operators[0].text.new_code == "    return 3"

    def test_edit_context_rejection_names_the_validation_basis(self):
        operator = op(old="    return 2", new="    return 3", pre="def b():", post="")
        toolkit = _toolkit([operator])

        result = toolkit.edit_operator(0, {"pre_context": "NO_SUCH_LINE"})

        assert result.startswith("ERROR")
        assert "content operator #0 applies against" in result

    def test_grep_over_worktree(self, tmp_path):
        subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
        (tmp_path / "mod.py").write_text(BASE)
        (tmp_path / "peer.py").write_text("def peer():\n    return_value = 9\n")
        toolkit = OperatorAdapterToolkit(
            operators=[op(old="    return 2", new="    return 3", pre="def b():")],
            file_content=BASE,
            file_path="mod.py",
            executor=SimpleNamespace(project_path=tmp_path),
        )

        hits = toolkit.grep("return_value")

        assert "mod.py:5" in hits
        assert "peer.py:2" in hits  # untracked files are searched
        assert toolkit.grep("no-such-symbol-xyz") == (
            "NO_MATCH: no lines matched the pattern."
        )
        assert "peer.py:2" in toolkit.grep("return_value", path="peer.py")
        assert "mod.py:" not in toolkit.grep("return_value", path="peer.py")

    def test_grep_invalid_regex_suggests_escaping(self, tmp_path):
        toolkit = OperatorAdapterToolkit(
            operators=[op(old="x", new="y")],
            file_content=BASE,
            file_path="mod.py",
            executor=SimpleNamespace(project_path=tmp_path),
        )
        result = toolkit.grep("helper(")
        assert result.startswith("ERROR: git grep failed")
        assert "helper\\(" in result

    def test_grep_without_project_path_is_a_declared_absence(self):
        toolkit = _toolkit([op(old="    return 2", new="    return 3", pre="def b():")])
        assert toolkit.grep("anything").startswith("ERROR: no worktree")

    def test_grep_rejects_empty_pattern(self, tmp_path):
        toolkit = OperatorAdapterToolkit(
            operators=[op(old="x", new="y")],
            file_content=BASE,
            file_path="mod.py",
            executor=SimpleNamespace(project_path=tmp_path),
        )
        assert toolkit.grep("").startswith("ERROR: pattern must not be empty")
        assert toolkit.grep("   ").startswith("ERROR: pattern must not be empty")

    def test_missing_file_reads_report_absence(self):
        toolkit = _toolkit([op("create_file", new="VALUE = 1\n")], content=None)
        assert "does not exist" in toolkit.viewcode()
        assert toolkit.edit_operator(0, {"new_code": "VALUE = 2\n"}).startswith("OK")

    def test_long_lines_are_truncated(self, tmp_path):
        subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
        long_line = "x = '" + "a" * (MAX_LINE_CHARS * 3) + "'"
        view = render_line_view(f"{long_line}\n", 1, 1)
        assert "line truncated" in view
        assert len(max(view.splitlines(), key=len)) < MAX_LINE_CHARS + 60
        toolkit = OperatorAdapterToolkit(
            operators=[op(old="x", new="y")],
            file_content=f"{long_line}\n",
            file_path="mod.py",
            executor=SimpleNamespace(project_path=tmp_path),
        )
        (tmp_path / "mod.py").write_text(long_line + "\n")
        hit = toolkit.grep("x = ")
        assert "line truncated" in hit
        assert len(hit) < MAX_LINE_CHARS + 100

    def test_checker_error_ends_the_run_and_is_kept(self):
        class Boom:
            project_path = None

            def check_operator_group(self, *args, **kwargs):
                raise CheckerError("pyright missing")

        toolkit = _toolkit(
            [op(old="    return 2", new="    return 3", pre="def b():", post="")],
            Boom(),
        )
        with pytest.raises(CheckerError):
            toolkit.finish_task()
        assert isinstance(toolkit.checker_error, CheckerError)


class TestMoveTools:
    def test_edit_context_dest_accepted(self):
        case = MOVE_CASES["python"]
        operator = move_op(case)
        toolkit = _toolkit([operator], content=case["content"], path=case["path"])

        assert toolkit.edit_operator(
            0, {"dest_post_context": case["new_dest"]}
        ).startswith("OK: operator #0 updated atomically.")
        assert toolkit.get_updated_operators()[0].dest_post_context == case["new_dest"]
        assert operator.dest_post_context == case["dest_post"]
        assert toolkit.edit_operator(
            0, {"dest_pre_context": "no such line"}
        ).startswith("ERROR")
        first_block_line = case["block"].rstrip("\n")
        assert "overlaps old_code" in toolkit.edit_operator(
            0, {"pre_context": f"{case['pre']}\n{first_block_line}"}
        )
        assert toolkit.edit_operator(
            0, {"dest_pre_context": f"{case['pre']}\n{first_block_line}"}
        ).startswith("OK")

    def test_edit_code_writes_both_halves(self):
        case = MOVE_CASES["python"]
        toolkit = _toolkit([move_op(case)], content=case["content"], path=case["path"])

        result = toolkit.edit_operator(0, {"new_code": case["new_block"]})
        assert (
            result.startswith("OK: operator #0 updated atomically.")
            and "not found verbatim in the content this operator applies against"
            in result
        )
        updated = toolkit.get_updated_operators()[0]
        assert updated.text.old_code == updated.text.new_code == case["new_block"]
        assert toolkit.edit_operator(
            0,
            {"old_code": case["new_block"]},
        ).startswith("NO_CHANGE")
        assert "Found verbatim" in toolkit.edit_operator(0, {"new_code": case["block"]})


class TestLifecycleGuards:
    def test_dest_context_rejected_for_non_move(self):
        for operator in (
            op("delete", old="    return 2", pre="def b():", post=""),
            op(old="    return 2", new="    return 3", pre="def b():", post=""),
        ):
            result = _toolkit([operator]).edit_operator(
                0, {"dest_pre_context": "def b():"}
            )
            assert result.startswith("ERROR") and "has no editable field" in result

    def test_whole_file_operators_have_no_context(self):
        for operator in (op("create_file", new="VALUE = 1\n"), op("delete_file")):
            result = _toolkit([operator]).edit_operator(0, {"pre_context": "import os"})
            assert result.startswith("ERROR") and "has no editable field" in result

    def test_edit_code_rules(self):
        deletion = _toolkit(
            [
                op(
                    "delete",
                    old="    return_value = 1",
                    pre="def a():",
                    post="    return return_value",
                )
            ]
        )
        assert "new_code" in deletion.edit_operator(0, {"new_code": "x"})
        assert "Found verbatim" in deletion.edit_operator(
            0, {"old_code": "    return return_value", "post_context": "def b():"}
        )

        delete_file = _toolkit([op("delete_file")])
        assert delete_file.edit_operator(0, {"old_code": "x"}).startswith("ERROR")
        assert delete_file.edit_operator(0, {"new_code": "x"}).startswith("ERROR")

        create = _toolkit([op("create_file", new="VALUE = 1\n")])
        assert "old_code" in create.edit_operator(0, {"old_code": "import os"})
        assert create.edit_operator(0, {"new_code": "VALUE = 2\n"}).startswith("OK")
        assert create.get_updated_operators()[0].text.new_code == "VALUE = 2\n"


class TestRepairPrompt:
    def test_renders_check_violations(self):
        operator = op(old="    return 2", new="    return 3", pre="def b():", post="")
        reasons = {
            str(operator.stable_id): [
                FailureReason(
                    reason_type="existence_violation",
                    detail='Import "pkg.gone" could not be resolved',
                    items=[
                        {
                            "kind": "missing_module",
                            "line": 3,
                            "text": 'Import "pkg.gone" could not be resolved',
                        }
                    ],
                )
            ]
        }
        prompt = build_group_repair_user_prompt(
            [operator], BASE, reasons, commit_message="Fix CVE"
        )
        assert "## Group Check Result" in prompt
        assert "[missing_module]" in prompt
        assert "Fix CVE" in prompt
        assert "## Operator Notes" not in prompt

    def test_move_destination_and_guidance(self):
        case = MOVE_CASES["python"]
        operator = move_op(case)
        reasons = {
            str(operator.stable_id): [
                FailureReason(reason_type="dest_context_not_found", detail="dest")
            ]
        }
        prompt = build_group_repair_user_prompt(
            [operator],
            case["content"],
            reasons,
            regions=[("move origin", 1, 3), ("move destination", 3, 4)],
        )
        assert "- dest_pre_context (destination):\n```\n    check()\n```" in prompt
        assert "- dest_post_context (destination):\n```\n    run()\n```" in prompt
        assert (
            "- old_code (moved block; edits update new_code too):\n```\n    setup()\n```"
            in prompt
        )
        assert "- new_code:" not in prompt
        assert "## Target File Region — move origin (lines 1-3)" in prompt
        assert "## Target File Region — move destination (lines 3-4)" in prompt

    def test_create_file_and_delete_file(self):
        create = op("create_file", new="VALUE = 1\nOTHER = 2\n", path="new.py")
        delete = op("delete_file", path="old.py")
        reasons = {
            str(create.stable_id): [
                FailureReason(reason_type="file_exists", detail="exists")
            ]
        }
        prompt = build_group_repair_user_prompt([create], BASE, reasons)
        assert (
            "- new_code (full file content):\n```\nVALUE = 1\nOTHER = 2\n```" in prompt
        )
        assert (
            "pre_context"
            not in prompt.split("## Operator List", 1)[1].split("## Operator Notes", 1)[
                0
            ]
        )
        assert "file_exists" in prompt
        assert "no repair tool can overwrite" in prompt

        prompt = build_group_repair_user_prompt([delete], None, {})
        assert "- effect:\n```\ndelete the whole file\n```" in prompt
        assert "(the file does not exist in the target tree)" in prompt

    def test_operator_fields_preserve_exact_indentation(self):
        operator = op(
            "insert",
            new="    def get_environ(self):\n        return {}\n",
            pre="        sys.stderr.write(msg)",
            post="\ndef run():",
        )
        prompt = build_group_repair_user_prompt([operator], BASE, {})
        assert "- pre_context:\n```\n        sys.stderr.write(msg)\n```" in prompt
        assert "- post_context:\n```\n\ndef run():\n```" in prompt
        assert (
            "- new_code:\n```\n    def get_environ(self):\n        return {}\n```"
            in prompt
        )

    def test_operator_fields_use_longer_fence_when_body_has_backticks(self):
        operator = op(
            "insert",
            new='    """```python\n    x = 1\n    ```"""',
            pre="class C:",
            post="",
        )
        prompt = build_group_repair_user_prompt([operator], BASE, {})
        assert (
            '- new_code:\n````\n    """```python\n    x = 1\n    ```"""\n````' in prompt
        )
        assert "- post_context: <empty>" in prompt

    def test_source_hunk_markers_singleton(self):
        hunk = "@@ -9,2 +9,2 @@\n def b():\n-    return 2\n+    return 3\n"
        operator = op(
            old="    return 2",
            new="    return 3",
            pre="def b():",
            post="",
            source_hunk=hunk,
        )
        prompt = build_group_repair_user_prompt([operator], BASE, {})
        assert prompt.count("```diff") == 1
        assert "   @@ -9,2 +9,2 @@" in prompt
        assert "    def b():" in prompt
        assert ">> -    return 2" in prompt
        assert ">> +    return 3" in prompt

    def test_source_hunks_group_dedup_and_per_op_marks(self):
        shared = "@@ -1,4 +1,4 @@\n import os\n-x = 1\n+x = 2\n-y = 1\n+y = 2\n"
        other = "@@ -9,1 +9,1 @@\n-    return 2\n+    return 3\n"
        ops = [
            op(old="x = 1", new="x = 2", pre="import os", post="", source_hunk=shared),
            op(old="y = 1", new="y = 2", pre="x = 1", post="", source_hunk=shared),
            op(
                old="    return 2",
                new="    return 3",
                pre="def b():",
                post="",
                source_hunk=other,
            ),
            op(
                "create_file",
                new="VALUE = 1\n",
                source_hunk="@@ -0,0 +1 @@\n+VALUE = 1\n",
            ),
        ]
        prompt = build_group_repair_user_prompt(ops, BASE, {})
        assert prompt.count("```diff") == 2
        assert (
            "Hunk of operator(s) 0, 1:" in prompt and "Hunk of operator(s) 2:" in prompt
        )
        assert ">>0 -x = 1" in prompt and ">>1 +y = 2" in prompt
        assert ">>2 -    return 2" in prompt
        assert "+VALUE = 1" not in prompt


class TestArchitectPrompt:
    def test_operator_details_for_all_types(self):
        hunk = "@@ -1 +1 @@\n-a = 1\n+a = 2\n"
        rendered = {
            "replace": format_operator_details(
                op(
                    old="a = 1", new="a = 2", pre="import os", post="", source_hunk=hunk
                ),
                "to_reimplement",
            ),
            "insert": format_operator_details(
                op("insert", new="b = 1", pre="import os"), "to_reimplement"
            ),
            "delete": format_operator_details(
                op("delete", old="a = 1", pre="import os"), "to_reimplement"
            ),
            "move": format_operator_details(
                move_op(MOVE_CASES["java"]), "to_reimplement"
            ),
            "create_file": format_operator_details(
                op(
                    "create_file",
                    new="VALUE = 1\n",
                    source_hunk="@@ -0,0 +1 @@\n+VALUE = 1\n",
                ),
                "to_reimplement",
            ),
            "delete_file": format_operator_details(op("delete_file"), "to_reimplement"),
        }
        text = {k: "\n".join(v) for k, v in rendered.items()}
        for op_type, body in text.items():
            assert f"    op_type: {op_type}" in body
            assert "operator_stable_id:" in body and "status: to_reimplement" in body

        assert (
            "    old_code:\n```\na = 1\n```" in text["replace"]
            and "    new_code:\n```\na = 2\n```" in text["replace"]
        )
        assert "    source_hunk:\n```\n@@ -1 +1 @@\n-a = 1" in text["replace"]
        assert "    post_context: <empty>" in text["replace"]
        assert (
            "old_code" not in text["insert"]
            and "    new_code:\n```\nb = 1\n```" in text["insert"]
        )
        assert "new_code" not in text["delete"]
        assert (
            "    dest_pre_context (destination):\n```\n        validate();\n```"
            in text["move"]
        )
        assert (
            "    old_code (moved block; edits update new_code too):\n```\n        init();\n```"
            in text["move"]
        )
        assert (
            "    new_code (full file content):\n```\nVALUE = 1\n```"
            in text["create_file"]
        )
        assert (
            "source_hunk" not in text["create_file"]
            and "context" not in text["create_file"]
        )
        assert "    effect:\n```\ndelete the whole file\n```" in text["delete_file"]

    def _context(
        self,
        ops,
        *,
        create_mode=False,
        corresponding_file_mode=False,
        locator_findings="",
    ):
        return FileAdapterContext(
            project_path=".",
            file_path="mod.py",
            original_content="" if create_mode else BASE,
            current_content="" if create_mode else BASE,
            skipped_operators=ops,
            create_mode=create_mode,
            corresponding_file_mode=corresponding_file_mode,
            locator_findings=locator_findings,
        )

    def test_user_prompt_type_notes(self):
        plain = build_file_adapter_user_prompt(
            self._context([op(old="    return 2", new="    return 3", pre="def b():")])
        )
        assert "OPERATOR TYPE NOTES" not in plain

        prompt = build_file_adapter_user_prompt(
            self._context(
                [
                    move_op(MOVE_CASES["python"]),
                    op("create_file", new="x = 1\n"),
                    op("delete_file"),
                ]
            )
        )
        assert "old_code (moved block; edits update new_code too)" in prompt
        assert "new_code (full file content)" in prompt
        assert "effect:\n```\ndelete the whole file\n```" in prompt

        created = build_file_adapter_user_prompt(
            self._context([op("create_file", new="x = 1\n")], create_mode=True)
        )
        assert "x = 1" in created
        assert "does NOT exist in the target version" in created

    def test_corresponding_file_prompt_carries_locator_findings(self):
        findings = (
            '{"status": "unresolved", "retrieval": {'
            '"candidates": [{"candidate_id": "c1", "path": "chosen.py", '
            '"evidence": [{"start_line": 1, "end_line": 2, '
            '"code": "def validate_location(uri):\\n    return old_value"}]}]}, '
            '"decision": {"reason": "Ambiguous correspondence"}}'
        )

        record = json.loads(findings)
        record["calls"] = [
            {
                "tool": "view_candidate",
                "parameters": {"candidate_id": "c1", "start_line": 3, "end_line": 4},
                "result": "3: observed_code()",
                "journal_result_truncated": True,
            },
            {
                "tool": "submit_mapping",
                "parameters": {"reason": "Rewrite chosen.py using my plan"},
                "result": "model mapping decision",
            },
        ]
        findings = json.dumps(record)

        prompt = build_file_adapter_user_prompt(
            self._context(
                [op(old="    return 2", new="    return 3", pre="def b():")],
                corresponding_file_mode=True,
                locator_findings=findings,
            )
        )

        assert "CORRESPONDING-FILE MODE" in prompt
        assert "LOCATOR SEARCH EVIDENCE" in prompt
        assert "chosen.py" in prompt
        assert "def validate_location(uri)" in prompt
        assert "Ambiguous correspondence" not in prompt
        assert '"decision"' not in prompt
        assert "observed_code()" in prompt
        assert '"journal_result_truncated": true' in prompt
        assert "submit_mapping" not in prompt
        assert "Rewrite chosen.py using my plan" not in prompt
        assert "model mapping decision" not in prompt
        # Without findings (path never went through a locator session) the
        # section stays absent.
        bare = build_file_adapter_user_prompt(
            self._context(
                [op(old="    return 2", new="    return 3", pre="def b():")],
                corresponding_file_mode=True,
            )
        )
        assert "LOCATOR SEARCH EVIDENCE" not in bare
        # Findings never leak into non-corresponding-file prompts.
        plain = build_file_adapter_user_prompt(
            self._context(
                [op(old="    return 2", new="    return 3", pre="def b():")],
                locator_findings=findings,
            )
        )
        assert "LOCATOR SEARCH EVIDENCE" not in plain


def test_agent_error_status_is_reported(monkeypatch, tmp_path):
    from shared.llm.runtime import ToolRunState

    monkeypatch.setattr(
        "backops.core.agents.base.create_tool_agent",
        lambda **kwargs: SimpleNamespace(
            model=SimpleNamespace(run_state=ToolRunState())
        ),
    )

    def failing_run(agent, prompt, **kwargs):
        raise RuntimeError("provider down")

    monkeypatch.setattr("backops.core.agents.base.run_agent_sync", failing_run)
    provider = SimpleNamespace(name="vllm")

    operator = op(old="    return 2", new="    return 3", pre="def b():", post="")
    repair_result = OperatorAdapter(provider).repair_group(
        operators=[operator], file_content=BASE, per_op_reasons={}, executor=Executor()
    )
    assert repair_result.error is not None and "provider down" in repair_result.error

    (tmp_path / "mod.py").write_text(BASE)
    context = FileAdapterContext(
        project_path=tmp_path,
        file_path="mod.py",
        original_content=BASE,
        current_content=BASE,
    )
    result = FileAdapter(provider).rewrite(context, existence_check=FakeCheck())
    assert not result.success and "provider down" in result.error
    assert (tmp_path / "mod.py").read_text() == BASE


class TestViolationFeedback:
    """Check-failure feedback quotes the violation's source line; group-level
    violations also say no operator payload edits the line."""

    OPERATOR = op(
        old="    return_value = 1",
        new="    return_value = 2",
        pre="def a():",
        post="    return return_value",
    )

    def _toolkit_with_check(self, violations):
        return _toolkit(
            [self.OPERATOR],
            executor=Executor(existence_check=FakeCheck(result=violations)),
        )

    def test_group_level_existence_violation_quotes_line_and_scope(self):
        toolkit = self._toolkit_with_check(
            [("undefined_name", 6, '"gone" is not defined')]
        )
        result = toolkit.finish_task()
        assert result.startswith("GROUP GATE FAILED")
        assert "[group-level (unattributed)] line 6: [undefined_name]" in result
        assert "line 6 reads:     return return_value" in result
        assert "not inside any operator's added lines" in result
        assert "give the name a definition" in result

    def test_attributed_violation_quotes_line_without_scope_note(self):
        toolkit = self._toolkit_with_check(
            [("undefined_name", 5, '"gone" is not defined')]
        )
        result = toolkit.finish_task()
        assert "[operator #0" in result
        assert "line 5 reads:     return_value = 2" in result
        assert "not inside any operator's added lines" not in result

    def test_prompt_quotes_violation_lines_from_failed_merge(self):
        reasons = {
            "-1": [
                FailureReason(
                    reason_type="existence_violation",
                    detail='"gone" is not defined',
                    items=[
                        {
                            "kind": "undefined_name",
                            "line": 6,
                            "text": '"gone" is not defined',
                        }
                    ],
                )
            ]
        }
        prompt = build_group_repair_user_prompt(
            [self.OPERATOR], BASE, reasons, merged_content=BASE
        )
        assert "line 6 reads:     return return_value" in prompt
        assert "not inside any operator's added lines" in prompt
        assert "give the name a definition" in prompt

        without_merge = build_group_repair_user_prompt([self.OPERATOR], BASE, reasons)
        assert "reads:" not in without_merge


class TestEditInlineMergedVerdict:
    """Operator edits return a same-turn verdict: the syntax check's
    own parse of the merged chain result, plus the edited operator's landing
    lines. Pre-existing base parse errors are subtracted (differential)."""

    def test_python_misplaced_else_reports_inline_parse_error(self):
        operator = op(
            old="    return_value = 1",
            new="    x = 1",
            pre="def a():",
            post="    return return_value",
        )
        toolkit = _toolkit([operator])
        result = toolkit.edit_operator(0, {"new_code": "    else:\n        pass\n"})
        assert result.startswith("OK: operator #0 updated atomically.")
        assert "no longer parses" in result
        assert "reads:" in result

    def test_python_valid_edit_reports_landing_lines(self):
        operator = op(
            old="    return 2", new="    return 2", pre="def b():", post="# end"
        )
        toolkit = _toolkit([operator])
        result = toolkit.edit_operator(0, {"new_code": "    return 3\n"})
        assert "lands at lines" in result
        assert "10 |     return 3" in result

    def test_base_that_never_parsed_voids_the_verdict(self):
        content = "def broken(:\n    x = 1\n"
        operator = op(old="    x = 1", new="    x = 1", pre="def broken(:")
        toolkit = _toolkit([operator], content=content)
        result = toolkit.edit_operator(0, {"new_code": "    x = 2\n"})
        assert result.startswith("OK: operator #0 updated atomically.")
        assert "no longer parses" not in result
        assert "lands at" not in result

    def test_java_structural_error_reports_inline_parse_error(self):
        case = MOVE_CASES["java"]
        operator = op(
            old="        init();",
            new="        init();",
            pre="    void f() {",
            post=case["post"],
            path=case["path"],
        )
        toolkit = _toolkit([operator], content=case["content"], path=case["path"])
        result = toolkit.edit_operator(0, {"new_code": "        init(;"})
        assert "no longer parses" in result

    def test_edit_context_carries_landing_preview(self):
        operator = op(
            old="    return_value = 1",
            new="    return_value = 2",
            pre="def missing():",
            post="    return return_value",
        )
        toolkit = _toolkit([operator])
        result = toolkit.edit_operator(0, {"pre_context": "def a():"})
        assert result.startswith("OK: operator #0 updated atomically.")
        assert "lands at lines" in result
