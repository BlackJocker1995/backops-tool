"""Tests for pre-repair routing (should_bypass_operator_adapter)."""

from __future__ import annotations

from pathlib import Path
import subprocess
import pytest
import yaml

from backops.core.execution.repair_routing import should_bypass_operator_adapter
from backops.core.operator_extraction.operator_builder import build_operators
from backops.core.models import (
    FailureReason,
    InsertOperator,
    ReplaceOperator,
    TextLevel,
)


def test_empty_operators_or_empty_content_does_not_bypass():
    assert not should_bypass_operator_adapter([], "some content").bypass
    op = InsertOperator(
        file_path="foo.py",
        text=TextLevel(pre_context="a", new_code="b", post_context="c"),
    )
    assert not should_bypass_operator_adapter([op], "").bypass
    assert not should_bypass_operator_adapter([op], None).bypass


def test_normal_anchored_replace_does_not_bypass():
    content = """
def calculate(a, b):
    # old calculation
    result = a + b
    return result
"""
    op = ReplaceOperator(
        file_path="calc.py",
        text=TextLevel(
            pre_context="def calculate(a, b):",
            old_code="    # old calculation\n    result = a + b",
            new_code="    result = a * b",
            post_context="    return result",
        ),
    )
    decision = should_bypass_operator_adapter([op], content)
    assert not decision.bypass


def test_edit_target_absent_replace_bypasses_operator_adapter():
    target_content = """
class Handler(object):
    def handle(self, request):
        try:
            val = request.META['KEY']
        except KeyError:
            return
        do_something(val)
"""
    # A replace operator whose substantive statements and defined names are 100% absent from target
    op = ReplaceOperator(
        file_path="handler.py",
        text=TextLevel(
            pre_context="if request.user.is_authenticated():",
            old_code="""                try:
                    stored_backend = load_backend(session.get('KEY'))
                    if isinstance(stored_backend, RemoteBackend):
                        logout(request)
                except ImportError:
                    logout(request)""",
            new_code="                self.remove_user(request)",
            post_context="            return\n        do_something(val)",
        ),
    )
    decision = should_bypass_operator_adapter([op], target_content)
    assert decision.bypass
    assert "edit target absent" in decision.reason


def test_django_270_real_instance_no_longer_bypasses():
    inst_path = Path("workspace/instances/django_270.yml")
    patch_path = Path("workspace/patches/source/django_270.patch")
    repo_path = Path("workspace/repos/django")
    if not (inst_path.exists() and patch_path.exists() and repo_path.exists()):
        pytest.skip("django_270 fixture files missing")

    data = yaml.safe_load(inst_path.read_text())
    patch_text = patch_path.read_text()
    ops = build_operators(patch_text, instance_id=data["repo"])
    target_content = subprocess.check_output(
        [
            "git",
            "-C",
            str(repo_path),
            "show",
            f"{data['target_commit']}:django/contrib/auth/middleware.py",
        ],
        text=True,
    )

    # Only 1 of 3 operators has an absent edit target while the other 2
    # operators are inserts in middleware.py, so OperatorAdapter runs first.
    decision = should_bypass_operator_adapter(ops, target_content)
    assert not decision.bypass


def test_keyword_only_old_code_lines_carry_no_identity():
    """A lone keyword line matches anywhere; it must not drive the absent check."""
    content = "def f():\n    do_local_work()\n"
    # old_code's only line is a Python keyword; the file does contain `return`
    # nowhere, but matching (or not matching) a bare keyword locates nothing.
    op = ReplaceOperator(
        file_path="m.py",
        text=TextLevel(
            pre_context="def gone():",
            old_code="    return",
            new_code="    return 1",
            post_context="",
        ),
    )
    assert not should_bypass_operator_adapter([op], content).bypass


def test_identity_carrying_line_drives_edit_target_absent():
    """An identifier-only line (defines nothing) still proves absence when missing."""
    content = "def f():\n    do_local_work()\n"
    op = ReplaceOperator(
        file_path="m.py",
        text=TextLevel(
            pre_context="def gone():",
            old_code="    load_upstream_thing()",
            new_code="    load_local_thing()",
            post_context="",
        ),
    )
    decision = should_bypass_operator_adapter([op], content)
    assert decision.bypass
    assert "edit target absent" in decision.reason


def test_mixed_group_with_only_one_absent_target_does_not_bypass():
    content = "def keep():\n    return 1\n"
    present_insert = InsertOperator(
        file_path="m.py",
        text=TextLevel(
            pre_context="def keep():",
            new_code="    x = 1",
            post_context="    return 1",
        ),
    )
    absent_replace = ReplaceOperator(
        file_path="m.py",
        text=TextLevel(
            pre_context="def gone():",
            old_code="    missing_call()",
            new_code="    replacement_call()",
            post_context="",
        ),
    )
    assert not should_bypass_operator_adapter(
        [present_insert, absent_replace], content
    ).bypass


def test_all_absent_group_bypasses():
    content = "def keep():\n    return 1\n"
    op1 = ReplaceOperator(
        file_path="m.py",
        text=TextLevel(
            pre_context="def gone_a():",
            old_code="    missing_a()",
            new_code="    new_a()",
            post_context="",
        ),
    )
    op2 = ReplaceOperator(
        file_path="m.py",
        text=TextLevel(
            pre_context="def gone_b():",
            old_code="    missing_b()",
            new_code="    new_b()",
            post_context="",
        ),
    )
    decision = should_bypass_operator_adapter([op1, op2], content)
    assert decision.bypass
    assert "edit target absent" in decision.reason


def test_insert_with_absent_context_bypasses():
    content = "def keep():\n    return 1\n"
    op = InsertOperator(
        file_path="m.py",
        text=TextLevel(
            pre_context="    if upstream_only_flag:",
            new_code="        handle_flag()",
            post_context="        finish_upstream_step()",
        ),
    )
    decision = should_bypass_operator_adapter([op], content)
    assert decision.bypass
    assert "edit target absent" in decision.reason


def test_insert_with_present_context_side_or_symbol_does_not_bypass():
    content = "def target_fn(x, y=1):\n    return x + y\n"
    # Even when signature changed (line text differs), target_fn is defined in content.
    op_symbol_present = InsertOperator(
        file_path="m.py",
        text=TextLevel(
            pre_context="def target_fn(x):",
            new_code="    validate(x)",
            post_context="    return x",
        ),
    )
    assert not should_bypass_operator_adapter([op_symbol_present], content).bypass

    op_keyword_only = InsertOperator(
        file_path="m.py",
        text=TextLevel(
            pre_context="return",
            new_code="    x = 1",
            post_context="",
        ),
    )
    assert not should_bypass_operator_adapter([op_keyword_only], content).bypass


def test_insert_absent_symbol_not_blocked_by_substring_match():
    content = "def keep():\n    max_val = 1\n    return max_val\n"
    op = InsertOperator(
        file_path="m.py",
        text=TextLevel(
            pre_context="x = upstream_call()",
            new_code="y = x + 1",
            post_context="return y",
        ),
    )
    decision = should_bypass_operator_adapter([op], content)
    assert decision.bypass
    assert "edit target absent" in decision.reason


@pytest.mark.parametrize("reason_type", ["existence_violation", "syntax_error"])
def test_unattributed_check_chain_failure_bypasses_operator_adapter(reason_type):
    content = "def keep():\n    return 1\n"
    op = InsertOperator(
        file_path="m.py",
        text=TextLevel(
            pre_context="def keep():",
            new_code="    return helper()",
            post_context="    return 1",
        ),
    )
    decision = should_bypass_operator_adapter(
        [op],
        content,
        per_op_reasons={"-1": [FailureReason(reason_type=reason_type, detail="err")]},
    )
    assert decision.bypass
    assert "unattributed check-chain failure" in decision.reason
    assert reason_type in decision.reason


@pytest.mark.parametrize("reason_type", ["existence_violation", "syntax_error"])
def test_operator_attributed_check_chain_failure_does_not_bypass(reason_type):
    content = "def keep():\n    return 1\n"
    op = InsertOperator(
        file_path="m.py",
        text=TextLevel(
            pre_context="def keep():",
            new_code="    unused = helper()\n    return 1",
            post_context="    return 1",
        ),
    )
    decision = should_bypass_operator_adapter(
        [op],
        content,
        per_op_reasons={
            str(op.stable_id): [
                FailureReason(
                    reason_type=reason_type,
                    detail="Variable 'unused' is not accessed",
                    items=[{"kind": "unused_binding", "line": 2, "text": "unused"}],
                )
            ]
        },
    )
    assert not decision.bypass


def test_mixed_locate_and_check_chain_failure_bypasses():
    content = "def keep():\n    return 1\n"
    op1 = InsertOperator(
        file_path="m.py",
        text=TextLevel(
            pre_context="def keep():",
            new_code="    return helper()",
            post_context="    return 1",
        ),
    )
    op2 = ReplaceOperator(
        file_path="m.py",
        text=TextLevel(
            pre_context="def keep():",
            old_code="    return 1",
            new_code="    return 2",
            post_context="",
        ),
    )
    decision = should_bypass_operator_adapter(
        [op1, op2],
        content,
        per_op_reasons={
            str(op1.stable_id): [
                FailureReason(reason_type="context_not_found", detail="missing")
            ],
            "-1": [FailureReason(reason_type="existence_violation", detail="undef")],
        },
    )
    assert decision.bypass
    assert "existence_violation" in decision.reason


def test_locate_only_failure_with_present_target_does_not_bypass():
    content = "def keep():\n    return 1\n"
    op = ReplaceOperator(
        file_path="m.py",
        text=TextLevel(
            pre_context="def keep():",
            old_code="    return 1",
            new_code="    return 2",
            post_context="",
        ),
    )
    decision = should_bypass_operator_adapter(
        [op],
        content,
        per_op_reasons={
            str(op.stable_id): [
                FailureReason(reason_type="context_ambiguous", detail="multiple")
            ]
        },
    )
    assert not decision.bypass


def test_unlocated_failing_operator_bypasses_even_in_mixed_group():
    content = "def keep():\n    return 1\n"
    located_insert = InsertOperator(
        file_path="m.py",
        text=TextLevel(
            pre_context="def keep():",
            new_code="    x = 1",
            post_context="    return 1",
        ),
    )
    unlocated_replace = ReplaceOperator(
        file_path="m.py",
        text=TextLevel(
            pre_context="def gone():",
            old_code="    missing_call()",
            new_code="    replacement_call()",
            post_context="    return 0",
        ),
    )
    decision = should_bypass_operator_adapter(
        [located_insert, unlocated_replace],
        content,
        per_op_reasons={
            str(unlocated_replace.stable_id): [
                FailureReason(reason_type="context_not_found", detail="missing")
            ]
        },
    )
    assert decision.bypass
    assert "unlocated failing operator(s) (#1)" in decision.reason


def test_failing_operator_with_region_content_does_not_bypass():
    content = "def keep():\n    return old_impl()\n"
    op = ReplaceOperator(
        file_path="m.py",
        text=TextLevel(
            pre_context="def keep():",
            old_code="    return upstream_impl()",
            new_code="    return new_impl()",
            post_context="",
        ),
    )
    decision = should_bypass_operator_adapter(
        [op],
        content,
        per_op_reasons={
            str(op.stable_id): [
                FailureReason(
                    reason_type="old_code_ast_mismatch",
                    detail="ast mismatch",
                    region_content="    return old_impl()",
                )
            ]
        },
    )
    assert not decision.bypass


def test_unlocated_move_operator_bypasses():
    from backops.core.models import MoveOperator

    content = "def keep():\n    return 1\n"
    op = MoveOperator(
        file_path="m.py",
        text=TextLevel(
            pre_context="def keep():",
            old_code="    return 1",
            new_code="    return 1",
            post_context="}",
        ),
        dest_pre_context="}",
        dest_post_context="}",
    )
    decision = should_bypass_operator_adapter(
        [op],
        content,
        per_op_reasons={
            str(op.stable_id): [
                FailureReason(reason_type="context_ambiguous", detail="multiple")
            ]
        },
    )
    assert decision.bypass
    assert "unlocated failing operator(s) (#0)" in decision.reason
