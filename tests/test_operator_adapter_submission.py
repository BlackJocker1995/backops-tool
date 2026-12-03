"""Atomic OperatorAdapter edits and explicit current-candidate submission through the real agent loop."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from shared.llm.usage import TokenUsage
from tests.llm_model import ScriptedModel, tool_call

from backops.core.operator_adapter.agent import OperatorAdapter
from backops.core.operator_adapter.toolkit import OperatorAdapterToolkit
from backops.core.execution.executor import Executor
from backops.core.execution.existence import CheckerError
from backops.core.models import TextLevel, make_operator
from shared.llm.client import AgentRunOutcome

BASE = "def f():\n    return 1\n# end\n"


def operator(*, pre="def f():", post="# end", new="    return 2"):
    return make_operator(
        "replace",
        file_path="mod.py",
        text=TextLevel(
            old_code="    return 1", new_code=new, pre_context=pre, post_context=post
        ),
    )


def toolkit(operators=None, content=BASE, check=None):
    return OperatorAdapterToolkit(
        operators=[operator()] if operators is None else operators,
        file_content=content,
        file_path="mod.py",
        executor=Executor(existence_check=check),
    )


def run_script(monkeypatch, steps, *, stream=False, operators=None, check=None):
    observed = []

    model = ScriptedModel(steps=steps, observed=observed)
    monkeypatch.setattr(
        "shared.llm.client._build_llm",
        lambda *args: model,
    )
    operator_adapter = OperatorAdapter(SimpleNamespace(name="test", stream=stream))
    result = operator_adapter.repair_group(
        operators=[operator()] if operators is None else operators,
        file_content=BASE,
        per_op_reasons={},
        executor=Executor(existence_check=check),
    )
    return operator_adapter, result, observed


def test_exposed_tools():
    kit = toolkit()
    assert set(kit.functions) == {
        "view_diff",
        "viewcode",
        "grep",
        "edit_operator",
        "finish_task",
    }


def test_related_fields_are_validated_together():
    content = "def f():\n    old = 1\n    new = 2\n    return new\n"
    op = make_operator(
        "replace",
        file_path="mod.py",
        text=TextLevel(
            old_code="    old = 1",
            new_code="    old = 3",
            pre_context="def f():",
            post_context="    return new",
        ),
    )
    kit = toolkit([op], content)
    before = kit.get_updated_operators()
    # The proposed context overlaps the old target until old_code changes too.
    assert "overlaps old_code" in kit.edit_operator(
        0, {"pre_context": "def f():\n    old = 1"}
    )
    assert kit.get_updated_operators() == before
    response = kit.edit_operator(
        0,
        {
            "pre_context": "def f():\n    old = 1",
            "old_code": "    new = 2",
            "new_code": "    new = 3",
        },
    )
    assert response.startswith("OK") and "lands at lines" in response
    assert kit.finish_task().startswith("GROUP OK")
    assert op.text.old_code == "    old = 1"


def test_invalid_edit_changes_no_fields():
    kit = toolkit()
    before = kit.get_updated_operators()
    assert kit.edit_operator(
        0, {"new_code": "    return 3", "post_context": "absent"}
    ).startswith("ERROR")
    assert kit.get_updated_operators() == before
    assert not kit.has_changes


def test_operator_identity_type_scope_and_nonexistent_fields_are_not_editable():
    kit = toolkit()
    before = kit.get_updated_operators()
    for field in ["file_path", "op_type", "stable_id", "signature", "dest_pre_context"]:
        assert kit.edit_operator(0, {field: "other"}).startswith("ERROR")
    assert kit.get_updated_operators() == before


def test_move_block_updates_must_agree():
    op = make_operator(
        "move",
        file_path="mod.py",
        text=TextLevel(
            old_code="value = 1", new_code="value = 1", pre_context="# begin"
        ),
        dest_pre_context="# end",
        dest_post_context="# final",
    )
    kit = toolkit([op], "# begin\nvalue = 1\n# end\n# final\n")
    before = kit.get_updated_operators()
    assert "must agree" in kit.edit_operator(
        0, {"old_code": "value = 2", "new_code": "value = 3"}
    )
    assert kit.get_updated_operators() == before


def test_predecessor_view_matches_context_validation_content():
    content = "# begin\n# end\n"
    first = make_operator(
        "insert",
        file_path="mod.py",
        text=TextLevel(
            new_code="first = 1", pre_context="# begin", post_context="# end"
        ),
    )
    second = make_operator(
        "insert",
        file_path="mod.py",
        text=TextLevel(
            new_code="second = 2", pre_context="# begin", post_context="# end"
        ),
    )
    kit = toolkit([first, second], content)
    assert "first = 1" not in kit.viewcode()
    assert "first = 1" in kit.viewcode(op_index=1)
    assert kit.edit_operator(1, {"pre_context": "first = 1"}).startswith("OK")
    assert "second = 2" not in kit.viewcode(op_index=1)
    assert kit.viewcode(path="other.py", op_index=1).startswith("ERROR")


def test_predecessor_view_explains_skipped_failure_and_noop():
    unchanged = operator(new="    return 1")
    broken = operator(pre="def absent():")
    kit = toolkit([broken, unchanged, operator()])
    response = kit.viewcode(op_index=2)
    assert "1 failed and 1 no-op" in response
    assert "return 1" in response


def test_cheap_feedback_does_not_accept_a_valid_candidate():
    kit = toolkit()
    assert "merged result parses" in kit.edit_operator(0, {"new_code": "    return 3"})
    assert kit.submitted_operators is None
    kit.edit_operator(0, {"old_code": "    return 999"})
    assert kit.finish_task().startswith("APPLY FAILED")
    assert kit.submitted_operators is None
    assert kit.terminal_output is None


def test_unchanged_noops_can_be_explicitly_submitted_but_edited_noops_cannot():
    unedited = toolkit([operator(new="    return 1")])
    assert unedited.finish_task().startswith("GROUP OK")
    edited = toolkit()
    edited.edit_operator(0, {"new_code": "    return 1"})
    assert "CoverageRegression" in edited.finish_task()
    assert edited.submitted_operators is None
    assert edited.terminal_output is None


def test_rejected_submissions_are_feedback_not_argument_retries(monkeypatch):
    monkeypatch.setattr("backops.core.operator_adapter.agent._TOOL_CALLS_PER_OP", 10)
    stream = False
    steps = [[tool_call("finish_task", {})] for _ in range(7)]
    steps.append(
        [
            tool_call(
                "edit_operator",
                {"op_index": 0, "changes": {"pre_context": "def f():"}},
            )
        ]
    )
    operator_adapter, result, observed = run_script(
        monkeypatch, steps, stream=stream, operators=[operator(pre="def absent():")]
    )
    assert result.error is None
    assert result.summary.startswith("Auto-submitted")
    assert result.operators[0].text.pre_context == "def f():"
    assert len(observed) == len(steps)
    assert operator_adapter.token_usage > 0
    feedback = [msg for msg in observed[-1] if msg.role == "tool"]
    assert sum("APPLY FAILED" in str(msg.content) for msg in feedback) == 7


def test_multiple_edits_and_submission_in_one_turn_execute_in_order(monkeypatch):
    status = "completed"
    steps = [
        [
            tool_call(
                "edit_operator",
                {"op_index": 0, "changes": {"new_code": "    return 3"}},
            ),
            tool_call(
                "edit_operator",
                {"op_index": 0, "changes": {"new_code": "    return 4"}},
            ),
            tool_call("finish_task", {"status": status, "summary": "Intent reviewed."}),
            tool_call(
                "edit_operator",
                {"op_index": 0, "changes": {"new_code": "    return 5"}},
            ),
        ]
    ]
    _, result, observed = run_script(monkeypatch, steps)
    assert result.operators[0].text.new_code == "    return 4"
    assert len(observed) == 1
    assert (result.error is None) == (status == "completed")
    if status == "blocked":
        assert result.error == "blocked: Intent reviewed."


def test_syntax_and_existence_failures_can_be_repaired_before_submission(monkeypatch):
    monkeypatch.setattr("backops.core.operator_adapter.agent._TOOL_CALLS_PER_OP", 10)
    calls = []

    class Check:
        root = None

        def supports(self, path):
            return True

        def violations(self, path, base, updated, **kwargs):
            assert "def broken(:" not in updated
            calls.append(updated)
            return (
                [("undefined_name", 2, "missing is undefined")]
                if "missing" in updated
                else []
            )

    steps = [
        [
            tool_call(
                "edit_operator",
                {"op_index": 0, "changes": {"new_code": "def broken(:"}},
            )
        ],
        [tool_call("finish_task", {})],
        [
            tool_call(
                "edit_operator",
                {"op_index": 0, "changes": {"new_code": "    return missing"}},
            )
        ],
        [tool_call("finish_task", {})],
        [
            tool_call(
                "edit_operator",
                {"op_index": 0, "changes": {"new_code": "    return 3"}},
            )
        ],
    ]
    _, result, observed = run_script(monkeypatch, steps, check=Check())
    assert result.error is None
    assert result.operators[0].text.new_code == "    return 3"
    assert len(observed) == len(steps)
    assert len(calls) == 2
    assert "AUTOMATIC POST-TURN CHECK FAILED" in str(observed[3][-1].content)
    assert "missing is undefined" in str(observed[3][-1].content)


def test_post_turn_runs_once_after_batched_edits_in_one_turn(monkeypatch):
    calls = []

    class Check:
        root = None

        def supports(self, path):
            return True

        def violations(self, path, base, updated, **kwargs):
            calls.append(updated)
            return []

    first = make_operator(
        "replace",
        file_path="mod.py",
        text=TextLevel(
            old_code="    return 1",
            new_code="    x = 2",
            pre_context="def missing():",
            post_context="# end",
        ),
    )
    second = make_operator(
        "insert",
        file_path="mod.py",
        text=TextLevel(
            new_code="    return x",
            pre_context="    x = 1",
            post_context="# end",
        ),
    )
    steps = [
        [
            tool_call(
                "edit_operator",
                {"op_index": 0, "changes": {"pre_context": "def f():"}},
            ),
            tool_call(
                "edit_operator",
                {"op_index": 1, "changes": {"pre_context": "    x = 2"}},
            ),
        ]
    ]
    _, result, observed = run_script(
        monkeypatch, steps, operators=[first, second], check=Check()
    )
    assert result.error is None
    assert result.operators[0].text.pre_context == "def f():"
    assert result.operators[1].text.pre_context == "    x = 2"
    assert len(observed) == 1
    assert len(calls) == 1


def test_no_implicit_submission_after_budget_exhaustion(monkeypatch):
    changed = True
    monkeypatch.setattr("backops.core.operator_adapter.agent._TOOL_CALL_LIMIT", 2)
    steps = (
        [
            [
                tool_call(
                    "edit_operator",
                    {"op_index": 0, "changes": {"old_code": "    return 999"}},
                )
            ]
        ]
        if changed
        else []
    )
    steps += [[tool_call("viewcode", {})] for _ in range(2 - len(steps))]
    _, result, observed = run_script(monkeypatch, steps)
    assert result.error.startswith("not_submitted:" if changed else "no_progress:")
    assert len(observed) == 2


def test_checker_error_aborts_actual_loop(monkeypatch):
    class Check:
        root = None

        def supports(self, path):
            return True

        def violations(self, *args, **kwargs):
            raise CheckerError("checker unavailable")

    with pytest.raises(CheckerError, match="checker unavailable"):
        run_script(monkeypatch, [[tool_call("finish_task", {})]], check=Check())


def test_unsubmitted_valid_edits_are_not_success(monkeypatch):
    operator_adapter = OperatorAdapter(SimpleNamespace(name="test"))

    def invoke(**kwargs):
        kwargs["toolkit"].edit_operator(0, {"new_code": "    return 3"})
        return AgentRunOutcome(output="Done", usage=TokenUsage())

    monkeypatch.setattr(operator_adapter, "_invoke_agent", invoke)
    result = operator_adapter.repair_group(
        operators=[operator()],
        file_content=BASE,
        per_op_reasons={},
        executor=Executor(),
    )
    assert result.error.startswith("not_submitted:")
    assert result.operators[0].text.new_code == "    return 3"


def test_edits_only_run_cheap_checks_and_submission_runs_existence():
    calls = []

    class Check:
        root = None

        def supports(self, path):
            return True

        def violations(self, path, base, updated, **kwargs):
            calls.append((base, updated))
            return []

    kit = toolkit(check=Check())
    kit.edit_operator(0, {"new_code": "    return 3"})
    kit.edit_operator(0, {"new_code": "    return 4"})
    assert not calls
    assert kit.finish_task().startswith("GROUP OK")
    assert calls == [(BASE, "def f():\n    return 4\n# end\n")]


def test_blocked_completion_requires_evidence_and_accepts_no_candidate():
    kit = toolkit()
    assert kit.finish_task(status="blocked").startswith("ERROR")
    assert kit.terminal_output is None
    assert kit.finish_task(
        status="blocked", summary="Required symbol absent in the target source."
    ).startswith("Repair blocked:")
    assert kit.submitted_operators is None
    assert kit.edit_operator(0, {"new_code": "    return 3"}).startswith("ERROR")


@pytest.mark.parametrize(
    "content,status", [(BASE, "applied_to_candidate"), (None, "no_op")]
)
def test_delete_file_does_not_claim_static_checks_ran(content, status):
    operator = make_operator("delete_file", file_path="mod.py", text=TextLevel())
    result = Executor().check_operator(content, operator)
    assert result.ok
    assert result.check_status == "not_required"
    record = result.applications[str(operator.stable_id)]
    assert (record.location_method, record.status) == ("file_operation", status)
    kit = OperatorAdapterToolkit(
        operators=[operator],
        file_content=content,
        file_path="mod.py",
        executor=Executor(),
    )
    feedback = kit.finish_task()
    assert "Group static checks: not_required" in feedback
    assert "Submitted." in feedback


def test_edit_and_failed_submission_show_current_states_without_accepting():
    first = operator(new="    return 3")
    missing = make_operator(
        "insert",
        file_path="mod.py",
        text=TextLevel(
            new_code="    extra = 3",
            pre_context="absent_context()",
            post_context="# end",
        ),
    )
    kit = toolkit([first, missing])
    edit_feedback = kit.edit_operator(0, {"new_code": "    return 4"})
    failed_submission = kit.finish_task()
    for feedback in (edit_feedback, failed_submission):
        assert "Group static checks: not run" in feedback
        assert "context match (exact text); applied to candidate" in feedback
        assert "none recorded; not applied to candidate" in feedback
    assert kit.submitted_operators is None
    feedback = kit.edit_operator(1, {"pre_context": "    return 4"})
    assert "Group static checks: not run" in feedback
    assert "not applied to candidate" not in feedback
    assert kit.submitted_operators is None
    submitted = kit.finish_task()
    assert "GROUP OK" in submitted
    assert "Group static checks: passed" in submitted
    assert kit.submitted_operators is not None


def test_structured_blocked_report_through_agent_tool_call(monkeypatch):
    finding = (
        "op_index=0; target_definitions: f, g; "
        "required_change: Apply validation in both target entry points.; "
        "evidence: mod.py:1 def f(), related.py:1 def g()"
    )
    _, result, _ = run_script(
        monkeypatch,
        [
            [
                tool_call(
                    "finish_task",
                    {
                        "status": "blocked",
                        "summary": "The source entry point corresponds to two target entry points.",
                        "adaptation_findings": finding,
                    },
                )
            ]
        ],
    )
    assert result.error.startswith("blocked:")
    assert result.adaptation_findings == finding
    assert (
        result.summary
        == "The source entry point corresponds to two target entry points."
    )


@pytest.mark.parametrize("expire_before_report", [False, True])
def test_blocked_report_survives_expired_budget_without_accepting_edits(
    expire_before_report,
):
    failing = operator(pre="def absent():")
    kit = toolkit([failing])
    kit.edit_operator(0, {"new_code": "    return 3"})
    kit._budget_deadline = -1
    if expire_before_report:
        assert "BUDGET EXCEEDED" in kit.finish_task()
    findings_text = (
        "op_index=0; target_definitions: f, g; "
        "required_change: Update both entry points.; "
        "evidence: mod.py:1 def f()"
    )
    response = kit.finish_task(
        status="blocked",
        summary="Both target entry points require edits.",
        adaptation_findings=findings_text,
    )
    assert response.startswith("Repair blocked:")
    assert kit.budget_exceeded
    assert kit.submitted_operators is None
    assert kit.summary == "Both target entry points require edits."
    assert kit.adaptation_findings == findings_text
    assert kit.edit_operator(0, {"new_code": "    return 4"}).startswith("ERROR")
    assert kit.finish_task().startswith("ERROR")
    assert kit.get_updated_operators()[0].text.new_code == "    return 3"
    assert kit.summary == "Both target entry points require edits."
    assert kit.blocker == kit.summary


def test_exception_after_blocked_report_retains_findings(monkeypatch):
    adapter = OperatorAdapter(SimpleNamespace(name="test"))
    findings_text = (
        "op_index=0; target_definitions: f, g; "
        "required_change: Update both entry points.; "
        "evidence: mod.py:1 def f()"
    )

    def invoke(**kwargs):
        kwargs["toolkit"].finish_task(
            status="blocked",
            summary="Required edits span two entry points.",
            adaptation_findings=findings_text,
        )
        raise RuntimeError("response transport failed")

    monkeypatch.setattr(adapter, "_invoke_agent", invoke)
    result = adapter.repair_group(
        operators=[operator()],
        file_content=BASE,
        per_op_reasons={},
        executor=Executor(),
    )
    assert result.error == "response transport failed"
    assert result.summary == "Required edits span two entry points."
    assert result.adaptation_findings == findings_text


def test_completed_report_rejects_adaptation_findings():
    kit = toolkit()
    response = kit.finish_task(
        status="completed",
        summary="Done.",
        adaptation_findings="Some findings.",
    )
    assert response.startswith("ERROR")
    assert kit.terminal_output is None
    assert kit.adaptation_findings == ""


def test_base_viewcode_warns_about_unedited_base_after_operator_edits():
    kit = toolkit()
    assert "UNEDITED base" not in kit.viewcode()

    edit_reply = kit.edit_operator(0, {"new_code": "    return 3"})
    assert "do not call viewcode to inspect edits" in edit_reply

    base_view = kit.viewcode()
    assert "UNEDITED base" in base_view
    assert "pending edit_operator changes are NOT shown here" in base_view
    assert "return 3" not in base_view


def test_syntax_error_edit_verdict_includes_merged_context():
    kit = toolkit()
    reply = kit.edit_operator(0, {"new_code": "    return ("})
    assert "WARNING: the merged result no longer parses" in reply
    assert "Merged context around line 1:" in reply
    assert "      1 | def f():" in reply
    assert "      2 |     return (" in reply
    assert "      3 | # end" in reply


def test_group_tool_call_limit_scales_by_operator_count_and_caps():
    from backops.core.operator_adapter.agent import _group_tool_call_limit

    assert _group_tool_call_limit(1) == 5
    assert _group_tool_call_limit(2) == 10
    assert _group_tool_call_limit(3) == 15
    assert _group_tool_call_limit(5) == 15
