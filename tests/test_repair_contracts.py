"""Behavioral regressions for prompt/tool completion and evidence contracts."""

from __future__ import annotations

from types import SimpleNamespace

from shared.llm.usage import TokenUsage

from backops.core.operator_adapter.agent import OperatorAdapter
from backops.core.operator_adapter.context_builder import _symbol_diff_excerpt
from backops.core.operator_adapter.toolkit import OperatorAdapterToolkit
from backops.core.execution.executor import Executor
from backops.core.models import TextLevel, make_operator
from shared.llm.client import AgentRunOutcome


def operator():
    return make_operator(
        "replace",
        file_path="mod.py",
        text=TextLevel(
            old_code="    return 1",
            new_code="    return 2",
            pre_context="def f():",
            post_context="# end",
        ),
    )


def simulated_session(action, *, error=False):
    def invoke(**kwargs):
        if error:
            raise RuntimeError("provider down")
        action(kwargs["toolkit"])
        return AgentRunOutcome(output="Session ended", usage=TokenUsage())

    return invoke


def test_operator_adapter_completion_requires_verified_candidate():
    toolkit = OperatorAdapterToolkit(
        operators=[operator()],
        file_content="def f():\n    return 1\n# end\n",
        file_path="mod.py",
        executor=Executor(),
    )
    assert toolkit.finish_task(
        "Adapted the return value; static checks passed."
    ).startswith("GROUP OK")
    assert toolkit.submitted_operators is not None
    assert "static checks" in toolkit.summary


def test_operator_adapter_blocker_does_not_submit_current_candidate(monkeypatch):
    operator_adapter = OperatorAdapter(SimpleNamespace(name="test"))

    def action(toolkit):
        toolkit.edit_operator(0, {"new_code": "    return 3"})
        toolkit.finish_task(
            status="blocked",
            summary="The candidate does not satisfy the required behavior.",
        )

    monkeypatch.setattr(operator_adapter, "_invoke_agent", simulated_session(action))
    result = operator_adapter.repair_group(
        operators=[operator()],
        file_content="def f():\n    return 1\n",
        per_op_reasons={},
        executor=Executor(),
    )
    assert result.error.startswith("blocked:")
    assert result.operators[0].text.new_code == "    return 3"
    assert "required behavior" in result.summary


def test_historical_excerpt_keeps_relevant_changed_symbol_after_large_unrelated_hunk():
    diff = "\n".join(
        [
            "diff --git a/mod.py b/mod.py",
            "--- a/mod.py",
            "+++ b/mod.py",
            "@@ -1,80 +1,80 @@",
            *[f"+unrelated_{i} = 1" for i in range(80)],
            "@@ -90,2 +90,2 @@",
            "-def removed():",
            "+def relevant():",
            "     pass",
        ]
    )
    excerpt = "\n".join(_symbol_diff_excerpt(diff, "relevant", 12))
    assert "+def relevant():" in excerpt
    assert "unrelated_" not in excerpt
    assert _symbol_diff_excerpt(diff, "not_present", 12) == []


def test_large_relevant_hunk_is_cropped_around_changed_symbol():
    diff = "\n".join(
        [
            "diff --git a/mod.py b/mod.py",
            "--- a/mod.py",
            "+++ b/mod.py",
            "@@ -1,80 +1,80 @@",
            *[f" context_{i}" for i in range(80)],
            "+def relevant():",
            "     pass",
        ]
    )
    excerpt = _symbol_diff_excerpt(diff, "relevant", 12)
    assert len(excerpt) <= 12
    assert "+def relevant():" in excerpt
    assert "... (partial hunk excerpt)" in excerpt
