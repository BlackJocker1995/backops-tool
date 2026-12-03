"""Group repair budget: config, active timer (excluding LLM wait), and submission on expiry."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from backops.core.execution.executor import Executor
from backops.core.models import TextLevel, make_operator
from backops.core.operator_adapter.toolkit import OperatorAdapterToolkit
from shared.runner.timeout import (
    GroupRepairBudget,
    get_group_repair_budget,
    instance_timeout_scope,
)

BASE = (
    "class Service(object):\n"
    "    def run(self):\n"
    "        return 1\n"
    "\n"
    "    def clean_username(self, username):\n"
    "        return username\n"
)


def _op():
    return make_operator(
        "replace",
        file_path="mod.py",
        text=TextLevel(
            old_code="        return 1",
            new_code="        return 2",
            pre_context="def run(self):",
            post_context="    def clean_username",
        ),
    )


def _toolkit(tmp_path, budget_deadline):
    return OperatorAdapterToolkit(
        operators=[_op()],
        file_content=BASE,
        file_path="mod.py",
        executor=Executor(project_path=tmp_path),
        budget_deadline=budget_deadline,
    )


class TestConfig:
    def test_defaults(self, monkeypatch):
        monkeypatch.delenv("BACKOPS_GROUP_REPAIR_BUDGET", raising=False)
        assert get_group_repair_budget() == 300.0

    def test_env_overrides_and_disable(self, monkeypatch):
        monkeypatch.setenv("BACKOPS_GROUP_REPAIR_BUDGET", "120")
        assert get_group_repair_budget() == 120.0
        monkeypatch.setenv("BACKOPS_GROUP_REPAIR_BUDGET", "0")
        assert get_group_repair_budget() == 0.0
        monkeypatch.setenv("BACKOPS_GROUP_REPAIR_BUDGET", "junk")
        assert get_group_repair_budget() == 300.0


class TestToolkitBudget:
    def test_expired_budget_blocks_every_tool(self, tmp_path):
        toolkit = _toolkit(tmp_path, budget_deadline=time.monotonic() - 1)
        message = toolkit.edit_operator(0, {"new_code": "        return 3"})

        assert message.startswith("GROUP TIME BUDGET EXCEEDED")
        assert toolkit.budget_exceeded
        assert toolkit.blocker == "group repair budget exceeded"
        assert toolkit.terminal_output is not None
        # The rejected edit changed nothing.
        assert toolkit.get_updated_operators()[0].text.new_code == "        return 2"
        # Once expiry ended the task, later tool calls report the ended
        # session; only a first blocked report may still be saved.
        assert toolkit.viewcode() == (
            "ERROR: the task has already ended; "
            "no further edits or submissions are accepted."
        )
        assert toolkit.grep("return") == (
            "ERROR: the task has already ended; "
            "no further edits or submissions are accepted."
        )
        finish = toolkit.finish_task(summary="done", status="completed")
        assert finish == "ERROR: the task has already ended."
        assert toolkit.submitted_operators is None

    def test_expired_budget_still_accepts_valid_finish_task(self, tmp_path):
        toolkit = _toolkit(tmp_path, budget_deadline=time.monotonic() + 60)
        assert toolkit.edit_operator(0, {"new_code": "        return 3"}).startswith(
            "OK: operator #0 updated atomically."
        )
        toolkit._budget_deadline = time.monotonic() - 1
        finish = toolkit.finish_task(summary="done", status="completed")
        assert finish.startswith("GROUP OK:")
        assert toolkit.submitted_operators is not None
        assert toolkit.submitted_operators[0].text.new_code == "        return 3"
        assert not toolkit.budget_exceeded

    def test_expired_budget_with_changes_warns_once_then_allows_finish_task(
        self, tmp_path
    ):
        toolkit = _toolkit(tmp_path, budget_deadline=time.monotonic() + 60)
        toolkit.edit_operator(0, {"new_code": "        return 3"})
        toolkit._budget_deadline = time.monotonic() - 1
        warning = toolkit.viewcode()
        assert warning.startswith("GROUP BUDGET EXCEEDED")
        assert "finish_task" in warning
        assert toolkit.terminal_output is None
        finish = toolkit.finish_task(summary="done", status="completed")
        assert finish.startswith("GROUP OK:")
        assert toolkit.submitted_operators is not None

    def test_expired_budget_with_changes_terminates_on_second_non_submit_call(
        self, tmp_path
    ):
        toolkit = _toolkit(tmp_path, budget_deadline=time.monotonic() + 60)
        toolkit.edit_operator(0, {"new_code": "        return 3"})
        toolkit._budget_deadline = time.monotonic() - 1
        assert toolkit.viewcode().startswith("GROUP BUDGET EXCEEDED")
        second = toolkit.grep("return")
        assert second.startswith("GROUP TIME BUDGET EXCEEDED")
        assert toolkit.budget_exceeded
        assert toolkit.terminal_output is not None

    def test_expired_budget_terminates_when_finish_task_fails_checks(self, tmp_path):
        broken = make_operator(
            "replace",
            file_path="mod.py",
            text=TextLevel(
                old_code="        return 1",
                new_code="        return 3",
                pre_context="def absent():",
                post_context="    def clean_username",
            ),
        )
        toolkit = OperatorAdapterToolkit(
            operators=[broken],
            file_content=BASE,
            file_path="mod.py",
            executor=Executor(project_path=tmp_path),
            budget_deadline=time.monotonic() - 1,
        )
        result = toolkit.finish_task(summary="done", status="completed")
        assert result.startswith("GROUP TIME BUDGET EXCEEDED")
        assert "APPLY FAILED" in result
        assert toolkit.budget_exceeded
        assert toolkit.terminal_output is not None
        assert toolkit.submitted_operators is None

    def test_live_budget_allows_edits(self, tmp_path):
        toolkit = _toolkit(tmp_path, budget_deadline=time.monotonic() + 60)
        result = toolkit.edit_operator(0, {"new_code": "        return 3"})
        assert result.startswith("OK: operator #0 updated atomically.")
        assert not toolkit.budget_exceeded
        assert toolkit.blocker == ""

    def test_no_budget_disables_check(self, tmp_path):
        toolkit = _toolkit(tmp_path, budget_deadline=None)
        assert toolkit.edit_operator(0, {"new_code": "        return 3"}).startswith(
            "OK: operator #0 updated atomically."
        )


def test_budgeted_request_disables_retries():
    """A budgeted request must not amplify its timeout through retry layers."""
    from types import SimpleNamespace

    from shared.llm.client import _build_vllm

    provider = SimpleNamespace(name="vllm", url="http://127.0.0.1:1", api_key="EMPTY")
    budgeted = _build_vllm(provider, "some-model", request_timeout_s=300)
    assert budgeted.timeout == 300
    assert budgeted.retries == 0
    assert budgeted.max_retries == 0
    unbudgeted = _build_vllm(provider, "some-model")
    assert unbudgeted.retries == 3


class TestActiveBudgetAndRequestClamping:
    def test_llm_wait_does_not_burn_active_budget(self):
        now = [100.0]
        budget = GroupRepairBudget(active_budget_seconds=300.0, clock=lambda: now[0])
        now[0] += 10.0
        with budget.pause_for_llm():
            now[0] += 500.0
            assert not budget.expired()
        assert budget.active_elapsed() == 10.0
        assert not budget.expired()
        now[0] += 295.0
        assert budget.expired()
        assert budget.remaining_request_timeout(cap=300.0) == 0.0

    def test_remaining_request_timeout_clamps_to_wall_and_instance(self):
        now = [100.0]
        with instance_timeout_scope(timeout_seconds=10.0):
            budget = GroupRepairBudget(
                active_budget_seconds=300.0,
                wall_deadline=150.0,
                clock=lambda: now[0],
            )
            clamped = budget.remaining_request_timeout(cap=300.0)
            assert clamped is not None and 0 < clamped <= 10.0
        budget_wall = GroupRepairBudget(
            active_budget_seconds=300.0,
            wall_deadline=125.0,
            clock=lambda: now[0],
        )
        assert budget_wall.remaining_request_timeout(cap=300.0) == 25.0

    def test_zero_remaining_timeout_aborts_before_request(self):
        from shared.llm.runtime import SequentialToolModel, ToolRunState

        class DummyModel(SequentialToolModel):
            def response(self, *args, **kwargs):
                return super().response(*args, **kwargs)

        model = DummyModel()
        model.run_state = ToolRunState(request_timeout_fn=lambda: 0.0)
        with pytest.raises(TimeoutError, match="before model request"):
            model.response(run_response=SimpleNamespace(metrics=None))


def test_operator_adapter_does_not_limit_llm_inference_time(tmp_path, monkeypatch):
    """OperatorAdapter pauses local active budget during LLM wait without timing out inference."""
    from backops.core.models import FailureReason
    from backops.core.operator_adapter.agent import OperatorAdapter
    from shared.llm.client import AgentRunOutcome
    from shared.llm.usage import TokenUsage

    captured: dict[str, object] = {}

    def fake_invoke(self, *, system_message, toolkit, prompt, **kwargs):
        captured["kwargs"] = kwargs
        captured["toolkit"] = toolkit
        return AgentRunOutcome(output="", usage=TokenUsage(), tool_calls=0)

    monkeypatch.setattr(OperatorAdapter, "_invoke_agent", fake_invoke)
    adapter = OperatorAdapter(SimpleNamespace(name="vllm", url="http://127.0.0.1:1"))
    op = _op()
    with instance_timeout_scope(timeout_seconds=1800.0):
        adapter.repair_group(
            operators=[op],
            file_content=BASE,
            per_op_reasons={
                str(op.stable_id): [
                    FailureReason(
                        reason_type="context_not_found", detail="context not found"
                    )
                ]
            },
            executor=Executor(project_path=tmp_path),
        )

    kwargs = captured["kwargs"]
    assert "request_timeout_s" not in kwargs
    assert "request_timeout_fn" not in kwargs
    assert kwargs["pause_for_llm"] is not None
    assert captured["toolkit"]._budget._wall_deadline is None
