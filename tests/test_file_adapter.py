"""Unified FileAdapter scope, validation, and bounded completion behavior."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from shared.llm.usage import TokenUsage
from tests.llm_model import ScriptedModel, tool_call

from backops.core.file_adapter.agent import FileAdapter
from backops.core.file_adapter.tools import FileAdapterToolkit, _read_tree
from backops.core.file_adapter.prompts import build_file_adapter_user_prompt
from backops.core.execution.existence import CheckerError
from backops.core.models import (
    FileAdapterContext,
    InsertOperator,
    ReplaceOperator,
    TextLevel,
)
from backops.runner.pipeline import BackopsPipeline
from shared.llm.client import create_tool_agent, run_agent_sync


def test_prompt_carries_original_diagnostics_and_execution_results(tmp_path: Path):
    op1 = ReplaceOperator(
        file_path="foo.py",
        text=TextLevel(
            old_code="bad_code()",
            new_code="good_code()",
            pre_context="before",
            post_context="after",
        ),
    )
    op2 = InsertOperator(
        file_path="foo.py",
        text=TextLevel(
            new_code="def helper(): pass",
            pre_context="class Bar:",
            post_context="",
        ),
    )

    context = FileAdapterContext(
        project_path=tmp_path,
        file_path="foo.py",
        original_content="before\nbad_code()\nafter\n",
        current_content="before\nbad_code()\nafter\nalready_applied()\n",
        skipped_operators=[op1, op2],
        routing_reason="edit target absent: operator #1's old_code has no presence in this file",
        repair_attempted=True,
        skip_reasons={
            str(op1.stable_id): "syntax_error",
            str(op2.stable_id): "missing_symbol",
        },
        upstream_patch="--- a/foo.py\n+++ b/foo.py\n@@ -1 +1 @@\n-bad_code()\n+good_code()\n",
        commit_message="Fix security bypass in foo authentication",
    )

    std_prompt = build_file_adapter_user_prompt(context)
    assert "PIPELINE ROUTING HINT" in std_prompt
    assert "edit target absent: operator #1's old_code" in std_prompt
    assert "PREVIOUS EXECUTION RESULTS" in std_prompt
    assert "No edits from that attempt were applied" in std_prompt
    assert "INITIAL GROUP FAILURE REASONS" in std_prompt
    assert "syntax_error" in std_prompt and "missing_symbol" in std_prompt
    assert "ALREADY APPLIED CHANGES" in std_prompt
    assert "+already_applied()" in std_prompt
    assert "ORIGINAL OPERATORS" in std_prompt
    assert "UPSTREAM PATCH" in std_prompt
    assert "REPAIR ATTEMPT" not in std_prompt
    assert "uncommitted_candidate" not in std_prompt


def scripted_model(steps, observed):
    return ScriptedModel(steps=steps, observed=observed)


@pytest.mark.parametrize("mode", ["create", "corresponding_file"])
def test_missing_file_routes_keep_existing_baseline(tmp_path, mode):
    from backops.core.models import FileAdapterResult, CodeSnapshot
    from backops.runner.run_state import GroupTelemetry as _GroupTelemetry
    from shared.llm.usage import TokenUsage

    primary = "missing.py" if mode == "create" else "existing.py"
    if mode == "corresponding_file":
        (tmp_path / primary).write_text("value = 1\n")
    expected = FileAdapterResult(
        success=True,
        target_path=primary,
        files={primary: "value = 2\n"},
    )
    from backops.core.operator_extraction.file_list import build_patch_file_list

    pipeline = BackopsPipeline(SimpleNamespace(name="test"), "test", tmp_path)
    pipeline._resolved_patch = (
        "--- /dev/null\n+++ b/missing.py\n@@ -0,0 +1 @@\n+value = 2\n"
        if mode == "create"
        else "--- a/missing.py\n+++ b/missing.py\n@@ -1 +1 @@\n-value = 1\n+value = 2\n"
    )
    pipeline._file_list = build_patch_file_list(pipeline._resolved_patch)
    pipeline._file_adapter = SimpleNamespace(
        rewrite=lambda *args, **kwargs: expected, token_usage_details=TokenUsage()
    )
    telemetry = _GroupTelemetry()
    result = pipeline._recover_missing_file("missing.py", [], telemetry=telemetry)
    assert result is expected
    base = CodeSnapshot(files={})
    current = CodeSnapshot(files={})
    merged = pipeline._merge_file_adapter_result(result, base, current)
    assert merged.files == {primary: "value = 2\n"}
    assert base.files[primary] == ("" if mode == "create" else "value = 1\n")
    diff = pipeline._render_patch(base.files, merged.files, list(merged.files))
    assert f"+++ b/{primary}" in diff
    if mode == "create":
        assert "--- /dev/null" in diff
    else:
        assert f"--- a/{primary}" in diff


SUBMIT = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


@pytest.fixture
def toolkit(tmp_path):
    kits = []

    def create(path="mod.py", **kwargs):
        kit = FileAdapterToolkit(tmp_path, path, **kwargs)
        kits.append(kit)
        return kit

    yield create
    for kit in kits:
        kit.close()


class Check:
    root = None

    def invalidate(self):
        pass

    def supports(self, path):
        return True

    def violations(self, *args, **kwargs):
        return []


def context(tmp_path, **kwargs):
    return FileAdapterContext(
        project_path=tmp_path,
        file_path="mod.py",
        original_content="value = 1\n",
        current_content="value = 2\n",
        **kwargs,
    )


def simulated_session(action):
    from shared.llm.client import AgentRunOutcome

    def invoke(**kwargs):
        action(kwargs["toolkit"])
        return AgentRunOutcome(output="Session ended", usage=TokenUsage())

    return invoke


def test_one_bash_tool_configuration(tmp_path, toolkit):
    pipeline = BackopsPipeline(SimpleNamespace(name="test"), "test", tmp_path)
    assert type(pipeline._file_adapter) is FileAdapter
    kit = toolkit()
    assert list(kit.functions) == ["bash", "view_diff", "finish_task"]


def test_invalid_target_is_rejected(tmp_path):
    for path in ["../outside.py", ".git/config", "/tmp/outside.py"]:
        with pytest.raises(ValueError, match="Invalid FileAdapter target"):
            FileAdapterToolkit(tmp_path, path)


def test_standard_commands_read_multiple_files_and_edit_private_copy(tmp_path, toolkit):
    (tmp_path / "mod.py").write_text("value = 1\n")
    (tmp_path / "helper.py").write_text("other = 2\n")
    kit = toolkit()
    read = kit.bash("cat mod.py helper.py; sed -n '1p' mod.py; grep -n other helper.py")
    assert "value = 1" in read and "other = 2" in read
    assert "<returncode>0</returncode>" in read
    kit.bash("sed -i 's/1/3/' mod.py")
    assert "value = 3" in kit.bash("cat mod.py")
    assert (tmp_path / "mod.py").read_text() == "value = 1\n"
    assert kit.finish_task(summary="Updated mod.py").startswith("Finished.")
    assert kit.accepted_files[kit.target_path()] == "value = 3\n"
    assert kit.validation_succeeded()


def test_python_edits_are_collected_without_declared_paths(tmp_path, toolkit):
    (tmp_path / "mod.py").write_text("value = 1\n")
    calls = []

    class CallableCheck(Check):
        def violations(self, path, base, content, **kwargs):
            assert (tmp_path / "mod.py").read_text() == "value = 2\n"
            calls.append((path, base))
            return []

    kit = toolkit(existence_check=CallableCheck())
    kit.bash(
        "python3 - <<'CODE'\nfrom pathlib import Path\nPath('mod.py').write_text('value = 2\\n')\nCODE"
    )
    assert not calls
    assert kit.finish_task().startswith("Finished.")
    assert dict(calls) == {"mod.py": "value = 1\n"}
    assert kit.accepted_files == {"mod.py": "value = 2\n"}
    assert (tmp_path / "mod.py").read_text() == "value = 1\n"


def test_out_of_scope_command_restores_all_its_changes(tmp_path, toolkit):
    (tmp_path / "mod.py").write_text("value = 1\n")
    (tmp_path / "helper.py").write_text("other = 1\n")
    kit = toolkit()
    kit.bash("sed -i 's/1/2/' mod.py")
    result = kit.bash(
        "sed -i 's/2/3/' mod.py; sed -i 's/1/2/' helper.py; mkdir added; echo x > added/new.py"
    )
    assert result.startswith("ERROR: only mod.py may be edited")
    assert (kit.work / "mod.py").read_text() == "value = 2\n"
    assert (kit.work / "helper.py").read_text() == "other = 1\n"
    assert not (kit.work / "added").exists()
    assert kit.finish_task().startswith("Finished.")


@pytest.mark.parametrize(
    "script",
    ["mkdir .git; echo bad > .git/config"],
)
def test_unsupported_path_changes_restore_the_command(tmp_path, toolkit, script):
    (tmp_path / "mod.py").write_text("value = 1\n")
    kit = toolkit()
    assert kit.bash(script).startswith("ERROR:")
    assert (kit.work / "mod.py").read_text() == "value = 1\n"
    assert not (kit.work / ".git").exists()


def test_syntax_failure_is_feedback_before_existence(tmp_path, toolkit):
    (tmp_path / "mod.py").write_text("value = 1\n")

    class RaisingCheck(Check):
        def violations(self, *args, **kwargs):
            pytest.fail("existence ran on invalid syntax")

    kit = toolkit(existence_check=RaisingCheck())
    kit.bash("printf 'def broken(:\\n' > mod.py")
    assert "line 1" in kit.finish_task()
    assert kit.terminal_output is None
    kit.bash("printf 'value = 2\\n' > mod.py")
    kit._existence_check = None
    assert kit.finish_task().startswith("Finished.")


def test_existence_failure_can_be_fixed_and_resubmitted(tmp_path, toolkit):
    (tmp_path / "mod.py").write_text("value = 1\n")

    class CallableCheck(Check):
        def violations(self, path, base, content, **kwargs):
            return (
                [("undefined_name", 1, "missing is undefined")]
                if "missing" in content
                else []
            )

    kit = toolkit(existence_check=CallableCheck())
    kit.bash("printf 'value = missing\\n' > mod.py")
    assert "undefined_name" in kit.finish_task()
    assert kit.terminal_output is None
    assert (tmp_path / "mod.py").read_text() == "value = 1\n"
    kit.bash("sed -i 's/missing/2/' mod.py")
    assert kit.finish_task().startswith("Finished.")


def test_preexisting_syntax_error_remains_differential(tmp_path, toolkit):
    (tmp_path / "mod.py").write_text("def broken(:\nx = 1\n")
    kit = toolkit()
    kit.bash("sed -i 's/x = 1/x = 2/' mod.py")
    assert kit.finish_task().startswith("Finished.")


def _overwrite(path, text):
    return (
        "python3 - <<'CODE'\n"
        "from pathlib import Path\n"
        f"Path({path!r}).write_text({text!r})\n"
        "CODE"
    )


def test_noop_and_post_submit_commands_are_rejected(tmp_path, toolkit):
    (tmp_path / "mod.py").write_text("value = 1\n")
    kit = toolkit()
    assert "unchanged" in kit.finish_task()
    assert "<output>\nCOMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in kit.bash(SUBMIT)
    assert kit.terminal_output is None
    kit.bash("sed -i 's/1/2/' mod.py")
    assert kit.finish_task(summary="Updated value").startswith("Finished.")
    assert kit.bash("sed -i 's/2/3/' mod.py").startswith("ERROR:")
    assert kit.finish_task().startswith("ERROR:")
    assert kit.accepted_files[kit.target_path()] == "value = 2\n"


def test_finish_task_supports_completed_and_blocked(tmp_path, toolkit):
    (tmp_path / "mod.py").write_text("value = 1\n")
    kit = toolkit()
    kit.bash("sed -i 's/1/2/' mod.py")
    result = kit.finish_task(summary="Adapted change.")
    assert result.startswith("Finished.")
    assert kit.validation_succeeded()
    assert kit.accepted_files[kit.target_path()] == "value = 2\n"
    assert kit.summary == "Adapted change."

    blocked_kit = toolkit()
    assert blocked_kit.finish_task(status="blocked", summary="   ").startswith("ERROR:")
    blocked = blocked_kit.finish_task(
        status="blocked", summary="Required API is absent."
    )
    assert blocked == "Rewrite blocked: Required API is absent."
    assert blocked_kit.blocker == "Required API is absent."


def test_prior_subset_committed_prompt_and_no_changes_needed_result(tmp_path):
    from pydantic import ValidationError
    from backops.core.models import FileAdapterResult

    ctx = context(
        tmp_path,
        prior_subset_committed=True,
        repair_attempted=True,
        partial_repair_committed=False,
    )
    prompt = build_file_adapter_user_prompt(ctx)
    assert "deterministic passing subset was committed" in prompt
    assert "no_changes_needed" in prompt

    ok = FileAdapterResult(
        success=True,
        no_changes_needed=True,
        summary="Residual op is inapplicable on target.",
    )
    assert ok.success and ok.no_changes_needed and ok.files == {}

    for bad in (
        {"success": False, "no_changes_needed": True},
        {
            "success": True,
            "no_changes_needed": True,
            "target_path": "mod.py",
            "files": {"mod.py": "value = 2\n"},
        },
        {
            "success": True,
            "no_changes_needed": True,
            "no_corresponding_file": True,
        },
    ):
        with pytest.raises(ValidationError):
            FileAdapterResult(**bad)


def test_declare_no_changes_needed_and_unchanged_submit_guidance():
    from backops.core.file_adapter.tools import _Entry

    def make_kit(*, create_mode=False, corresponding_file_mode=False, dirty=False):
        kit = object.__new__(FileAdapterToolkit)
        kit._create_mode = create_mode
        kit._corresponding_file_mode = corresponding_file_mode
        base = {"mod.py": _Entry(0o100644, b"value = 2\n")}
        kit._base = base
        kit._state = (
            {"mod.py": _Entry(0o100644, b"value = 3\n")} if dirty else dict(base)
        )
        kit.no_changes_needed = False
        kit.summary = ""
        kit.terminal_output = None
        return kit

    kit = make_kit()
    assert "no_changes_needed" in kit._submit("")
    assert kit.finish_task(status="no_changes_needed", summary="   ").startswith(
        "ERROR:"
    )
    assert not kit.no_changes_needed
    out = kit.finish_task(
        status="no_changes_needed",
        summary="Inspected mod.py; field absent on target.",
    )
    assert out.startswith("No changes needed:")
    assert kit.no_changes_needed
    assert kit.summary == "Inspected mod.py; field absent on target."

    dirty_kit = make_kit(dirty=True)
    assert dirty_kit.finish_task(
        status="no_changes_needed", summary="reason"
    ).startswith("VERIFY FAILED:")
    assert not dirty_kit.no_changes_needed

    for flag in ({"create_mode": True}, {"corresponding_file_mode": True}):
        mode_kit = make_kit(**flag)
        assert mode_kit.finish_task(
            status="no_changes_needed", summary="reason"
        ).startswith("ERROR:")
        assert not mode_kit.no_changes_needed


@pytest.mark.parametrize("mode", ["create", "corresponding_file"])
def test_create_and_corresponding_file_select_correct_primary(tmp_path, toolkit, mode):
    (tmp_path / "real.py").write_text("value = 1\n")
    kit = toolkit(
        "nested/new.py",
        create_mode=mode == "create",
        corresponding_file_mode=mode == "corresponding_file",
    )
    if mode == "create":
        kit.bash("mkdir -p nested; printf 'value = 2\\n' > nested/new.py")
        expected = "nested/new.py"
    else:
        rejected = kit.bash("mkdir -p nested; echo x > nested/new.py")
        assert rejected.startswith("ERROR:")
        assert kit.target_path() == "nested/new.py"
        kit.bash("sed -i 's/1/2/' real.py")
        expected = "real.py"
    assert kit.target_path() == expected
    assert kit.finish_task().startswith("Finished.")
    assert kit.accepted_files[kit.target_path()] == "value = 2\n"


def test_corresponding_file_first_command_must_select_one_existing_file(
    tmp_path, toolkit
):
    (tmp_path / "a.py").write_text("a = 1\n")
    (tmp_path / "b.py").write_text("b = 1\n")
    kit = toolkit("gone.py", corresponding_file_mode=True)
    assert "exactly one existing file" in kit.bash("sed -i 's/1/2/' a.py b.py")
    assert kit.target_path() == "gone.py"
    assert (kit.work / "a.py").read_text() == "a = 1\n"
    kit.bash("sed -i 's/1/2/' a.py")
    assert kit.target_path() == "a.py"
    assert kit.bash("sed -i 's/1/2/' b.py").startswith("ERROR: only a.py may be edited")
    assert kit.finish_task().startswith("Finished.")
    assert kit.accepted_files == {"a.py": "a = 2\n"}


def test_rewrite_returns_no_corresponding_file_result(monkeypatch, tmp_path):
    (tmp_path / "real.py").write_text("value = 1\n")

    def action(kit):
        assert kit.finish_task(
            status="no_corresponding_file", summary="   "
        ).startswith("ERROR:")
        kit.finish_task(
            status="no_corresponding_file",
            summary="searched real.py; module absent on target",
        )

    file_adapter = FileAdapter(SimpleNamespace(name="test"))
    monkeypatch.setattr(file_adapter, "_invoke_agent", simulated_session(action))
    ctx = FileAdapterContext(
        project_path=tmp_path,
        file_path="gone.py",
        original_content="",
        current_content="",
        corresponding_file_mode=True,
    )
    result = file_adapter.rewrite(ctx)
    assert result.success
    assert result.no_corresponding_file
    assert result.target_path is None
    assert result.files == {}
    assert "module absent on target" in result.summary


@pytest.mark.parametrize("outcome", ["completed", "blocked", "checker_error", "error"])
def test_rewrite_disposes_private_edits_and_restores_caller(
    monkeypatch, tmp_path, outcome
):
    (tmp_path / "mod.py").write_text("value = 1\n")
    workdirs = []

    class CallableCheck(Check):
        def violations(self, *args, **kwargs):
            assert (tmp_path / "mod.py").read_text() == "value = 3\n"
            if outcome == "checker_error":
                raise CheckerError("checker unavailable")
            return []

    def action(kit):
        workdirs.append(kit.work)
        assert "value = 2" in kit.bash("cat mod.py")
        assert (tmp_path / "mod.py").read_text() == "value = 1\n"
        kit.bash("sed -i 's/2/3/' mod.py")
        if outcome == "error":
            raise RuntimeError("provider down after editing")
        if outcome == "blocked":
            kit.finish_task(status="blocked", summary="Required API is absent.")
        elif outcome in ("completed", "checker_error"):
            kit.finish_task(summary="Adapted intended change.")

    file_adapter = FileAdapter(SimpleNamespace(name="test"))
    monkeypatch.setattr(file_adapter, "_invoke_agent", simulated_session(action))
    if outcome == "checker_error":
        with pytest.raises(CheckerError, match="checker unavailable"):
            file_adapter.rewrite(context(tmp_path), existence_check=CallableCheck())
    else:
        result = file_adapter.rewrite(
            context(tmp_path), existence_check=CallableCheck()
        )
        assert result.success == (outcome == "completed")
        if result.success:
            assert result.files == {"mod.py": "value = 3\n"}
            assert "intended change" in result.summary
        if outcome == "blocked":
            assert result.error.startswith("blocked:")
    assert (tmp_path / "mod.py").read_text() == "value = 1\n"
    assert workdirs and not workdirs[0].exists()


def test_repeated_rejections_are_normal_feedback_in_actual_model_loop(
    monkeypatch, tmp_path, toolkit
):
    stream = False
    (tmp_path / "mod.py").write_text("value = 1\n")
    kit = toolkit()
    steps = [[tool_call("finish_task", {"summary": "done"})] for _ in range(7)]
    steps += [
        [tool_call("bash", {"command": "sed -i 's/1/2/' mod.py"})],
        [tool_call("finish_task", {"summary": "done"})],
    ]
    observed = []
    model = scripted_model(steps, observed)
    monkeypatch.setattr("shared.llm.client._build_llm", lambda *args: model)
    agent = create_tool_agent(
        SimpleNamespace(name="test"), "test", "Adapt", toolkit=kit
    )
    outcome = run_agent_sync(
        agent,
        "Adapt",
        stream=stream,
        tool_call_limit=12,
        completion=lambda: kit.terminal_output,
    )
    assert outcome.output.startswith("Finished.")
    assert kit.validation_succeeded()
    assert len(observed) == len(steps) == outcome.tool_calls
    feedback = [msg for msg in observed[-1] if msg.role == "tool"]
    assert sum("VERIFY FAILED" in str(msg.content) for msg in feedback) == 7


@pytest.mark.parametrize("status", ["completed", "blocked"])
def test_batched_commands_execute_in_order_and_stop_after_submission(
    monkeypatch, tmp_path, toolkit, status
):
    (tmp_path / "mod.py").write_text("value = 1\n")
    kit = toolkit()
    steps = [
        [
            tool_call("bash", {"command": "sed -i 's/1/2/' mod.py"}),
            tool_call("bash", {"command": "sed -i 's/2/3/' mod.py"}),
            tool_call(
                "finish_task",
                {"status": status, "summary": "Completed or blocked."},
            ),
            tool_call("bash", {"command": "sed -i 's/3/4/' mod.py"}),
        ]
    ]
    observed = []
    model = scripted_model(steps, observed)
    monkeypatch.setattr("shared.llm.client._build_llm", lambda *args: model)
    agent = create_tool_agent(SimpleNamespace(), "test", "Adapt", toolkit=kit)
    run_agent_sync(agent, "Adapt", completion=lambda: kit.terminal_output)
    assert len(observed) == 1
    assert (kit.work / "mod.py").read_text() == "value = 3\n"
    assert kit.validation_succeeded() == (status == "completed")


def test_repeated_rejections_stop_at_tool_budget(monkeypatch, tmp_path):
    (tmp_path / "mod.py").write_text("value = 1\n")
    observed = []
    model = scripted_model(
        [[tool_call("finish_task", {"summary": "done"})] for _ in range(3)], observed
    )
    monkeypatch.setattr("shared.llm.client._build_llm", lambda *args: model)
    monkeypatch.setattr("backops.core.file_adapter.agent._TOOL_CALL_LIMIT", 3)
    file_adapter = FileAdapter(SimpleNamespace(name="test"))
    result = file_adapter.rewrite(context(tmp_path))
    assert not result.success
    assert result.budget_exceeded
    assert "tool-call limit" in result.error
    assert len(observed) == 3
    assert file_adapter.token_usage_details.total_tokens > 0
    assert (tmp_path / "mod.py").read_text() == "value = 1\n"


@pytest.mark.parametrize(
    "payload",
    [
        {"success": True},
        {"success": True, "target_path": "mod.py", "files": {}},
        {
            "success": True,
            "target_path": "mod.py",
            "files": {"helper.py": "other = 2\n"},
        },
        {
            "success": True,
            "target_path": "mod.py",
            "files": {"mod.py": "value = 2\n", "helper.py": "other = 2\n"},
        },
        {
            "success": True,
            "target_path": "mod.py",
            "files": {"mod.py": "value = 2\n", "": "other = 2\n"},
        },
        {"success": True, "target_path": "", "files": {"helper.py": "other = 2\n"}},
        {"success": True, "target_path": "mod.py", "files": {"": "other = 2\n"}},
        {"success": False, "target_path": "mod.py", "files": {"mod.py": "value = 2\n"}},
        {"success": False, "no_corresponding_file": True},
        {
            "success": True,
            "no_corresponding_file": True,
            "target_path": "mod.py",
            "files": {"mod.py": "value = 2\n"},
        },
    ],
)
def test_result_requires_an_explicit_and_complete_submission(payload):
    from pydantic import ValidationError
    from backops.core.models import FileAdapterResult

    with pytest.raises(ValidationError):
        FileAdapterResult(**payload)


def test_file_adapter_rejects_deleted_target_file(tmp_path: Path, toolkit):
    (tmp_path / "mod.py").write_text("value = 1\n")
    kit = toolkit()
    kit.bash("rm mod.py")
    feedback = kit.finish_task(summary="Delete target")
    assert feedback.startswith("VERIFY FAILED: file deletion is unsupported")
    assert "mod.py" in feedback
    assert kit.terminal_output is None


def test_plain_model_text_is_not_a_submission(monkeypatch, tmp_path):
    from shared.llm.client import AgentRunOutcome

    (tmp_path / "mod.py").write_text("value = 1\n")
    file_adapter = FileAdapter(SimpleNamespace(name="test"))
    monkeypatch.setattr(
        file_adapter,
        "_invoke_agent",
        lambda **kwargs: AgentRunOutcome(
            output="Finished successfully", usage=TokenUsage()
        ),
    )
    result = file_adapter.rewrite(context(tmp_path))
    assert not result.success
    assert not result.files and result.target_path is None
    assert result.summary == ""
    assert result.error == "No FileAdapter submission was accepted."


def test_toolkit_places_temp_tree_inside_task_dir(monkeypatch, tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "mod.py").write_text("value = 1\n")
    task_root = tmp_path / "task"
    monkeypatch.setenv("BACKOPS_TASK_DIR", str(task_root))
    with FileAdapterToolkit(workspace, "mod.py") as kit:
        assert kit.work.is_relative_to(task_root / "tmp")


def test_read_tree_reuses_stat_unchanged_entries_and_rereads_changes(tmp_path: Path):
    root = tmp_path / "tree"
    (root / "sub").mkdir(parents=True)
    target = root / "sub" / "a.py"
    target.write_bytes(b"x = 1\n")
    link = root / "link.txt"
    link.symlink_to("sub/a.py")

    stats = {}
    first = _read_tree(root, stats=stats)
    assert first["link.txt"].data == b"sub/a.py"

    second = _read_tree(root, first, stats)
    assert second == first
    assert second["sub/a.py"] is first["sub/a.py"]
    assert second["link.txt"] is first["link.txt"]

    target.write_bytes(b"x = 22\n")
    third = _read_tree(root, second, stats)
    assert third["sub/a.py"].data == b"x = 22\n"

    target.unlink()
    (root / "new.py").write_bytes(b"y = 3\n")
    fourth = _read_tree(root, third, stats)
    assert "sub/a.py" not in fourth and "sub/a.py" not in stats
    assert fourth["new.py"].data == b"y = 3\n"
    assert fourth["link.txt"] is third["link.txt"]


def _init_git_repo_with_history(repo: Path) -> tuple[str, str]:
    import subprocess

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), *args],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    repo.mkdir(parents=True, exist_ok=True)
    git("init", "-q")
    git("config", "user.name", "Tester")
    git("config", "user.email", "tester@example.com")
    (repo / "mod.py").write_text("target = 1\n")
    (repo / "other.py").write_text("target_helper = 1\n")
    git("add", "--all")
    git("-c", "commit.gpgsign=false", "commit", "-qm", "secret target ancestor")
    target_commit = git("rev-parse", "HEAD")

    (repo / "secret_backport.txt").write_text("SECRET_BACKPORT\n")
    git("add", "secret_backport.txt")
    git("-c", "commit.gpgsign=false", "commit", "-qm", "gold target fix")

    git("checkout", "--orphan", "upstream")
    git("rm", "-rf", "--quiet", ".")
    (repo / "mod.py").write_text("upstream = 'old'\n")
    (repo / "other.py").write_text("upstream_helper = 42\n")
    git("add", "--all")
    git("-c", "commit.gpgsign=false", "commit", "-qm", "upstream base")
    (repo / "mod.py").write_text("upstream = 'new'\n")
    git("add", "mod.py")
    git("-c", "commit.gpgsign=false", "commit", "-qm", "Fix security issue in mod")
    source_commit = git("rev-parse", "HEAD")

    git("checkout", "--detach", target_commit)
    return target_commit, source_commit


def test_prompt_includes_git_refs_when_present(tmp_path: Path):
    without_refs = build_file_adapter_user_prompt(context(tmp_path))
    assert "GIT REPOSITORY REFS" not in without_refs

    with_refs = build_file_adapter_user_prompt(
        context(tmp_path), git_refs=("target-now", "source-old", "source-new")
    )
    assert "GIT REPOSITORY REFS" in with_refs
    assert "target-now" in with_refs
    assert "source-old" in with_refs
    assert "source-new" in with_refs
    assert "git show source-old:<path>" in with_refs


def test_isolated_git_tree_tracking_ignores_root_git_and_preserves_refs(
    tmp_path: Path,
):
    import shutil
    import subprocess
    from backops.core.file_adapter.tools import _restore_tree
    from shared.runner.isolated_git import init_isolated_git_workspace

    repo = tmp_path / "repo"
    _target_commit, source_commit = _init_git_repo_with_history(repo)
    work = tmp_path / "work"
    shutil.copytree(repo, work, symlinks=True, ignore=shutil.ignore_patterns(".git"))
    (work / "mod.py").write_text("target = 2\n")

    refs = init_isolated_git_workspace(
        repo,
        work,
        "HEAD",
        source_commit=source_commit,
        source_commit_message="Fix security issue in mod",
    )
    assert refs == ("target-now", "source-old", "source-new")
    assert not (work / ".git/objects/info/alternates").exists()

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(work), *args],
            check=True,
            capture_output=True,
            text=True,
        ).stdout

    git("fsck", "--full")
    commits = git("rev-list", "--all", "--oneline").strip().splitlines()
    assert len(commits) == 3
    all_log = git("log", "--all", "--format=%s")
    assert "secret target ancestor" not in all_log
    assert "gold target fix" not in all_log
    assert "Fix security issue in mod" in all_log
    assert "secret_backport.txt" not in git("rev-list", "--all", "--objects")
    assert git("show", "source-old:other.py") == "upstream_helper = 42\n"
    assert git("show", "source-new:mod.py") == "upstream = 'new'\n"
    assert "+target = 2" in git("diff")

    base = _read_tree(work, ignore_root_git=True)
    assert not any(path == ".git" or path.startswith(".git/") for path in base)
    assert base["mod.py"].data == b"target = 2\n"

    (work / "other.py").write_text("tampered\n")
    _restore_tree(work, base, ignore_root_git=True)
    assert (work / "other.py").read_text() == "target_helper = 1\n"
    assert (work / ".git").is_dir()
    assert git("show", "source-old:other.py") == "upstream_helper = 42\n"


def test_isolated_git_pack_is_shared_between_workspaces_of_one_task(
    tmp_path, monkeypatch
):
    import shutil
    import subprocess
    from shared.runner.isolated_git import init_isolated_git_workspace

    repo = tmp_path / "repo"
    _target_commit, source_commit = _init_git_repo_with_history(repo)
    task_root = tmp_path / "task"
    monkeypatch.setenv("BACKOPS_TASK_DIR", str(task_root))
    works = []
    for index in range(2):
        work = tmp_path / f"work{index}"
        shutil.copytree(
            repo, work, symlinks=True, ignore=shutil.ignore_patterns(".git")
        )
        refs = init_isolated_git_workspace(
            repo,
            work,
            "HEAD",
            source_commit=source_commit,
            source_commit_message="Fix security issue in mod",
        )
        assert refs == ("target-now", "source-old", "source-new")
        assert not (work / ".git/objects/info/alternates").exists()
        works.append(work)

    first, second = (sorted((work / ".git/objects/pack").iterdir()) for work in works)
    assert first and [path.name for path in first] == [path.name for path in second]
    # One pack on disk: the second workspace links the first one's files.
    assert all(a.stat().st_ino == b.stat().st_ino for a, b in zip(first, second))
    assert len(list(task_root.glob("isolated-git-packs/*/pack-*.pack"))) == 1
    for work in works:
        commits = subprocess.run(
            ["git", "-C", str(work), "rev-list", "--all", "--oneline"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        assert len(commits.splitlines()) == 3
        fsck = subprocess.run(
            ["git", "-C", str(work), "fsck", "--full"],
            capture_output=True,
            text=True,
        )
        assert fsck.returncode == 0 and "dangling" not in fsck.stdout, fsck.stdout
        shown = subprocess.run(
            ["git", "-C", str(work), "show", "source-new:mod.py"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        assert shown == "upstream = 'new'\n"


def test_isolated_git_refs_expose_three_commits_without_leaking_history(tmp_path: Path):
    repo = tmp_path / "repo"
    _target_commit, source_commit = _init_git_repo_with_history(repo)
    with FileAdapterToolkit(
        repo,
        "mod.py",
        current_content="target = 2\n",
        source_commit=source_commit,
        source_commit_message="Fix security issue in mod",
    ) as kit:
        assert kit.git_refs == ("target-now", "source-old", "source-new")
        assert (kit.work / ".git").is_dir()
        assert not (kit.work / ".git/objects/info/alternates").exists()

        commits_out = kit.bash("git rev-list --all --oneline")
        assert "<returncode>0</returncode>" in commits_out
        commit_lines = [
            line
            for line in commits_out.split("<output>\n", 1)[1]
            .removesuffix("</output>")
            .strip()
            .splitlines()
            if line.strip()
        ]
        assert len(commit_lines) == 3

        log_out = kit.bash("git log --all --format=%s && git rev-list --all --objects")
        assert "secret target ancestor" not in log_out
        assert "gold target fix" not in log_out
        assert "secret_backport.txt" not in log_out
        assert "Fix security issue in mod" in log_out

        # Unpatched upstream files and source-old/source-new diffs are readable.
        assert "upstream_helper = 42" in kit.bash("git show source-old:other.py")
        assert "upstream = 'new'" in kit.bash("git show source-new:mod.py")
        diff_out = kit.bash("git diff source-old source-new")
        assert "-upstream = 'old'" in diff_out and "+upstream = 'new'" in diff_out
        grep_out = kit.bash("git grep -n upstream_helper source-old")
        assert "other.py:1:upstream_helper = 42" in grep_out

        # git status / git diff against target-now work cleanly and show overlaid edits.
        status_out = kit.bash("git status --short && git diff")
        assert "<returncode>0</returncode>" in status_out
        assert "+target = 2" in status_out

        # Out-of-scope git checkout restores working tree while preserving .git.
        rejected = kit.bash("git checkout source-old -- other.py")
        assert rejected.startswith("ERROR: only mod.py may be edited")
        assert (kit.work / "other.py").read_text() == "target_helper = 1\n"
        assert (kit.work / ".git").is_dir()

        kit.bash("printf 'target = 3\\n' > mod.py")
        assert kit.finish_task().startswith("Finished.")
        assert kit.validation_succeeded()
        assert kit.accepted_files == {"mod.py": "target = 3\n"}


def test_file_adapter_rewrite_passes_git_refs_to_prompt(monkeypatch, tmp_path: Path):
    from shared.llm.client import AgentRunOutcome

    repo = tmp_path / "repo"
    _target_commit, source_commit = _init_git_repo_with_history(repo)
    seen_prompts: list[str] = []

    def invoke(**kwargs):
        seen_prompts.append(kwargs["prompt"])
        kit = kwargs["toolkit"]
        assert "upstream_helper = 42" in kit.bash("git show source-old:other.py")
        kit.bash("printf 'target = 3\\n' > mod.py")
        kit.finish_task(summary="Adapted mod.py")
        return AgentRunOutcome(output="Session ended", usage=TokenUsage())

    file_adapter = FileAdapter(SimpleNamespace(name="test"))
    monkeypatch.setattr(file_adapter, "_invoke_agent", invoke)
    ctx = FileAdapterContext(
        project_path=repo,
        file_path="mod.py",
        original_content="target = 1\n",
        current_content="target = 1\n",
        source_commit=source_commit,
        commit_message="Fix security issue in mod",
    )
    result = file_adapter.rewrite(ctx)
    assert result.success
    assert result.files == {"mod.py": "target = 3\n"}
    assert seen_prompts and "GIT REPOSITORY REFS" in seen_prompts[0]


def test_tmpdir_scripts_and_py_compile_do_not_trigger_scope_error(
    tmp_path: Path, toolkit
):
    (tmp_path / "mod.py").write_text("value = 1\n")
    kit = toolkit()

    res = kit.bash(
        "cat <<'EOF' > \"$TMPDIR/edit.py\"\n"
        "from pathlib import Path\n"
        "Path('mod.py').write_text('value = 2\\n')\n"
        "EOF\n"
        'python3 "$TMPDIR/edit.py" && python3 -m py_compile mod.py'
    )
    assert "<returncode>0</returncode>" in res
    assert (kit.work / "mod.py").read_text() == "value = 2\n"
    assert (kit.work / "__pycache__").is_dir()

    rejected = kit.bash(
        "mkdir -p sub && printf 'bad = 1\\n' > sub/bad.py && python3 -m py_compile sub/bad.py"
    )
    assert rejected.startswith("ERROR: only mod.py may be edited")
    assert not (kit.work / "sub").exists()

    assert kit.finish_task(summary="Updated via TMPDIR script").startswith("Finished.")
    assert kit.accepted_files == {"mod.py": "value = 2\n"}


def test_reverting_prior_committed_edits_to_original_is_rejected(
    monkeypatch, tmp_path: Path
):
    repo = tmp_path / "repo"
    _target_commit, source_commit = _init_git_repo_with_history(repo)
    observed = []
    model = scripted_model(
        [
            [tool_call("bash", {"command": "git checkout HEAD -- mod.py"})],
            [tool_call("finish_task", {"summary": "submit reverted file"})],
            [tool_call("bash", {"command": "printf 'target = 3\\n' > mod.py"})],
            [tool_call("finish_task", {"summary": "submit real fix"})],
        ],
        observed,
    )
    monkeypatch.setattr("shared.llm.client._build_llm", lambda *args: model)
    file_adapter = FileAdapter(SimpleNamespace(name="test"))
    ctx = FileAdapterContext(
        project_path=repo,
        file_path="mod.py",
        original_content="target = 1\n",
        current_content="target = 2\n",
        source_commit=source_commit,
        commit_message="Fix security issue in mod",
    )
    result = file_adapter.rewrite(ctx)
    assert result.success
    assert result.files == {"mod.py": "target = 3\n"}
    feedback = [msg for msg in observed[-1] if msg.role == "tool"]
    assert any(
        "revert the file to its original" in str(msg.content) for msg in feedback
    )


def test_file_adapter_submits_via_finish_task_and_ignores_plain_text(
    monkeypatch, tmp_path: Path
):
    (tmp_path / "mod.py").write_text("value = 1\n")
    observed_plain = []
    monkeypatch.setattr(
        "shared.llm.client._build_llm",
        lambda *args: scripted_model(
            [
                [tool_call("bash", {"command": "sed -i 's/2/3/' mod.py"})],
                "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
                "still plain text",
                "still plain text after second nudge",
            ],
            observed_plain,
        ),
    )
    plain_result = FileAdapter(SimpleNamespace(name="test")).rewrite(context(tmp_path))
    assert not plain_result.success
    assert len(observed_plain) == 4

    observed_ok = []
    monkeypatch.setattr(
        "shared.llm.client._build_llm",
        lambda *args: scripted_model(
            [
                [tool_call("bash", {"command": "sed -i 's/2/3/' mod.py"})],
                [tool_call("finish_task", {"summary": "Updated value to 3"})],
            ],
            observed_ok,
        ),
    )
    ok_result = FileAdapter(SimpleNamespace(name="test")).rewrite(context(tmp_path))
    assert ok_result.success
    assert ok_result.files == {"mod.py": "value = 3\n"}
    assert ok_result.summary == "Updated value to 3"
    assert len(observed_ok) == 2
