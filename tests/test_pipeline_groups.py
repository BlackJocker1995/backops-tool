"""Pipeline group flow: commit, no-op, operator repair, file rewrite fallback, checking."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from backops.core.execution.executor import Executor
from backops.core.operator_adapter._utils import (
    coverage_regressions,
    render_execution_status,
)
from backops.core.execution.checks import build_check_chain
from backops.core.operator_extraction.diff_parser import PatchStructureError
from backops.core.models import (
    OperatorAdapterResult,
    SubmittedGroupResult,
    FileAdapterResult,
    CodeSnapshot,
    TextLevel,
    make_operator,
)
from backops.runner.pipeline import BackopsPipeline, _DirectApplyAttempt
from backops.runner.run_state import GroupTelemetry, RunState, StageConfig
from backops.core.execution.existence import ProjectOverlay
from backops.runner.direct_apply import move_hunk_indices
from backops.runner.group_repair import mark_skipped_noop
from shared.llm.client import AgentRunOutcome
from shared.llm.usage import TokenUsage
from shared.patch.patch_ops import split_patch

BASE = "import os\n\n\ndef a():\n    value = 1\n    return value\n\n\ndef b():\n    return 2\n"


def op(op_type="replace", *, old="", new="", pre="", post="", path="mod.py"):
    return make_operator(
        op_type,
        file_path=path,
        text=TextLevel(old_code=old, new_code=new, pre_context=pre, post_context=post),
    )


class FakeRemapper:
    token_usage = 0
    token_usage_details = TokenUsage()

    def __init__(self):
        self.seen = []

    def remap(self, operators, source_commit=None):
        self.seen = list(operators)
        return [
            o.model_copy(update={"file_path": "moved/" + o.file_path})
            for o in operators
        ]


class FakeCheck:
    def __init__(self, fn=lambda path, updated: []):
        self.fn = fn

    @property
    def root(self):
        return None

    def unchecked_files(self):
        return set()

    def supports(self, path):
        return path.endswith(".py")

    def violations(self, path, base, updated):
        return self.fn(path, updated)


class FakeRepairAgent:
    """Emulates the real agent contract: gate the fixed group with the same
    executor the submit gate uses and carry a verdict only for accepted
    submissions (finish_task's apply + coverage-regression + chain checks)."""

    token_usage_details = TokenUsage(5, 2, 7, 3, 1)

    def __init__(self, fix=None):
        self.fix = fix or (lambda ops: ops)
        self.calls = 0

    def repair_group(
        self,
        *,
        operators,
        file_content,
        per_op_reasons,
        commit_message,
        executor,
        merged_content=None,
        source_commit=None,
        upstream_patch="",
        execution_result=None,
    ):
        self.calls += 1
        self.execution_result = execution_result
        fixed = self.fix([o.model_copy(deep=True) for o in operators])
        verdict = executor.check_operator_group(file_content, fixed)
        regressions = coverage_regressions(operators, fixed, verdict.noop_indices)
        if not verdict.ok or regressions:
            return OperatorAdapterResult(
                operators=fixed,
                token_usage=7,
                summary="Attempted the requested adaptation.",
                error="not_submitted: finish_task never accepted the candidate",
            )
        return OperatorAdapterResult(
            operators=fixed,
            token_usage=7,
            summary="Attempted the requested adaptation.",
            submitted_result=SubmittedGroupResult(
                final_content=verdict.final_content,
                noop_indices=list(verdict.noop_indices),
                noop_evidence={
                    str(fixed[i].stable_id): verdict.applications[
                        str(fixed[i].stable_id)
                    ].noop_evidence
                    for i in verdict.noop_indices
                },
            ),
        )


class FakeFileAdapter:
    token_usage_details = TokenUsage(2, 1, 3, 1, 1)

    def __init__(self, success=True):
        self.success = success
        self.calls = 0

    def rewrite(self, context, *, existence_check=None, check_chain=None):
        self.calls += 1
        if not self.success:
            return FileAdapterResult(success=False, error="no luck", token_usage=3)
        return FileAdapterResult(
            success=True,
            token_usage=3,
            target_path=context.file_path,
            files={context.file_path: context.current_content + "rewritten = 1\n"},
        )


def _pipeline(
    tmp_path, *, check=None, operator_adapter=None, file_adapter=None, disabled=()
):
    p = BackopsPipeline.__new__(BackopsPipeline)
    p._project_path = tmp_path
    p._stages = StageConfig.from_disabled(disabled)
    p._existence_check = check or FakeCheck()
    p._executor = Executor(project_path=tmp_path, existence_check=p._existence_check)
    p._check_chain = build_check_chain(p._existence_check)
    p._commit_message = ""
    p._resolved_patch = ""
    p._source_commit = None
    p._operator_adapter = operator_adapter or FakeRepairAgent()
    p._file_adapter = file_adapter or FakeFileAdapter()
    p._overlay = ProjectOverlay(tmp_path)
    return p


@pytest.mark.parametrize("llm_called", [False, True])
def test_final_output_records_remapper_call_with_unknown_usage(
    tmp_path, monkeypatch, llm_called
):
    p = _pipeline(tmp_path)
    p._file_remapper = FakeRemapper()
    p._file_remapper.llm_called = llm_called
    p._file_remapper.token_usage_details = (
        TokenUsage(None, None, None, None, None) if llm_called else TokenUsage()
    )
    monkeypatch.setattr(p, "_coverage_report", lambda *args, **kwargs: [])
    monkeypatch.setattr(p, "_unchecked_files", lambda *args: [])
    output = p._finalize_run(
        direct_apply_attempted=False,
        direct_attempt=None,
        ordered_operators=[],
        active_operators=[],
        unresolved_operators=[],
        state=RunState(
            base_snapshot=CodeSnapshot(files={}),
            current_snapshot=CodeSnapshot(files={}),
        ),
    )
    assert output.success
    assert output.llm_used is llm_called
    assert output.token_usage == 0


def _run_group(p, ops, content=BASE):
    snapshot = CodeSnapshot(files={"mod.py": content})
    state = RunState(base_snapshot=snapshot.fork(), current_snapshot=snapshot)
    p._execute_group(ops, state=state)
    p.state = state
    return (
        state.current_snapshot,
        state.applied_ops,
        state.failed_ops,
        state.resolving_stage_map,
        state.telemetry,
    )


def _stage(stages, operator):
    return stages[str(operator.stable_id)]


def test_clean_group_commits_deterministically(tmp_path):
    good = op("insert", new="    x = 3", pre="def b():", post="    return 2")
    snapshot, applied, failed, stages, telemetry = _run_group(
        _pipeline(tmp_path), [good]
    )
    assert "x = 3" in snapshot.files["mod.py"]
    assert _stage(stages, good) == "deterministic_execution"
    assert not failed and not telemetry.repair_attempted


def test_all_noop_group_is_not_a_failure(tmp_path):
    same = op(
        old="    value = 1",
        new="    value = 1",
        pre="def a():",
        post="    return value",
    )
    snapshot, applied, failed, stages, _ = _run_group(_pipeline(tmp_path), [same])
    assert snapshot.files["mod.py"] == BASE
    assert _stage(stages, same) == "skipped_noop"
    assert failed == []


def test_operator_adapter_is_rejudged_then_committed(tmp_path):
    broken = op(
        old="    value = 1",
        new="    value = 5",
        pre="def gone():",
        post="    return value",
    )

    def fix(ops):
        ops[0].text.pre_context = "def a():"
        return ops

    operator_adapter = FakeRepairAgent(fix)
    p = _pipeline(tmp_path, operator_adapter=operator_adapter)
    snapshot, applied, failed, stages, telemetry = _run_group(p, [broken])
    assert "value = 5" in snapshot.files["mod.py"]
    assert _stage(stages, broken) == "operator_adapter"
    assert operator_adapter.calls == 1 and telemetry.repair_tokens == 7


def test_operator_adapter_edited_into_noop_is_a_coverage_regression(tmp_path):
    """An EDITED operator that no-ops away its file_list hunk must not be
    committed as skipped_noop — the file goes to FileAdapter."""
    broken = op(
        old="    value = 1",
        new="    value = 5",
        pre="def gone():",
        post="    return value",
    )

    def fix(ops):
        ops[0].text.pre_context = "def a():"
        ops[0].text.new_code = "    value = 1"
        return ops

    snapshot, applied, failed, stages, _ = _run_group(
        _pipeline(tmp_path, operator_adapter=FakeRepairAgent(fix)), [broken]
    )
    assert _stage(stages, broken) == "file_adapter"
    # The FakeFileAdapter rewrite lands, so the file is repaired there instead.
    assert snapshot.files["mod.py"] == BASE + "rewritten = 1\n"
    assert failed == []


def test_check_violation_bypasses_operator_adapter_to_file_adapter(
    tmp_path,
):
    check = FakeCheck(
        lambda path, updated: (
            [("missing_module", 1, "x")] if "pkg.gone" in updated else []
        )
    )
    bad = op(
        "insert", new="from pkg.gone import thing", pre="import os", post="def a():"
    )
    repair_agent = FakeRepairAgent()
    file_adapter = FakeFileAdapter()
    p = _pipeline(
        tmp_path, check=check, operator_adapter=repair_agent, file_adapter=file_adapter
    )
    snapshot, applied, failed, stages, telemetry = _run_group(p, [bad])
    assert snapshot.files["mod.py"] == BASE + "rewritten = 1\n"
    assert _stage(stages, bad) == "file_adapter"
    assert repair_agent.calls == 0 and file_adapter.calls == 1
    assert not telemetry.repair_attempted and telemetry.repair_failures == 0
    assert telemetry.token_usage_details == TokenUsage(2, 1, 3, 1, 1)


def test_operator_attributed_check_violation_tries_operator_adapter_first(
    tmp_path,
):
    check = FakeCheck(
        lambda path, updated: (
            [("unused_binding", 2, "unused")] if "unused =" in updated else []
        )
    )
    bad = op("insert", new="unused = 1\n", pre="import os", post="def a():")

    def fix(ops):
        ops[0].text.new_code = "used = 1\n"
        return ops

    repair_agent = FakeRepairAgent(fix)
    file_adapter = FakeFileAdapter()
    p = _pipeline(
        tmp_path, check=check, operator_adapter=repair_agent, file_adapter=file_adapter
    )
    snapshot, applied, failed, stages, telemetry = _run_group(p, [bad])
    assert "used = 1\n" in snapshot.files["mod.py"]
    assert _stage(stages, bad) == "operator_adapter"
    assert repair_agent.calls == 1 and file_adapter.calls == 0
    assert telemetry.repair_attempted and telemetry.repair_failures == 0


def test_exhausted_repair_marks_group_failed(tmp_path):
    bad = op(
        old="    value = 1",
        new="    value = 5",
        pre="def gone():",
        post="    return value",
    )
    p = _pipeline(tmp_path, file_adapter=FakeFileAdapter(success=False))
    snapshot, applied, failed, stages, telemetry = _run_group(p, [bad])
    assert failed == [bad]
    assert snapshot.files["mod.py"] == BASE
    assert telemetry.rewrite_attempted and telemetry.rewrite_failures == 1


def test_disabled_executor_goes_straight_to_repair(tmp_path):
    good = op("insert", new="    x = 3", pre="def b():", post="    return 2")
    operator_adapter = FakeRepairAgent()
    p = _pipeline(tmp_path, operator_adapter=operator_adapter, disabled={"executor"})
    snapshot, applied, failed, stages, _ = _run_group(p, [good])
    assert operator_adapter.calls == 1
    assert _stage(stages, good) == "operator_adapter"


def test_overlay_treats_empty_new_file_as_absent_and_restores(tmp_path):
    (tmp_path / "keep.py").write_text("a = 1\n")
    changes = []
    overlay = ProjectOverlay(tmp_path, on_change=lambda: changes.append(1))

    overlay.write({"pkg/sub/new.py": "x = 1\n", "keep.py": "a = 2\n"})
    overlay.write({"pkg/sub/new.py": "x = 1\n", "keep.py": "a = 2\n"})
    assert len(changes) == 1

    overlay.write({"pkg/sub/new.py": "", "keep.py": ""})
    assert not (tmp_path / "pkg/sub/new.py").exists()
    assert not (tmp_path / "keep.py").exists()

    overlay.restore()
    assert (tmp_path / "keep.py").read_text() == "a = 1\n"
    assert not (tmp_path / "pkg").exists()
    assert len(changes) == 3


def test_group_with_create_file_sees_an_absent_file(tmp_path):
    create = op("create_file", new="VALUE = 1\n", path="pkg/new.py")
    p = _pipeline(tmp_path)
    snapshot = CodeSnapshot(files={"pkg/new.py": ""})
    state = RunState(
        base_snapshot=snapshot.fork(),
        current_snapshot=snapshot,
    )
    p._execute_group([create], state=state)
    assert state.current_snapshot.files["pkg/new.py"] == "VALUE = 1\n"
    assert (
        _stage(state.resolving_stage_map, create) == "deterministic_execution"
        and state.failed_ops == []
    )


def test_remap_leaves_create_file_paths_alone(tmp_path):
    p = _pipeline(tmp_path)
    p._file_remapper = FakeRemapper()
    create = op("create_file", new="x = 1\n", path="new.py")
    edit = op("insert", new="y = 2", pre="x = 1", path="old.py")

    remapped, remap_log = p._remap_missing_file_paths([create, edit])

    assert [o.file_path for o in remapped] == ["new.py", "moved/old.py"]
    assert remap_log == {"old.py": "moved/old.py"}
    assert p._file_remapper.seen == [edit]


def test_unparsable_fragment_is_a_patch_structure_error_not_a_skipped_move_check():
    with pytest.raises(PatchStructureError):
        move_hunk_indices(["--- a/m.py\n+++ b/m.py\nnot a hunk\n"])


def test_patch_structure_error_ends_the_run_as_structural_error(tmp_path):
    p = _pipeline(tmp_path)

    def boom(instance):
        raise PatchStructureError("edited file(s) absent at abc~1: m.py")

    p._run_impl = boom
    output = p.run(SimpleNamespace(instance_id="i"))

    assert not output.success
    assert output.validation_error_type == "structural_error"
    assert "m.py" in output.validation_errors[0].error_detail


def test_combined_diff_fails_during_setup_before_preflight(tmp_path, monkeypatch):
    import backops.runner.pipeline as pipeline_module

    combined = (
        "diff --cc mod.py\n"
        "index 1111111,2222222..3333333\n"
        "--- a/mod.py\n"
        "+++ b/mod.py\n"
        "@@@ -1,1 -1,1 +1,1 @@@\n"
        " x = 1\n"
        " -x = 2\n"
        "++x = 3\n"
    )
    preflight_called = False

    class SpyExistence:
        def __init__(self, *args, **kwargs):
            pass

        def preflight(self, paths):
            nonlocal preflight_called
            preflight_called = True

        def invalidate(self, *args, **kwargs):
            pass

    monkeypatch.setattr(pipeline_module, "ExistenceCheck", SpyExistence)

    p = BackopsPipeline(
        provider_config=None,
        model="",
        project_path=tmp_path,
        source_commit=None,
        disabled_stages=frozenset(
            {"file_remapper", "operator_adapter", "file_adapter"}
        ),
    )
    output = p.run(
        SimpleNamespace(
            instance_id="merge_case",
            source_patch=combined,
            source_commit=None,
            ecosystem="pypi",
        )
    )

    assert not output.success
    assert output.validation_error_type == "structural_error"
    assert "combined diff of a merge commit" in output.validation_errors[0].error_detail
    assert not preflight_called


def test_move_halves_are_held_out_of_direct_apply():
    body = "def helper():\n    return 1\n"
    origin = (
        "--- a/m.py\n+++ b/m.py\n@@ -1,5 +1,2 @@\n import os\n-def helper():\n-    return 1\n"
        " \n x = 1\n"
    )
    dest = "--- a/m.py\n+++ b/m.py\n@@ -10,2 +7,4 @@\n y = 2\n+def helper():\n+    return 1\n z = 3\n"
    other = "--- a/n.py\n+++ b/n.py\n@@ -1 +1 @@\n-a = 1\n+a = 2\n"
    assert body.splitlines()[0] in origin
    assert move_hunk_indices([origin, other, dest]) == {0, 2}


def test_direct_attempt_revokes_violating_file_in_patch_order(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n\n\n\ny = 1\n")
    (tmp_path / "b.py").write_text("z = 1\n")
    check = FakeCheck(
        lambda path, updated: [("missing_module", 1, "gone")] if path == "a.py" else []
    )
    p = _pipeline(tmp_path, check=check)
    p._resolved_patch = (
        "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x = 1\n+from pkg.gone import x\n"
        "@@ -5 +5 @@\n-y = 1\n+y = 2\n"
        "--- a/b.py\n+++ b/b.py\n@@ -1 +1 @@\n-z = 1\n+z = 2\n"
    )
    hunks = list(split_patch(p._resolved_patch))
    assert len(hunks) == 3
    first_a, second_a, only_b = hunks
    attempt = _DirectApplyAttempt(
        success_mode="partial",
        touched_paths=["a.py", "b.py"],
        base_files={"a.py": "x = 1\n\n\n\ny = 1\n", "b.py": "z = 1\n"},
        current_files={
            "a.py": "from pkg.gone import x\n\n\n\ny = 1\n",
            "b.py": "z = 2\n",
        },
        applied_hunks=[first_a, only_b],
        failed_hunks=[second_a],
    )

    checked = p._check_direct_attempt(attempt)
    assert (tmp_path / "a.py").read_text() == "x = 1\n\n\n\ny = 1\n"
    assert (tmp_path / "b.py").read_text() == "z = 2\n"
    p._overlay.restore()

    assert checked.success_mode == "partial"
    assert checked.current_files["a.py"] == "x = 1\n\n\n\ny = 1\n"
    assert checked.failed_hunks == [first_a, second_a]
    assert checked.applied_hunks == [only_b]
    assert (tmp_path / "b.py").read_text() == "z = 1\n"


def test_direct_apply_failing_validation_leaves_worktree_untouched(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    p = _pipeline(tmp_path)
    attempt = _DirectApplyAttempt(
        success_mode="full",
        touched_paths=["a.py", "pkg/new.py"],
        base_files={"a.py": "x = 1\n", "pkg/new.py": ""},
        current_files={"a.py": "x = (\n", "pkg/new.py": "y = 1\n"},
    )
    p._try_direct_apply = lambda instance, patch: attempt

    output, remaining = p._run_direct_apply(SimpleNamespace(instance_id="i"))

    assert output is None and remaining is None
    assert (tmp_path / "a.py").read_text() == "x = 1\n"
    assert not (tmp_path / "pkg").exists()


def test_fully_revoked_direct_apply_restores_worktree(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    check = FakeCheck(lambda path, updated: [("missing_module", 1, "gone")])
    p = _pipeline(tmp_path, check=check)
    attempt = _DirectApplyAttempt(
        success_mode="full",
        touched_paths=["a.py", "pkg/new.py"],
        base_files={"a.py": "x = 1\n", "pkg/new.py": ""},
        current_files={
            "a.py": "from pkg.gone import x\n",
            "pkg/new.py": "from pkg.gone import y\n",
        },
        applied_hunks=[
            "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x = 1\n+from pkg.gone import x\n",
            "--- /dev/null\n+++ b/pkg/new.py\n@@ -0,0 +1 @@\n+from pkg.gone import y\n",
        ],
    )
    p._try_direct_apply = lambda instance, patch: attempt

    output, remaining = p._run_direct_apply(SimpleNamespace(instance_id="i"))

    assert output is None and remaining is None
    assert (tmp_path / "a.py").read_text() == "x = 1\n"
    assert not (tmp_path / "pkg").exists()


def test_direct_apply_output_succeeds_without_validation_errors(tmp_path):
    p = _pipeline(tmp_path)
    attempt = _DirectApplyAttempt(
        success_mode="full",
        touched_paths=["a.py"],
        base_files={"a.py": "x = 1\n"},
        current_files={"a.py": "x = 2\n"},
    )
    (tmp_path / "a.py").write_text("x = 2\n")

    output = p._direct_apply_output(attempt)

    assert output.success
    assert output.direct_apply_succeeded
    assert output.validation_errors == []


@pytest.mark.parametrize("disabled", [(), ("dependency_order",), ("executor",)])
def test_pipeline_executes_file_groups_in_dependency_order(
    tmp_path, monkeypatch, disabled
):
    import backops.runner.pipeline as pipeline_module

    (tmp_path / "uses.py").write_text("context = 1\nvalue = 0\n# end\n")
    (tmp_path / "defines.py").write_text("context = 2\nplaceholder = 0\n# end\n")
    consumer = op(
        old="value = 0",
        new="value = helper()",
        pre="context = 1",
        post="# end",
        path="uses.py",
    )
    producer = op(
        old="placeholder = 0",
        new="def helper():\n    return 1",
        pre="context = 2",
        post="# end",
        path="defines.py",
    )
    patch = (
        "--- a/uses.py\n+++ b/uses.py\n@@ -1,2 +1,2 @@\n context = 1\n-value = 0\n+value = helper()\n"
        "--- a/defines.py\n+++ b/defines.py\n@@ -1,2 +1,3 @@\n context = 2\n-placeholder = 0\n+def helper():\n+    return 1\n"
    )
    p = _pipeline(tmp_path, disabled=disabled)
    p._model = "test"
    p._instances_dir = p._patches_dir = None
    p._target_file_provider = p._build_default_target_file_provider()
    p._extractor = SimpleNamespace(mine=lambda *args: [consumer, producer])
    p._file_remapper = SimpleNamespace(
        remap=lambda operators, **kwargs: operators,
        path_exists=lambda path: (tmp_path / path).is_file(),
        token_usage=0,
        token_usage_details=TokenUsage(),
    )
    p._run_direct_apply = lambda instance: (None, None)
    p._resolve_commit_message = lambda commit: ""

    class PipelineCheck(FakeCheck):
        def __init__(self, *args):
            super().__init__()

        def preflight(self, file_paths):
            pass

        def invalidate(self):
            pass

        @staticmethod
        def unchecked_files():
            return set()

        @staticmethod
        def supports(path):
            return path.endswith(".py")

    monkeypatch.setattr(pipeline_module, "ExistenceCheck", PipelineCheck)
    monkeypatch.setattr(
        pipeline_module, "resolve_source_patch", lambda *args, **kwargs: (patch, "test")
    )
    visited = []
    execute = p._execute_group

    def observe(group, **kwargs):
        visited.append(group[0].file_path)
        return execute(group, **kwargs)

    p._execute_group = observe
    output = p.run(SimpleNamespace(instance_id="i", source_commit=None))

    expected_order = (
        ["uses.py", "defines.py"]
        if "dependency_order" in disabled
        else ["defines.py", "uses.py"]
    )
    assert visited == expected_order
    assert output.success
    assert p._operator_adapter.calls == (2 if "executor" in disabled else 0)
    assert p._file_adapter.calls == 0
    expected_usage = (
        TokenUsage(10, 4, 14, 6, 2) if "executor" in disabled else TokenUsage()
    )
    assert output.token_usage == expected_usage.total_tokens
    assert output.token_usage_details == expected_usage.to_dict()
    assert (tmp_path / "uses.py").read_text() == "context = 1\nvalue = 0\n# end\n"


def test_unmapped_disk_only_path_stays_unresolved_in_pipeline(tmp_path, monkeypatch):
    from git import Repo

    import backops.runner.pipeline as pipeline_module
    from backops.core.locator.file_remapper import FilePathRemapper

    (tmp_path / "tracked.py").write_text("tracked = 1\n")
    repo = Repo.init(tmp_path)
    repo.git.add(A=True)
    repo.index.commit("target")
    (tmp_path / "missing.py").write_text("x = 1\n")
    edit = op(old="x = 1", new="x = 2", path="missing.py")
    patch = "--- a/missing.py\n+++ b/missing.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n"
    p = _pipeline(tmp_path)
    p._model = "test"
    p._instances_dir = p._patches_dir = None
    p._target_file_provider = p._build_default_target_file_provider()
    p._extractor = SimpleNamespace(mine=lambda *args: [edit])
    p._file_remapper = FilePathRemapper(tmp_path, SimpleNamespace(), "test")
    p._file_remapper._invoke_agent = lambda **kwargs: AgentRunOutcome(
        output="NONE", usage=TokenUsage()
    )
    p._run_direct_apply = lambda instance: (None, None)
    p._resolve_commit_message = lambda commit: ""
    monkeypatch.setattr(
        pipeline_module, "resolve_source_patch", lambda *args, **kwargs: (patch, "test")
    )
    corresponding_files = []

    def recover(path, operators, **kwargs):
        corresponding_files.append(path)
        return None

    p._recover_missing_file = recover
    p._execute_group = lambda *args, **kwargs: pytest.fail(
        "disk-only path reached Executor"
    )

    output = p.run(SimpleNamespace(instance_id="i", source_commit=None))

    assert corresponding_files == ["missing.py"]
    assert not output.success
    assert output.skipped_operators == [edit]
    assert (tmp_path / "missing.py").read_text() == "x = 1\n"


def test_file_adapter_receives_original_failure_without_candidate_edits(tmp_path):
    class RecordingFileAdapter(FakeFileAdapter):
        def rewrite(self, context, **kwargs):
            self.context = context
            return super().rewrite(context, **kwargs)

    broken = op(
        old="    value = 1",
        new="    value = 5",
        pre="def gone():",
        post="    return value",
    )

    def fix(ops):
        ops[0].text.pre_context = "def a():"
        ops[0].text.new_code = "    value = missing_target_name()"
        return ops

    file_adapter = RecordingFileAdapter()
    check = FakeCheck(
        lambda path, updated: (
            [("unknown_name", 5, "missing_target_name is undefined")]
            if "missing_target_name()" in updated
            else []
        )
    )
    p = _pipeline(
        tmp_path,
        operator_adapter=FakeRepairAgent(fix),
        file_adapter=file_adapter,
        check=check,
    )
    _run_group(p, [broken])
    context = file_adapter.context
    assert context.skipped_operators[0].text.pre_context == "def gone():"
    from backops.core.file_adapter.prompts import build_file_adapter_user_prompt

    prompt = build_file_adapter_user_prompt(context)
    assert "[context_mismatch]" in prompt
    assert "pre='def gone():' matches=0" in prompt
    assert "missing_target_name" not in prompt
    assert "No edits from that attempt were applied" in prompt
    assert context.current_content == BASE


def test_file_adapter_handoff_does_not_inherit_another_files_operator_adapter_attempt(
    tmp_path,
):
    class RecordingFileAdapter(FakeFileAdapter):
        def rewrite(self, context, **kwargs):
            self.context = context
            return super().rewrite(context, **kwargs)

    file_adapter = RecordingFileAdapter()
    p = _pipeline(tmp_path, file_adapter=file_adapter, disabled=("operator_adapter",))
    broken = op(old="    value = 1", new="    value = 5", pre="def gone():")
    telemetry = GroupTelemetry(
        repair_attempted=True,
        repair_failures=1,
        repair_summaries=["other.py: unrelated failure"],
    )
    p._repair_group(
        [broken],
        per_op_reasons={},
        file_path="mod.py",
        file_content=BASE,
        state=RunState(
            base_snapshot=CodeSnapshot(files={"mod.py": BASE}),
            current_snapshot=CodeSnapshot(files={"mod.py": BASE}),
            telemetry=telemetry,
        ),
    )
    assert not file_adapter.context.repair_attempted
    from backops.core.file_adapter.prompts import build_file_adapter_user_prompt

    prompt = build_file_adapter_user_prompt(file_adapter.context)
    assert "PREVIOUS EXECUTION RESULTS" not in prompt
    assert "unrelated failure" not in prompt


def test_unsubmitted_operator_adapter_candidate_is_not_committed_even_if_recheck_passes(
    tmp_path,
):
    class UnsubmittedRepairAgent(FakeRepairAgent):
        def repair_group(self, **kwargs):
            result = super().repair_group(**kwargs)
            result.error = "not_submitted: finish_task never accepted the candidate"
            return result

    def fix(ops):
        ops[0].text.pre_context = "def a():"
        return ops

    broken = op(
        old="    value = 1",
        new="    value = 5",
        pre="def missing():",
        post="    return value",
    )
    file_adapter = FakeFileAdapter()
    snapshot, applied, failed, stages, telemetry = _run_group(
        _pipeline(
            tmp_path,
            operator_adapter=UnsubmittedRepairAgent(fix),
            file_adapter=file_adapter,
        ),
        [broken],
    )
    assert file_adapter.calls == 1
    assert _stage(stages, broken) == "file_adapter"
    assert snapshot.files["mod.py"] == BASE + "rewritten = 1\n"
    assert "value = 5" not in snapshot.files["mod.py"]
    assert not failed
    assert telemetry.repair_attempted and telemetry.repair_failures == 1


def test_operator_adapter_budget_expiry_falls_back_to_file_adapter(tmp_path):
    summary = "Repair blocked: group repair budget exceeded."

    class BudgetExpiredRepairAgent(FakeRepairAgent):
        def repair_group(self, **kwargs):
            result = super().repair_group(**kwargs)
            result.budget_exceeded = True
            result.error = summary
            result.summary = summary
            return result

    class RecordingFileAdapter(FakeFileAdapter):
        def rewrite(self, context, **kwargs):
            self.context = context
            return super().rewrite(context, **kwargs)

    broken = op(
        old="    value = 1",
        new="    value = 5",
        pre="def missing():",
        post="    return value",
    )
    repair = BudgetExpiredRepairAgent()
    rewrite = RecordingFileAdapter()
    snapshot, applied, failed, stages, telemetry = _run_group(
        _pipeline(tmp_path, operator_adapter=repair, file_adapter=rewrite),
        [broken],
    )

    assert repair.calls == rewrite.calls == 1
    assert rewrite.context.repair_attempted
    from backops.core.file_adapter.prompts import build_file_adapter_user_prompt

    assert rewrite.context.repair_budget_exceeded
    assert "repair budget was exceeded" in build_file_adapter_user_prompt(
        rewrite.context
    )
    assert rewrite.context.current_content == BASE
    assert telemetry.repair_failures == 1
    assert telemetry.repair_summaries == [f"mod.py: {summary}"]
    assert _stage(stages, broken) == "file_adapter"
    assert snapshot.files["mod.py"] == BASE + "rewritten = 1\n"
    assert applied == [broken]
    assert not failed


def test_file_adapter_receives_deterministic_statuses_and_repair_location_summary(
    tmp_path,
):
    class RecordingFileAdapter(FakeFileAdapter):
        def rewrite(self, context, **kwargs):
            self.context = context
            return super().rewrite(context, **kwargs)

    good = op("insert", new="extra = 3", pre="import os", post="def a():")
    broken = op(
        "insert",
        new="    missing = 4",
        pre="def absent():",
        post="    return value",
    )

    def fix(ops):
        ops[1].text.pre_context = "def a():"
        return ops

    file_adapter = RecordingFileAdapter()

    class UnsubmittedFixAgent(FakeRepairAgent):
        def repair_group(self, **kwargs):
            result = super().repair_group(**kwargs)
            result.error = "Repair blocked: group repair budget exceeded."
            result.budget_exceeded = True
            result.submitted_result = None
            return result

    p = _pipeline(
        tmp_path,
        operator_adapter=UnsubmittedFixAgent(fix),
        file_adapter=file_adapter,
    )
    _run_group(p, [good, broken])
    from backops.core.file_adapter.prompts import build_file_adapter_user_prompt

    prompt = build_file_adapter_user_prompt(file_adapter.context)
    assert "matched_deterministically (context_match" in prompt
    assert "failed_to_locate" in prompt
    assert "Edited operator(s) #1 (#1 applied (context_match" in prompt
    assert "candidate apply count: 2/2" in prompt


@pytest.mark.parametrize("summary", ["", "Both target entry points need the change."])
def test_blocked_report_reaches_file_adapter_without_applying_candidate(
    tmp_path, summary
):
    from backops.core.file_adapter.prompts import build_file_adapter_user_prompt

    finding = (
        "op_index=0; Target definitions: a, b; "
        "Required change: Apply the upstream validation in both entry points.; "
        "Evidence: mod.py:4 def a(), mod.py:9 def b()"
    )

    class BlockedRepairAgent(FakeRepairAgent):
        def repair_group(self, **kwargs):
            result = super().repair_group(**kwargs)
            result.error = "blocked: multiple target edit regions required"
            result.summary = summary
            result.adaptation_findings = finding
            return result

    class RecordingFileAdapter(FakeFileAdapter):
        def rewrite(self, context, **kwargs):
            self.prompt = build_file_adapter_user_prompt(context)
            self.content = context.current_content
            return super().rewrite(context, **kwargs)

    def fix(ops):
        ops[0].text.pre_context = "def a():"
        return ops

    broken = op(old="    value = 1", new="    value = 5", pre="def missing():")
    rewrite = RecordingFileAdapter()
    snapshot, _, failed, _, _ = _run_group(
        _pipeline(
            tmp_path,
            operator_adapter=BlockedRepairAgent(fix),
            file_adapter=rewrite,
        ),
        [broken],
    )
    assert "blocked: multiple target edit regions required" in rewrite.prompt
    if summary:
        assert summary in rewrite.prompt
    assert finding in rewrite.prompt
    assert "Adaptation findings:" in rewrite.prompt
    assert "findings to verify" in rewrite.prompt
    assert rewrite.content == BASE
    assert snapshot.files["mod.py"] == BASE + "rewritten = 1\n"
    assert not failed


def test_pipeline_preserves_status_identity_when_noop_is_filtered(tmp_path):
    unchanged = op(
        "replace",
        old="    value = 1",
        new="    value = 1",
        pre="def a():",
        post="    return value",
    )
    applied = op("insert", new="extra = 3", pre="import os", post="def a():")
    missing = op("insert", new="missing = 4", pre="absent_context()", post="def a():")
    agent = FakeRepairAgent()
    pipeline = _pipeline(tmp_path, operator_adapter=agent)
    _run_group(pipeline, [unchanged, applied, missing])
    result = agent.execution_result
    assert result.check_status == "not_run"
    assert result.applications[str(unchanged.stable_id)].status == "no_op"
    # The repair indices shift, while the records keep their original identities.
    rendered = render_execution_status(
        [applied, missing], result.applications, result.check_status
    )
    rows = [line for line in rendered.splitlines() if line.startswith("- Operator")]
    assert "Operator 0" in rows[0] and "applied to candidate" in rows[0]
    assert "Operator 1" in rows[1] and "not applied to candidate" in rows[1]
    assert "no-op" not in rendered


def test_escalation_commits_passing_deterministic_subset_and_hands_residual_to_file_adapter(
    tmp_path,
):
    class RecordingFileAdapter(FakeFileAdapter):
        def rewrite(self, context, **kwargs):
            self.context = context
            return super().rewrite(context, **kwargs)

    good = op("insert", new="extra = 3", pre="import os", post="def a():")
    broken = op(
        "insert",
        new="    missing = 4",
        pre="def absent():",
        post="    return value",
    )
    file_adapter = RecordingFileAdapter()
    p = _pipeline(tmp_path, file_adapter=file_adapter)
    snapshot, applied, failed, stages, telemetry = _run_group(p, [good, broken])

    assert file_adapter.calls == 1
    assert file_adapter.context.skipped_operators == [broken]
    assert "extra = 3" in file_adapter.context.current_content
    assert not file_adapter.context.partial_repair_committed
    assert file_adapter.context.prior_subset_committed
    assert _stage(stages, good) == "deterministic_execution"
    assert _stage(stages, broken) == "file_adapter"
    assert [op_entry.stable_id for op_entry in applied] == [
        good.stable_id,
        broken.stable_id,
    ]
    assert not failed
    assert "extra = 3" in snapshot.files["mod.py"]
    assert "rewritten = 1" in snapshot.files["mod.py"]


def test_escalation_commits_operator_adapter_fixed_subset_before_file_adapter(
    tmp_path,
):
    from backops.core.file_adapter.prompts import build_file_adapter_user_prompt

    class RecordingFileAdapter(FakeFileAdapter):
        def rewrite(self, context, **kwargs):
            self.context = context
            self.prompt = build_file_adapter_user_prompt(context)
            return super().rewrite(context, **kwargs)

    op_det = op("insert", new="extra = 3", pre="import os", post="def a():")
    op_fixed = op(
        old="    value = 1",
        new="    value = 9",
        pre="def missing_pre():",
        post="    return value",
    )
    op_broken = op(
        "insert",
        new="    still_missing = 4",
        pre="def absent():",
        post="    return 2",
    )

    def fix(ops):
        ops[1].text.pre_context = "def a():"
        return ops

    file_adapter = RecordingFileAdapter()
    p = _pipeline(
        tmp_path,
        operator_adapter=FakeRepairAgent(fix),
        file_adapter=file_adapter,
    )
    snapshot, applied, failed, stages, _ = _run_group(p, [op_det, op_fixed, op_broken])

    assert file_adapter.calls == 1
    assert file_adapter.context.skipped_operators == [op_broken]
    assert file_adapter.context.partial_repair_committed
    assert file_adapter.context.prior_subset_committed
    assert "extra = 3" in file_adapter.context.current_content
    assert "value = 9" in file_adapter.context.current_content
    assert "ALREADY APPLIED CHANGES" in file_adapter.prompt
    assert "passing subset of edits was committed" in file_adapter.prompt
    assert _stage(stages, op_det) == "deterministic_execution"
    assert _stage(stages, op_fixed) == "operator_adapter"
    assert _stage(stages, op_broken) == "file_adapter"
    assert not failed


def test_escalation_partial_commit_with_no_changes_needed_keeps_subset(tmp_path):
    class NoChangesFileAdapter(FakeFileAdapter):
        def rewrite(self, context, **kwargs):
            self.calls += 1
            self.context = context
            return FileAdapterResult(
                success=True,
                token_usage=2,
                no_changes_needed=True,
                summary="Residual op is inapplicable on target.",
            )

    good = op("insert", new="extra = 3", pre="import os", post="def a():")
    inapplicable = op(
        "replace",
        old="    missing_field = 1",
        new="    missing_field = 2",
        pre="def absent():",
        post="    return 2",
    )
    file_adapter = NoChangesFileAdapter()
    p = _pipeline(tmp_path, file_adapter=file_adapter)
    snapshot, applied, failed, stages, telemetry = _run_group(p, [good, inapplicable])

    assert file_adapter.calls == 1
    assert file_adapter.context.prior_subset_committed
    assert file_adapter.context.skipped_operators == [inapplicable]
    assert telemetry.rewrite_succeeded
    assert telemetry.rewrite_failures == 0
    assert _stage(stages, good) == "deterministic_execution"
    assert _stage(stages, inapplicable) == "skipped_noop"
    record = p.state.noop_records[str(inapplicable.stable_id)]
    assert (record.source, record.evidence) == (
        "file_adapter_no_changes_needed",
        "agent_summary",
    )
    assert record.detail == "Residual op is inapplicable on target."
    assert [op_entry.stable_id for op_entry in applied] == [good.stable_id]
    assert not failed
    assert "extra = 3" in snapshot.files["mod.py"]
    assert "rewritten = 1" not in snapshot.files["mod.py"]


def test_bypass_commits_maximal_passing_subset_excluding_violating_op(tmp_path):
    base = (
        "import os\n"
        "from pkg import keep_me\n\n\n"
        "def a():\n"
        "    return keep_me()\n\n\n"
        "def b():\n"
        "    return 2\n"
    )
    # Deleting keep_me import breaks line 6 (outside every op), triggering bypass.
    bad_del = op(
        "delete",
        old="from pkg import keep_me",
        pre="import os",
        post="def a():",
    )
    good_a = op(
        "insert",
        new="    x = 10",
        pre="def b():",
        post="    return 2",
    )
    good_b = op(
        "insert",
        new="    after_a = 1",
        pre="def a():",
        post="    return keep_me()",
    )
    check = FakeCheck(
        lambda path, updated: (
            [("undefined_name", 6, '"keep_me" is not defined')]
            if "from pkg import keep_me" not in updated and "keep_me()" in updated
            else []
        )
    )

    class RecordingFileAdapter(FakeFileAdapter):
        def rewrite(self, context, **kwargs):
            self.context = context
            return super().rewrite(context, **kwargs)

    file_adapter = RecordingFileAdapter()
    repair_agent = FakeRepairAgent()
    p = _pipeline(
        tmp_path,
        check=check,
        operator_adapter=repair_agent,
        file_adapter=file_adapter,
    )
    snapshot, _, failed, stages, _ = _run_group(
        p, [bad_del, good_a, good_b], content=base
    )

    assert repair_agent.calls == 0
    assert file_adapter.calls == 1
    assert file_adapter.context.skipped_operators == [bad_del]
    assert "x = 10" in file_adapter.context.current_content
    assert "after_a = 1" in file_adapter.context.current_content
    assert "from pkg import keep_me" in file_adapter.context.current_content
    assert _stage(stages, good_a) == "deterministic_execution"
    assert _stage(stages, good_b) == "deterministic_execution"
    assert _stage(stages, bad_del) == "file_adapter"
    assert not failed


def test_escalation_commits_maximal_subset_with_multiple_bad_ops(tmp_path):
    base = (
        "import os\n"
        "from pkg import keep_a, keep_b\n\n\n"
        "def a():\n"
        "    return keep_a() + keep_b()\n\n\n"
        "def b():\n"
        "    return 2\n"
    )
    bad_del = op(
        "delete",
        old="from pkg import keep_a, keep_b",
        pre="import os",
        post="def a():",
    )
    bad_syntax = op(
        "insert",
        new="    def broken(",
        pre="def b():",
        post="    return 2",
    )
    good_a = op(
        "insert",
        new="    x = 10",
        pre="def a():",
        post="    return keep_a() + keep_b()",
    )
    good_b = op(
        "insert",
        new="extra_flag = True",
        pre="import os",
        post="from pkg import keep_a, keep_b",
    )
    check = FakeCheck(
        lambda path, updated: (
            [("undefined_name", 5, '"keep_a" is not defined')]
            if "from pkg import keep_a, keep_b" not in updated and "keep_a()" in updated
            else []
        )
    )

    class RecordingFileAdapter(FakeFileAdapter):
        def rewrite(self, context, **kwargs):
            self.context = context
            return super().rewrite(context, **kwargs)

    file_adapter = RecordingFileAdapter()
    p = _pipeline(tmp_path, check=check, file_adapter=file_adapter)
    snapshot, _, failed, stages, _ = _run_group(
        p, [good_b, bad_del, good_a, bad_syntax], content=base
    )

    assert file_adapter.calls == 1
    assert file_adapter.context.skipped_operators == [bad_del, bad_syntax]
    assert "x = 10" in file_adapter.context.current_content
    assert "extra_flag = True" in file_adapter.context.current_content
    assert "broken(" not in file_adapter.context.current_content
    assert _stage(stages, good_a) == "deterministic_execution"
    assert _stage(stages, good_b) == "deterministic_execution"
    assert _stage(stages, bad_del) == "file_adapter"
    assert _stage(stages, bad_syntax) == "file_adapter"
    assert not failed


def test_partial_commit_survives_when_file_adapter_exhausts(tmp_path):
    good = op("insert", new="extra = 3", pre="import os", post="def a():")
    broken = op(
        "insert",
        new="    missing = 4",
        pre="def absent():",
        post="    return value",
    )
    p = _pipeline(tmp_path, file_adapter=FakeFileAdapter(success=False))
    snapshot, applied, failed, stages, telemetry = _run_group(p, [good, broken])

    assert "extra = 3" in snapshot.files["mod.py"]
    assert applied == [good]
    assert failed == [broken]
    assert _stage(stages, good) == "deterministic_execution"
    assert str(broken.stable_id) not in stages
    assert telemetry.rewrite_failures == 1


def test_setup_run_resolves_u8_prompt_patch_while_keeping_u3_for_direct_apply(
    tmp_path, monkeypatch
):
    import backops.runner.pipeline as pipeline_module

    calls = []

    def fake_resolve(
        source_patch,
        project_path,
        *,
        source_commit=None,
        ecosystem="",
        context_lines=None,
    ):
        calls.append(context_lines)
        tag = f"U{context_lines}" if context_lines is not None else "U3"
        return f"--- a/mod.py\n+++ b/mod.py\n@@ -1 +1 @@\n-{tag}\n+new\n", "commit"

    monkeypatch.setattr(pipeline_module, "resolve_source_patch", fake_resolve)
    p = _pipeline(tmp_path)
    p._stages = StageConfig(check_chain=False)
    p._resolve_commit_message = lambda commit: ""

    p._setup_run(
        SimpleNamespace(
            instance_id="i",
            source_patch="",
            source_commit="abc123",
            ecosystem="pypi",
        )
    )

    assert calls == [None, 8]
    assert "-U3" in p._resolved_patch
    assert "-U8" in p._upstream_prompt_patch


def test_skipped_noop_records_separate_executor_evidence_from_agent_claims(tmp_path):
    """``file_state``/``text_match`` come from the Executor, ``agent_summary``
    only from FileAdapter; ``verified_noop_count`` counts ``file_state`` alone."""
    p = _pipeline(tmp_path)
    p._coverage_report = lambda *args, **kwargs: []
    p._unchecked_files = lambda *args: []
    p._file_remapper = FakeRemapper()
    snapshot = CodeSnapshot(
        files={"mod.py": BASE, "dup.py": "import os\nimport sys\n\n\ndef f():\n"}
    )
    state = RunState(base_snapshot=snapshot, current_snapshot=snapshot.fork())
    unchanged = op(
        "replace",
        old="    value = 1",
        new="    value = 1",
        pre="def a():",
        post="    return value",
    )
    replayed = op(
        "insert", new="import sys", pre="import os", post="def f():", path="dup.py"
    )
    p._execute_group([unchanged], state=state)
    p._execute_group([replayed], state=state)
    claimed = op("replace", old="a = 1", new="a = 2", pre="def gone():", post="")
    mark_skipped_noop(
        state,
        [claimed],
        [0],
        source="file_adapter_no_corresponding_file",
        evidence={str(claimed.stable_id): "agent_summary"},
        detail="DefaultVelocityManager is unrelated",
    )
    records = {
        record.operator_id: record
        for record in (
            state.noop_records[str(o.stable_id)] for o in (unchanged, replayed, claimed)
        )
    }
    assert {key: r.evidence for key, r in records.items()} == {
        str(unchanged.stable_id): "file_state",
        str(replayed.stable_id): "text_match",
        str(claimed.stable_id): "agent_summary",
    }
    assert {r.source for r in records.values()} == {
        "executor",
        "file_adapter_no_corresponding_file",
    }
    assert records[str(claimed.stable_id)].detail == (
        "DefaultVelocityManager is unrelated"
    )
    output = p._finalize_run(
        direct_apply_attempted=False,
        direct_attempt=None,
        ordered_operators=[unchanged, replayed, claimed],
        active_operators=[],
        unresolved_operators=[],
        state=state,
    )
    assert [r.operator_id for r in output.noop_records] == [
        str(unchanged.stable_id),
        str(replayed.stable_id),
        str(claimed.stable_id),
    ]
    assert output.verified_noop_count == 1
    assert all(t.resolving_stage == "skipped_noop" for t in output.operator_telemetry)
