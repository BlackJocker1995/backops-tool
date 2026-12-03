"""Corresponding-file mode: the FileAdapter locates the moved file and edits it there."""

from types import SimpleNamespace

import pytest

from backops.core.operator_extraction.diff_parser import PatchStructureError

from backops.core.locator.file_remapper import FilePathRemapper
from backops.core.models import (
    FileAdapterResult,
    StageSpan,
    TextLevel,
    make_operator,
)
from backops.core.operator_extraction.file_list import build_patch_file_list
from backops.runner.pipeline import BackopsPipeline
from backops.runner.run_state import (
    GroupTelemetry as _GroupTelemetry,
    RunState as _RunState,
)
from shared.llm.usage import TokenUsage


GOLDEN = "--- a/src/gone.py\n+++ b/src/gone.py\n@@ -1 +1 @@\n-old = 1\n+new = 2\n"


class FakeFileAdapter:
    token_usage_details = TokenUsage()

    def __init__(self, result):
        self.result = result
        self.contexts = []

    def rewrite(self, context, *, existence_check=None, check_chain=None):
        self.contexts.append(context)
        return self.result


def _pipeline(tmp_path, file_adapter):
    pipeline = BackopsPipeline.__new__(BackopsPipeline)
    pipeline._project_path = tmp_path
    pipeline._file_list = build_patch_file_list(GOLDEN)
    pipeline._resolved_patch = GOLDEN
    pipeline._source_commit = None
    pipeline._file_adapter = file_adapter
    pipeline._existence_check = None
    pipeline._commit_message = ""
    # The real __init__ always pairs the pipeline with a remapper; the
    # corresponding_file path reads its locator findings.
    pipeline._file_remapper = FilePathRemapper(tmp_path, SimpleNamespace(), "test")
    return pipeline


def test_recover_corresponding_file_builds_corresponding_file_context(tmp_path):
    (tmp_path / "real").mkdir()
    (tmp_path / "real" / "impl.py").write_text("value = 1\n")
    file_adapter = FakeFileAdapter(
        FileAdapterResult(
            success=True,
            target_path="real/impl.py",
            files={"real/impl.py": "value = 2\n"},
        )
    )
    pipeline = _pipeline(tmp_path, file_adapter)
    operator = make_operator(
        "replace",
        file_path="src/gone.py",
        text=TextLevel(old_code="old = 1", new_code="new = 2"),
    )
    telemetry = _GroupTelemetry()

    recovered = pipeline._recover_missing_file(
        "src/gone.py", [operator], telemetry=telemetry
    )

    assert recovered == file_adapter.result
    context = file_adapter.contexts[0]
    assert context.corresponding_file_mode
    assert context.upstream_patch == GOLDEN
    assert "different path" in context.skip_reasons[str(operator.stable_id)]
    assert telemetry.rewrite_attempted and telemetry.rewrite_succeeded


def test_recover_corresponding_file_failure_is_recorded(tmp_path):
    file_adapter = FakeFileAdapter(FileAdapterResult(success=False, error="no luck"))
    pipeline = _pipeline(tmp_path, file_adapter)
    telemetry = _GroupTelemetry()

    recovered = pipeline._recover_missing_file("src/gone.py", [], telemetry=telemetry)

    assert recovered is None
    assert telemetry.rewrite_failures == 1


def test_missing_file_routing_requires_a_compiled_file_list_entry(tmp_path):
    pipeline = _pipeline(tmp_path, FakeFileAdapter(FileAdapterResult(success=False)))
    assert pipeline._require_patch_file_entry("src/gone.py").change_kind == "modify"
    with pytest.raises(
        PatchStructureError, match="operator path absent from patch file_list"
    ):
        pipeline._require_patch_file_entry("unknown/path.py")
    pipeline._file_list = None
    with pytest.raises(
        PatchStructureError, match="patch file_list has not been compiled"
    ):
        pipeline._require_patch_file_entry("src/gone.py")


def test_missing_file_list_never_starts_file_adapter(tmp_path):
    file_adapter = FakeFileAdapter(FileAdapterResult(success=False))
    pipeline = _pipeline(tmp_path, file_adapter)
    with pytest.raises(
        PatchStructureError, match="operator path absent from patch file_list"
    ):
        pipeline._recover_missing_file("unknown.py", [], telemetry=_GroupTelemetry())
    assert not file_adapter.contexts


def test_missing_file_recovery_rejects_a_delete_change_kind(tmp_path):
    delete_patch = "--- a/src/gone.py\n+++ /dev/null\n@@ -1 +0 @@\n-old = 1\n"
    file_adapter = FakeFileAdapter(FileAdapterResult(success=False))
    pipeline = _pipeline(tmp_path, file_adapter)
    pipeline._resolved_patch = delete_patch
    pipeline._file_list = build_patch_file_list(delete_patch)
    with pytest.raises(
        PatchStructureError,
        match="missing-file recovery requires a create or modify change_kind",
    ):
        pipeline._recover_missing_file("src/gone.py", [], telemetry=_GroupTelemetry())
    assert not file_adapter.contexts


def test_coverage_requires_the_compiled_file_list(tmp_path):
    from backops.core.models import CodeSnapshot

    pipeline = _pipeline(tmp_path, FakeFileAdapter(FileAdapterResult(success=False)))
    pipeline._file_list = None
    snapshot = CodeSnapshot(files={})
    with pytest.raises(
        PatchStructureError, match="patch file_list has not been compiled"
    ):
        pipeline._coverage_report(
            snapshot,
            snapshot,
            operators=[],
            resolving_stage_map={},
            direct_attempt=None,
            diverted={},
        )


def test_no_corresponding_file_marks_ops_skipped_noop_and_justified(tmp_path):
    from backops.core.models import CodeSnapshot

    file_adapter = FakeFileAdapter(
        FileAdapterResult(
            success=True,
            no_corresponding_file=True,
            summary="searched repo; feature does not exist on target",
            token_usage=11,
        )
    )
    pipeline = _pipeline(tmp_path, file_adapter)
    pipeline._stages = SimpleNamespace(file_adapter=True)
    pipeline._overlay = SimpleNamespace(write=lambda files: None)
    pipeline._remap_log = {}
    operator = make_operator(
        "replace",
        file_path="src/gone.py",
        text=TextLevel(old_code="old = 1", new_code="new = 2"),
    )
    telemetry = _GroupTelemetry()
    base = CodeSnapshot(files={})
    state = _RunState(
        base_snapshot=base,
        current_snapshot=base.fork(),
        telemetry=telemetry,
    )

    pipeline._execute_unresolved_files([operator], state=state)

    after = state.current_snapshot
    assert after.files == {}
    assert not state.applied_ops
    assert not state.failed_ops
    assert not state.diverted
    assert state.resolving_stage_map[str(operator.stable_id)] == "skipped_noop"
    record = state.noop_records[str(operator.stable_id)]
    assert (record.source, record.evidence) == (
        "file_adapter_no_corresponding_file",
        "agent_summary",
    )
    assert record.detail == "searched repo; feature does not exist on target"
    assert state.telemetry.rewrite_attempted and state.telemetry.rewrite_succeeded
    entries = pipeline._coverage_report(
        base,
        after,
        operators=[operator],
        resolving_stage_map=state.resolving_stage_map,
        direct_attempt=None,
        diverted=state.diverted,
    )
    assert len(entries) == 1
    assert entries[0].status == "justified"
    assert "no corresponding file" in entries[0].detail


def test_recovered_file_records_file_adapter_stage_spans(tmp_path):
    from backops.core.models import CodeSnapshot

    (tmp_path / "real").mkdir()
    (tmp_path / "real" / "impl.py").write_text("value = 1\n")
    file_adapter = FakeFileAdapter(
        FileAdapterResult(
            success=True,
            target_path="real/impl.py",
            files={"real/impl.py": "value = 2\n"},
        )
    )
    pipeline = _pipeline(tmp_path, file_adapter)
    pipeline._stages = SimpleNamespace(file_adapter=True)
    pipeline._overlay = SimpleNamespace(write=lambda files: None)
    pipeline._remap_log = {}
    operator = make_operator(
        "replace",
        file_path="src/gone.py",
        text=TextLevel(old_code="old = 1", new_code="new = 2"),
    )
    state = _RunState(
        base_snapshot=CodeSnapshot(files={}),
        current_snapshot=CodeSnapshot(files={}),
    )

    pipeline._execute_unresolved_files([operator], state=state)

    # The recovered file's baseline is registered during the merge, so the
    # span points at base line 1 (`value = 1`), the line the recovery replaced.
    assert state.stage_spans == [
        StageSpan(
            file_path="real/impl.py", stage="file_adapter", base_start=1, base_end=1
        )
    ]
    assert state.applied_ops == [operator]
    assert state.resolving_stage_map[str(operator.stable_id)] == "file_adapter"
    assert state.diverted == {"src/gone.py": "real/impl.py"}
    assert state.requested_paths == ["real/impl.py"]
    assert state.current_snapshot.files == {"real/impl.py": "value = 2\n"}


def test_remapper_create_decision_routes_modify_file_to_create_mode_with_preimage(
    tmp_path,
):
    from git import Repo

    from backops.core.file_adapter.prompts import build_file_adapter_user_prompt

    repo = Repo.init(tmp_path)
    repo.config_writer().set_value("user", "name", "Tester").release()
    repo.config_writer().set_value("user", "email", "tester@example.com").release()
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "gone.py").write_text("existing = 0\nold = 1\n")
    repo.git.add(A=True)
    preimage = repo.index.commit("preimage")
    (tmp_path / "src" / "gone.py").write_text("existing = 0\nnew = 2\n")
    repo.git.add(A=True)
    fix = repo.index.commit("fix")
    (tmp_path / "src" / "gone.py").unlink()
    repo.git.add(A=True)
    target = repo.index.commit("target without gone")
    repo.git.checkout("--detach", target.hexsha)

    file_adapter = FakeFileAdapter(
        FileAdapterResult(
            success=True,
            target_path="src/gone.py",
            files={"src/gone.py": "existing = 0\nnew = 2\n"},
        )
    )
    pipeline = _pipeline(tmp_path, file_adapter)
    pipeline._source_commit = fix.hexsha
    pipeline._file_remapper._findings["src/gone.py"] = {
        "status": "create",
        "reason": "other patch files reference src/gone.py",
    }
    operator = make_operator(
        "replace",
        file_path="src/gone.py",
        text=TextLevel(old_code="old = 1", new_code="new = 2"),
    )
    telemetry = _GroupTelemetry()

    recovered = pipeline._recover_missing_file(
        "src/gone.py", [operator], telemetry=telemetry
    )

    assert recovered == file_adapter.result
    context = file_adapter.contexts[0]
    assert context.create_mode is True
    assert context.corresponding_file_mode is False
    assert context.source_preimage == "existing = 0\nold = 1\n"
    prompt = build_file_adapter_user_prompt(context)
    assert "UPSTREAM PRE-IMAGE CONTENT" in prompt
    assert "existing = 0" in prompt
    assert preimage.hexsha != fix.hexsha
