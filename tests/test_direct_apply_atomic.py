"""Real-git regressions for atomic file application."""

from __future__ import annotations

import difflib

import pytest
from git import Repo

from backops.runner.pipeline import BackopsPipeline
from shared.patch.patch_ops import split_patch


def _repo(tmp_path, files):
    root = tmp_path / "repo"
    root.mkdir()
    repo = Repo.init(root)
    for path, content in files.items():
        full = root / path
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(content)
    repo.git.add(A=True)
    repo.index.commit("target")
    pipeline = BackopsPipeline.__new__(BackopsPipeline)
    pipeline._project_path = root
    pipeline._target_file_provider = pipeline._build_default_target_file_provider()
    return repo, pipeline


def _diff(path, before, after):
    return "".join(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
        )
    )


def _multi_hunk_case(drift):
    source = "".join(f"value_{i} = {i}\n" for i in range(30))
    edited = source.replace("value_2 = 2\n", "value_2 = 102\nextra = 1\n").replace(
        "value_24 = 24\n", "value_24 = 124\n"
    )
    target = (
        source
        if drift is None
        else source.replace(f"value_{drift} = {drift}\n", f"value_{drift} = -1\n")
    )
    patch = _diff("a.py", source, edited) + _diff("b.py", "b = 1\n", "b = 2\n")
    assert len(list(split_patch(patch))) == 3
    return target, edited, patch


@pytest.mark.parametrize("drift", [None, 2, 24])
def test_multi_hunk_file_applies_whole_or_stays_at_base(tmp_path, drift):
    target, edited, patch = _multi_hunk_case(drift)
    repo, pipeline = _repo(tmp_path, {"a.py": target, "b.py": "b = 1\n"})

    attempt = pipeline._apply_patch_per_file(patch)

    assert attempt is not None
    assert attempt.current_files["b.py"] == "b = 2\n"
    assert attempt.current_files["a.py"] == (edited if drift is None else target)
    assert attempt.success_mode == ("full" if drift is None else "partial")
    assert len(attempt.applied_hunks) == (3 if drift is None else 1)
    assert len(attempt.failed_hunks) == (0 if drift is None else 2)
    assert len(attempt.failed_hunk_reasons) == len(attempt.failed_hunks)
    assert all(attempt.failed_hunk_reasons)
    assert (pipeline._project_path / "a.py").read_text() == target
    assert (pipeline._project_path / "b.py").read_text() == "b = 1\n"
    assert not repo.is_dirty(untracked_files=True)
    assert len(repo.git.worktree("list", "--porcelain").split("worktree ")) == 2


def test_failed_only_file_retains_no_successful_hunks(tmp_path):
    target, _, patch = _multi_hunk_case(24)
    _, pipeline = _repo(tmp_path, {"a.py": target})
    a_patch = "".join(list(split_patch(patch))[:2])

    attempt = pipeline._apply_patch_per_file(a_patch)

    assert attempt is not None
    assert attempt.success_mode == "failed"
    assert attempt.current_files["a.py"] == target
    assert not attempt.applied_hunks
    assert len(attempt.failed_hunks) == 2


def test_created_and_deleted_files_use_dev_null_headers(tmp_path):
    repo, pipeline = _repo(tmp_path, {"gone.py": "gone = 1\n"})
    patch = (
        "--- /dev/null\n+++ b/pkg/new.py\n@@ -0,0 +1 @@\n+new = 1\n"
        "--- a/gone.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-gone = 1\n"
    )

    attempt = pipeline._apply_patch_per_file(patch)

    assert attempt is not None
    assert attempt.success_mode == "full"
    assert attempt.current_files == {"pkg/new.py": "new = 1\n", "gone.py": ""}
    assert not (pipeline._project_path / "pkg").exists()
    assert (pipeline._project_path / "gone.py").read_text() == "gone = 1\n"
    assert not repo.is_dirty(untracked_files=True)


def test_move_halves_stay_out_of_atomic_apply(tmp_path):
    base = (
        "import os\ndef helper():\n    return 1\n\nx = 1\n"
        "filler_6 = 6\nfiller_7 = 7\nfiller_8 = 8\nfiller_9 = 9\ny = 2\nz = 3\n"
    )
    _, pipeline = _repo(tmp_path, {"m.py": base, "n.py": "a = 1\n"})
    patch = (
        "--- a/m.py\n+++ b/m.py\n@@ -1,5 +1,2 @@\n import os\n-def helper():\n-    return 1\n \n x = 1\n"
        "@@ -10,2 +7,4 @@\n y = 2\n+def helper():\n+    return 1\n z = 3\n"
        "--- a/n.py\n+++ b/n.py\n@@ -1 +1 @@\n-a = 1\n+a = 2\n"
    )

    attempt = pipeline._apply_patch_per_file(patch)

    assert attempt is not None
    assert attempt.success_mode == "partial"
    assert len(attempt.move_hunks) == 2
    assert len(attempt.applied_hunks) == 1
    assert not attempt.failed_hunks
    assert attempt.current_files == {"m.py": base, "n.py": "a = 2\n"}
