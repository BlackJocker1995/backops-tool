"""Expanded source diffs preserve selected changes and fixed source context."""

import difflib
import subprocess

import pytest

from backops.core.agents.source_diff import SourceDiffReader


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True)


@pytest.fixture
def source_repo(tmp_path):
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.name", "Test")
    git(tmp_path, "config", "user.email", "test@example.com")
    before = "def process():\n    try:\n        read()\n    except KeyError:\n        old()\n        return\n\ndef other():\n    unchanged()\n"
    (tmp_path / "mod.py").write_text(before)
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "before")
    selected = before.replace("old()", "new()")
    (tmp_path / "mod.py").write_text(
        selected.replace("unchanged()", "unselected_change()")
    )
    (tmp_path / "test_extra.py").write_text("excluded_test()\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "after")
    commit = git(tmp_path, "rev-parse", "HEAD").strip()
    patch = "".join(
        difflib.unified_diff(
            before.splitlines(True),
            selected.splitlines(True),
            fromfile="a/mod.py",
            tofile="b/mod.py",
            n=0,
        )
    )
    return tmp_path, commit, patch


def test_expands_selected_changes_without_worktree_or_commit_extras(source_repo):
    root, commit, patch = source_repo
    (root / "mod.py").write_text("target_worktree_edit()\n")
    reader = SourceDiffReader(root, commit, patch)
    output = reader.view_diff("mod.py")
    assert "except KeyError:" in output
    assert "-        old()" in output
    assert "+        new()" in output
    assert "    unchanged()" in output
    assert "unselected_change" not in output
    assert "target_worktree_edit" not in output
    assert commit in output
    assert "test_extra.py" not in reader.view_diff()
    assert reader.view_diff("test_extra.py").startswith("ERROR:")
    assert (root / "mod.py").read_text() == "target_worktree_edit()\n"


def test_pagination_preserves_diff_and_reports_next_line(source_repo):
    reader = SourceDiffReader(*source_repo)
    first = reader.view_diff("mod.py", max_lines=3)
    assert "continue with start_line=4" in first
    second = reader.view_diff("mod.py", start_line=4)
    complete = reader.view_diff("mod.py")
    assert (
        first.splitlines()[4:7] + second.splitlines()[4:] == complete.splitlines()[4:]
    )
    assert reader.view_diff("mod.py", start_line=9999).startswith("ERROR:")
    assert reader.view_diff("mod.py", context_lines=-1).startswith("ERROR:")


def test_unavailable_or_mismatched_source_is_explicit(source_repo):
    root, commit, patch = source_repo
    assert "source commit unavailable" in SourceDiffReader(root, None, patch).view_diff(
        "mod.py"
    )
    assert "does not match" in SourceDiffReader(
        root, commit, patch.replace("-        old()", "-        nonexistent()")
    ).view_diff("mod.py")


@pytest.mark.parametrize("kind", ["create", "delete", "no_newline"])
def test_file_boundaries(tmp_path, kind):
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.name", "Test")
    git(tmp_path, "config", "user.email", "test@example.com")
    (tmp_path / "keep").write_text("keep\n")
    if kind != "create":
        (tmp_path / "mod.py").write_text("old" if kind == "no_newline" else "old\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "before")
    if kind == "delete":
        (tmp_path / "mod.py").unlink()
    else:
        (tmp_path / "mod.py").write_text("new" if kind == "no_newline" else "new\n")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "after")
    patch = git(tmp_path, "diff", "HEAD^", "HEAD", "--", "mod.py")
    reader = SourceDiffReader(tmp_path, "HEAD", patch)
    output = reader.view_diff("mod.py")
    assert not output.startswith("ERROR:")
    if kind == "create":
        assert "--- /dev/null" in output and "+new" in output
    elif kind == "delete":
        assert "+++ /dev/null" in output and "-old" in output
    else:
        assert output.count("\\ No newline at end of file") == 2
