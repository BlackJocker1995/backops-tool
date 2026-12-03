"""PatchFileList: the source patch compiled into a per-file acceptance spec."""

import pytest

from shared.patch.patch_ops import split_patch

from backops.core.operator_extraction.file_list import build_patch_file_list


def test_file_list_classifies_modify_create_delete():
    patch = (
        "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x = 1\n+y = 1\n"
        "--- /dev/null\n+++ b/pkg/new.py\n@@ -0,0 +1 @@\n+n = 1\n"
        "--- a/gone.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-g = 1\n"
        "--- a/a.py\n+++ b/a.py\n@@ -5 +5 @@\n-z = 1\n+z = 2\n"
    )

    file_list = build_patch_file_list(patch)

    assert [entry.path for entry in file_list.files] == [
        "a.py",
        "pkg/new.py",
        "gone.py",
    ]
    assert {entry.path: entry.change_kind for entry in file_list.files} == {
        "a.py": "modify",
        "pkg/new.py": "create",
        "gone.py": "delete",
    }
    assert file_list.path_set() == {"a.py", "pkg/new.py", "gone.py"}


def test_empty_patch_yields_empty_file_list():
    assert build_patch_file_list("").files == ()
    assert build_patch_file_list("not a diff\n").files == ()


def test_create_then_modify_merges_into_one_create_entry():
    patch = (
        "--- /dev/null\n+++ b/new.py\n@@ -0,0 +1 @@\n+a = 1\n"
        "--- a/new.py\n+++ b/new.py\n@@ -1 +1 @@\n-a = 1\n+a = 2\n"
    )

    file_list = build_patch_file_list(patch)

    assert len(file_list.files) == 1
    entry = file_list.files[0]
    assert entry.path == "new.py"
    assert entry.change_kind == "create"


@pytest.mark.parametrize(
    "hunk",
    [
        "@@ -1,2 +1,2 @@\n--- x.py\n+--- y.py\n context\n",
        "@@ -1 +1 @@\n--- a/fake.py\n+++ b/fake.py\n",
    ],
)
def test_header_like_changed_lines_preserve_file_and_hunk(hunk):
    patch = "--- a/m.py\n+++ b/m.py\n" + hunk
    file_list = build_patch_file_list(patch)
    assert len(file_list.files) == 1
    assert file_list.files[0].path == "m.py"
    assert file_list.files[0].change_kind == "modify"
    assert list(split_patch(patch)) == [patch]
