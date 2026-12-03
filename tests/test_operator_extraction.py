"""Tests for operator extraction: context, merge, moves, whole-file lifecycle, context-less hunks, OperatorExtractor."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from backops.core.execution.op_dependencies import build_dependency_order
from backops.core.operator_extraction.operator_builder import build_operators
from backops.core.operator_extraction.diff_parser import PatchStructureError
from backops.core.operator_extraction.extractor import (
    OperatorExtractor,
    read_blobs_at_ref,
)
from backops.core.models import TextLevel, make_operator


def _diff(*lines: str) -> str:
    return "\n".join(lines) + "\n"


def _mine(diff: str, reader=None):
    return build_operators(diff, instance_id="t", source_file_reader=reader)


def _occurrences(context: str, source: str) -> int:
    run = context.split("\n")
    lines = source.splitlines()
    return sum(
        1 for i in range(len(lines) - len(run) + 1) if lines[i : i + len(run)] == run
    )


_GROWTH_DIFF = _diff(
    "--- a/example.py",
    "+++ b/example.py",
    "@@ -1,7 +1,7 @@",
    " def unrelated_a():",
    " def old_func():",
    "     try:",
    "-        return 0",
    "+        return 1",
    "     finally:",
    " def unrelated_b():",
    " def unrelated_c():",
)
_GROWTH_SOURCE = (
    "def unrelated_a():\n"
    "def old_func():\n"
    "    try:\n"
    "        return 0\n"
    "    finally:\n"
    "def unrelated_b():\n"
    "def unrelated_c():\n"
)


class TestAnchorGrowth:
    def test_reader_shortens_context_to_unique_lines(self) -> None:
        queried: list[str] = []

        def reader(path: str) -> str | None:
            queried.append(path)
            return _GROWTH_SOURCE

        ops = _mine(_GROWTH_DIFF, reader)
        assert queried == ["example.py"]
        assert len(ops) == 1
        assert ops[0].text.pre_context == "    try:"
        assert ops[0].text.post_context == "    finally:"

    def test_ambiguous_context_grows_until_unique(self) -> None:
        source = (
            "def other():\n"
            "    try:\n"
            "        return 0\n"
            "    finally:\n"
            "        pass\n"
            "def old_func():\n"
            "    try:\n"
            "        return 0\n"
            "    finally:\n"
            "        cleanup()\n"
        )
        diff = _diff(
            "--- a/example.py",
            "+++ b/example.py",
            "@@ -6,5 +6,5 @@",
            " def old_func():",
            "     try:",
            "-        return 0",
            "+        return 1",
            "     finally:",
            "         cleanup()",
        )
        op = _mine(diff, lambda _p: source)[0]
        assert op.text.pre_context == "def old_func():\n    try:"
        assert op.text.post_context == "    finally:\n        cleanup()"

    def test_without_reader_uses_fixed_cap(self) -> None:
        op = _mine(_GROWTH_DIFF)[0]
        assert op.text.pre_context == "def unrelated_a():\ndef old_func():\n    try:"
        assert (
            op.text.post_context
            == "    finally:\ndef unrelated_b():\ndef unrelated_c():"
        )

    def test_unreadable_source_uses_fixed_cap(self) -> None:
        op = _mine(_GROWTH_DIFF, lambda _p: None)[0]
        assert "unrelated_a" in op.text.pre_context

    def test_renamed_file_reads_pre_image_path(self) -> None:
        diff = _diff(
            "--- a/src/OldName.java",
            "+++ b/src/NewName.java",
            "@@ -1,3 +1,3 @@",
            " class A {",
            "-  int oldField;",
            "+  int newField;",
            " }",
        )
        queried: list[str] = []

        def reader(path: str) -> str | None:
            queried.append(path)
            return None

        ops = _mine(diff, reader)
        assert queried == ["src/OldName.java"]
        assert ops[0].file_path == "src/NewName.java"


_SHARED_BOUNDARY_DIFF = _diff(
    "--- a/worker.py",
    "+++ b/worker.py",
    "@@ -50,12 +50,12 @@",
    "     if err:",
    "         raise Failure()",
    " ",
    "-    old_call()",
    "+    new_call()",
    "     return",
    " ",
    "-    legacy_cleanup()",
    "+    modern_cleanup()",
    "     return",
    " ",
    " finally_block()",
)

_SEPARATE_DIFF = _diff(
    "--- a/handler.py",
    "+++ b/handler.py",
    "@@ -10,9 +10,9 @@",
    " def handler(request):",
    "-    user = legacy_lookup(request)",
    "+    user = lookup(request)",
    "     a = 1",
    "     b = 2",
    "     c = 3",
    "     d = 4",
    "     e = 5",
    "-    legacy_audit(user)",
    "+    audit(user)",
    "     return user",
)


class TestAdjacentMerge:
    def test_segments_sharing_boundary_weld_into_one_replace(self) -> None:
        ops = _mine(_SHARED_BOUNDARY_DIFF)
        assert len(ops) == 1
        op = ops[0]
        assert op.op_type == "replace"
        assert op.text.old_code == "    old_call()\n    return\n\n    legacy_cleanup()"
        assert op.text.new_code == "    new_call()\n    return\n\n    modern_cleanup()"
        assert op.text.pre_context == "    if err:\n        raise Failure()\n"
        assert op.text.post_context == "    return\n\nfinally_block()"

    def test_segments_with_different_context_stay_separate(self) -> None:
        ops = _mine(_SEPARATE_DIFF)
        assert [op.op_type for op in ops] == ["replace", "replace"]
        assert ops[0].text.post_context == "    a = 1\n    b = 2\n    c = 3"
        assert ops[1].text.pre_context == "    c = 3\n    d = 4\n    e = 5"

    def test_delete_and_insert_sharing_a_line_at_other_indent_stay_split(self) -> None:
        # The shared ")" sits at column 0 while the deleted line is indented:
        # the merged payload would be rebased onto the deleted line's
        # indentation and shift the shared text, so the pair stays two ops.
        diff = _diff(
            "--- a/pkg/mod.py",
            "+++ b/pkg/mod.py",
            "@@ -14,8 +14,10 @@",
            " from pkg import (",
            "     last,",
            "-    removed,",
            " )",
            " ",
            "+if added:",
            "+    pass",
            " next_line()",
        )
        ops = _mine(diff)
        assert [op.op_type for op in ops] == ["delete", "insert"]
        assert ops[0].text.old_code == "    removed,"
        assert ops[0].text.post_context == ")\n"
        assert ops[1].text.pre_context == ")\n"
        assert ops[1].text.new_code == "if added:\n    pass"

    def test_delete_and_insert_sharing_a_line_at_the_same_indent_weld(self) -> None:
        # The shared line and the deleted line are indented alike, so the
        # apply-time rebase is a no-op and the merge is safe.
        diff = _diff(
            "--- a/pkg/tasks.py",
            "+++ b/pkg/tasks.py",
            "@@ -30,8 +30,10 @@",
            " def run():",
            "-    removed()",
            "     shared()",
            " ",
            "+    added()",
            "     tail()",
        )
        ops = _mine(diff)
        assert len(ops) == 1
        assert ops[0].op_type == "replace"
        assert ops[0].text.old_code.splitlines() == ["    removed()", "    shared()"]
        assert ops[0].text.new_code.splitlines() == ["    shared()", "", "    added()"]


class TestSourceProvenance:
    def test_source_hunk_per_segment(self) -> None:
        ops = _mine(_SEPARATE_DIFF)
        full_hunk = "\n".join(_SEPARATE_DIFF.splitlines()[2:])
        assert [op.source_hunk for op in ops] == [full_hunk, full_hunk]
        assert ops[0].source_hunk.startswith("@@ -10,9 +10,9 @@")

    def test_operator_not_from_extractor_has_no_source_hunk(self) -> None:
        op = make_operator(
            "replace", file_path="x.py", text=TextLevel(old_code="a", new_code="b")
        )
        assert op.source_hunk == ""


class TestMoveFusion:
    def test_single_hunk_move_fuses(self) -> None:
        diff = _diff(
            "--- a/app.py",
            "+++ b/app.py",
            "@@ -5,6 +5,6 @@",
            "     setup()",
            "-    if ready:",
            "-        run()",
            "     cleanup()",
            "+    if ready:",
            "+        run()",
            "     finish()",
        )
        ops = _mine(diff)
        assert [op.op_type for op in ops] == ["move"]
        op = ops[0]
        assert op.text.old_code == op.text.new_code == "    if ready:\n        run()\n"
        assert (op.text.pre_context, op.text.post_context) == (
            "    setup()",
            "    cleanup()",
        )
        assert (op.dest_pre_context, op.dest_post_context) == (
            "    cleanup()",
            "    finish()",
        )

    def test_cross_hunk_move_fuses_and_keeps_blank_padding(self) -> None:
        diff = _diff(
            "--- a/service.py",
            "+++ b/service.py",
            "@@ -10,6 +10,3 @@ def start(self):",
            "     self.connect()",
            "-    if self.debug:",
            "-        log_state(self)",
            "-",
            "     self.load_plugins()",
            "     self.serve()",
            "@@ -30,2 +27,5 @@ def start(self):",
            "     self.flush()",
            "+    if self.debug:",
            "+        log_state(self)",
            "+",
            "     self.shutdown()",
        )
        ops = _mine(diff)
        assert [op.op_type for op in ops] == ["move"]
        op = ops[0]
        assert op.text.old_code == "    if self.debug:\n        log_state(self)\n\n"
        assert op.text.pre_context == "    self.connect()"
        assert op.dest_pre_context == "    self.flush()"
        assert op.dest_post_context == "    self.shutdown()"
        assert "@@ -10,6 +10,3 @@" in op.source_hunk
        assert "@@ -30,2 +27,5 @@" in op.source_hunk

    def test_move_beside_unrelated_insert_fuses_only_the_block(self) -> None:
        diff = _diff(
            "--- a/remove.py",
            "+++ b/remove.py",
            "@@ -1,15 +1,15 @@",
            " def remove(self):",
            "     self.items.clear()",
            " ",
            "-    # disable flags",
            "-    for flag in FLAGS:",
            "-        self.unset(flag)",
            "-",
            "     if self.printer:",
            "         self.printer.reset()",
            " ",
            "+    # must run before disabling flags",
            "     if self.marker():",
            "         sync()",
            " ",
            "+    # disable flags",
            "+    for flag in FLAGS:",
            "+        self.unset(flag)",
            "+",
            "     self.teardown()",
        )
        ops = _mine(diff)
        assert [op.op_type for op in ops] == ["insert", "move"]
        insert, move = ops
        assert insert.text.new_code == "    # must run before disabling flags"
        assert move.text.old_code.startswith("    # disable flags\n")
        assert "sync()" in move.dest_pre_context
        assert move.dest_post_context == "    self.teardown()"

    def test_content_differs_keeps_delete_and_insert(self) -> None:
        diff = _diff(
            "--- a/service.py",
            "+++ b/service.py",
            "@@ -10,3 +10,2 @@",
            "     self.connect()",
            "-    log_state(self)",
            "     self.serve()",
            "@@ -30,2 +29,3 @@",
            "     self.flush()",
            "+    log_state(self, verbose=True)",
            "     self.shutdown()",
        )
        assert [op.op_type for op in _mine(diff)] == ["delete", "insert"]

    def test_incomplete_context_keep_split(self) -> None:
        diff = _diff(
            "--- a/tool.py",
            "+++ b/tool.py",
            "@@ -1,3 +1,1 @@",
            " import os",
            "-def helper():",
            "-    return 1",
            "@@ -10,2 +8,4 @@",
            " def main():",
            "+def helper():",
            "+    return 1",
            "     pass",
        )
        ops = _mine(diff)
        assert [op.op_type for op in ops] == ["delete", "insert"]
        assert ops[0].text.post_context == ""


_WHOLE_DELETE_DIFF = _diff(
    "diff --git a/pkg/legacy.py b/pkg/legacy.py",
    "deleted file mode 100644",
    "--- a/pkg/legacy.py",
    "+++ /dev/null",
    "@@ -1,3 +0,0 @@",
    '-"""Legacy."""',
    "-def old():",
    "-    return 1",
)


class TestWholeFileLifecycle:
    def test_whole_file_delete(self) -> None:
        ops = _mine(_WHOLE_DELETE_DIFF)
        assert [op.op_type for op in ops] == ["delete_file"]
        assert ops[0].file_path == "pkg/legacy.py"
        assert ops[0].source_hunk.startswith("@@ -1,3 +0,0 @@")

    def test_whole_file_create_keeps_blank_lines_and_trailing_newline(self) -> None:
        diff = _diff(
            "diff --git a/pkg/new.py b/pkg/new.py",
            "new file mode 100644",
            "--- /dev/null",
            "+++ b/pkg/new.py",
            "@@ -0,0 +1,6 @@",
            '+"""New module."""',
            "+",
            "+",
            "+def main():",
            "+    return 0  ",
            "+",
        )
        ops = _mine(diff)
        assert [op.op_type for op in ops] == ["create_file"]
        assert (
            ops[0].text.new_code
            == '"""New module."""\n\n\ndef main():\n    return 0  \n\n'
        )

    def test_whole_file_create_without_final_newline(self) -> None:
        diff = _diff(
            "--- /dev/null",
            "+++ b/src/index.js",
            "@@ -0,0 +1,2 @@",
            "+export const A = 1;",
            "+export const B = 2;",
            "\\ No newline at end of file",
        )
        ops = _mine(diff)
        assert ops[0].text.new_code == "export const A = 1;\nexport const B = 2;"

    def test_blank_created_file_yields_no_operator(self) -> None:
        diff = _diff("--- /dev/null", "+++ b/pkg/__init__.py", "@@ -0,0 +1 @@", "+")
        assert _mine(diff) == []

    def test_mixed_replace_and_whole_delete(self) -> None:
        diff = (
            _diff(
                "--- a/pkg/conf.py",
                "+++ b/pkg/conf.py",
                "@@ -1,2 +1,2 @@",
                "-OLD = 1",
                "+NEW = 1",
                " KEEP = 2",
            )
            + _WHOLE_DELETE_DIFF
        )
        assert [op.op_type for op in _mine(diff)] == [
            "replace",
            "delete_file",
        ]


class TestContextlessHunks:
    def test_contextless_insert_keeps_empty_context_instead_of_borrowing(self) -> None:
        diff = _diff(
            "--- a/cfg.py",
            "+++ b/cfg.py",
            "@@ -2 +2 @@",
            "-DEBUG = False",
            "+DEBUG = True",
            "@@ -5,0 +6,2 @@",
            "+TIMEOUT = 30",
            "+RETRIES = 3",
            "@@ -9 +11 @@",
            '-LEVEL = "info"',
            '+LEVEL = "warn"',
        )
        ops = _mine(diff)
        assert [op.op_type for op in ops] == ["replace", "insert", "replace"]
        insert = ops[1]
        assert insert.text.new_code == "TIMEOUT = 30\nRETRIES = 3"
        assert (insert.text.pre_context, insert.text.post_context) == ("", "")
        assert insert.source_hunk.startswith("@@ -5,0 +6,2 @@")

    def test_lone_contextless_insert_is_not_dropped(self) -> None:
        diff = _diff("--- a/cfg.py", "+++ b/cfg.py", "@@ -5,0 +6,1 @@", "+TIMEOUT = 30")
        ops = _mine(diff)
        assert [op.op_type for op in ops] == ["insert"]
        assert ops[0].text.new_code == "TIMEOUT = 30"


_VIEWS_BEFORE = """\
import json

from app.models import Item


def list_items(request):
    items = Item.objects.all()
    return json.dumps([item.name for item in items])


def get_item(request, item_id):
    item = Item.objects.get(pk=item_id)
    return json.dumps({"name": item.name})


def delete_item(request, item_id):
    item = Item.objects.get(pk=item_id)
    item.delete()
    return json.dumps({"deleted": True})
"""

_VIEWS_AFTER = """\
import json

from app.models import Item
from app.permissions import require_owner


def list_items(request):
    items = Item.objects.all()
    return json.dumps([item.name for item in items])


def get_item(request, item_id):
    item = _load(item_id)
    return json.dumps({"name": item.name})


def delete_item(request, item_id):
    item = _load(item_id)
    require_owner(request, item)
    item.delete()
    return json.dumps({"deleted": True})


def _load(item_id):
    return Item.objects.get(pk=item_id)
"""


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.com",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


@pytest.fixture
def views_repo(tmp_path: Path) -> tuple[Path, str, str, str]:
    """Repo with a base commit and a fix commit; returns (repo, base, fix, diff)."""
    repo = tmp_path / "repo"
    (repo / "app").mkdir(parents=True)
    _git(repo, "init", "-q")
    (repo / "app" / "views.py").write_text(_VIEWS_BEFORE)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD").strip()
    (repo / "app" / "views.py").write_text(_VIEWS_AFTER)
    _git(repo, "commit", "-q", "-am", "fix")
    fix = _git(repo, "rev-parse", "HEAD").strip()
    diff = _git(repo, "show", "--format=", fix)
    return repo, base, fix, diff


class TestMinerEndToEnd:
    def test_realistic_multi_hunk_python_diff(self, views_repo) -> None:
        repo, _base, fix, diff = views_repo
        ops = OperatorExtractor(project_path=repo, source_commit=fix).mine(
            diff, "views_1"
        )
        assert [op.op_type for op in ops] == ["insert", "replace", "replace", "insert"]
        assert {op.file_path for op in ops} == {"app/views.py"}

        import_op, get_op, delete_op, load_op = ops
        assert import_op.text.new_code == "from app.permissions import require_owner"
        assert import_op.text.pre_context == "from app.models import Item"
        assert import_op.text.post_context == "\n\ndef list_items(request):"

        assert get_op.text.old_code == "    item = Item.objects.get(pk=item_id)"
        assert get_op.text.pre_context == "def get_item(request, item_id):"

        assert (
            delete_op.text.new_code
            == "    item = _load(item_id)\n    require_owner(request, item)"
        )
        assert delete_op.text.pre_context == "def delete_item(request, item_id):"
        assert delete_op.text.post_context == "    item.delete()"

        # The two blank lines git emits before the appended helper are part
        # of the payload: the backported file must keep them.
        assert (
            load_op.text.new_code
            == "\n\ndef _load(item_id):\n    return Item.objects.get(pk=item_id)"
        )
        assert load_op.text.post_context == ""

        for op in ops:
            for context in (op.text.pre_context, op.text.post_context):
                if context:
                    assert _occurrences(context, _VIEWS_BEFORE) == 1, context

        assert build_dependency_order(ops) == [import_op, load_op, get_op, delete_op]

    def test_read_blobs_skips_missing_paths_and_trees(self, views_repo) -> None:
        repo, base, _fix, _diff_text = views_repo
        blobs = read_blobs_at_ref(repo, base, ["app", "app/views.py", "app/absent.py"])
        assert blobs == {"app/views.py": _VIEWS_BEFORE}

    def test_unresolvable_parent_commit_raises(self, views_repo) -> None:
        repo, base, _fix, diff = views_repo
        agent = OperatorExtractor(project_path=repo, source_commit=base)
        with pytest.raises(PatchStructureError, match="cannot resolve"):
            agent.mine(diff, "views_1")

    def test_edited_file_absent_at_parent_commit_raises(self, views_repo) -> None:
        repo, _base, fix, diff = views_repo
        ghost = _diff(
            "--- a/app/ghost.py",
            "+++ b/app/ghost.py",
            "@@ -1 +1 @@",
            "-a = 1",
            "+a = 2",
        )
        agent = OperatorExtractor(project_path=repo, source_commit=fix)
        with pytest.raises(PatchStructureError, match="app/ghost.py"):
            agent.mine(diff + ghost, "views_1")

    def test_without_repository_mines_with_fixed_cap(self, views_repo) -> None:
        _repo, _base, _fix, diff = views_repo
        ops = OperatorExtractor().mine(diff, "views_1")
        # 3-line context make the delete_item edit and the appended helper
        # share a boundary, so they weld into one replace.
        assert [op.op_type for op in ops] == ["insert", "replace", "replace"]
        assert ops[1].text.pre_context == "\n\ndef get_item(request, item_id):"
        assert ops[2].text.old_code.endswith('    return json.dumps({"deleted": True})')
        assert ops[2].text.new_code.endswith(
            "def _load(item_id):\n    return Item.objects.get(pk=item_id)"
        )
        assert ops[2].text.post_context == ""

    def test_whole_file_diff_grows_context_past_three_line_hunk(
        self, tmp_path: Path
    ) -> None:
        # Repeat a 3-line pre/post block in two functions so a standard -U3
        # diff cannot make either side unique, while whole-file diff growth
        # reaches the enclosing function header and keeps source_hunk compact.
        padding = [f"    # pad {i}" for i in range(90)]
        before_lines = [
            "def first():",
            "    a = 1",
            "    b = 2",
            "    c = 3",
            "    target_old()",
            "    d = 4",
            "    e = 5",
            "    f = 6",
            "",
            *padding,
            "def second():",
            "    a = 1",
            "    b = 2",
            "    c = 3",
            "    other()",
            "    d = 4",
            "    e = 5",
            "    f = 6",
            "",
        ]
        after_lines = [
            "    target_new()" if ln == "    target_old()" else ln
            for ln in before_lines
        ]
        repo = tmp_path / "repo"
        repo.mkdir()
        _git(repo, "init", "-q")
        (repo / "mod.py").write_text("\n".join(before_lines))
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "base")
        (repo / "mod.py").write_text("\n".join(after_lines))
        _git(repo, "commit", "-q", "-am", "fix")
        fix = _git(repo, "rev-parse", "HEAD").strip()
        diff = _git(repo, "show", "--format=", fix)

        ops = OperatorExtractor(project_path=repo, source_commit=fix).mine(
            diff, "wide_ctx_1"
        )
        assert len(ops) == 1
        op = ops[0]
        assert "def first():" in op.text.pre_context
        assert _occurrences(op.text.pre_context, "\n".join(before_lines)) == 1
        assert len(op.source_hunk.splitlines()) <= 15

    def test_partial_hunk_diff_keeps_whole_file_context_without_reextracting_excluded_hunks(
        self, tmp_path: Path
    ) -> None:
        # Simulate partial direct_apply: commit touches two separated regions
        # in the same file, and mine() is called with only the second hunk.
        padding = [f"    # pad {i}" for i in range(90)]
        before_lines = [
            "def first():",
            "    a = 1",
            "    b = 2",
            "    c = 3",
            "    already_applied_old()",
            "    d = 4",
            "    e = 5",
            "    f = 6",
            "",
            *padding,
            "def second():",
            "    a = 1",
            "    b = 2",
            "    c = 3",
            "    remaining_old()",
            "    d = 4",
            "    e = 5",
            "    f = 6",
            "",
        ]
        after_lines = [
            "    already_applied_new()"
            if ln == "    already_applied_old()"
            else ("    remaining_new()" if ln == "    remaining_old()" else ln)
            for ln in before_lines
        ]
        repo = tmp_path / "repo"
        repo.mkdir()
        _git(repo, "init", "-q")
        (repo / "mod.py").write_text("\n".join(before_lines))
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "base")
        (repo / "mod.py").write_text("\n".join(after_lines))
        _git(repo, "commit", "-q", "-am", "fix")
        fix = _git(repo, "rev-parse", "HEAD").strip()
        full_diff = _git(repo, "show", "--format=", fix)

        from shared.patch.patch_ops import split_patch

        fragments = list(split_patch(full_diff))
        assert len(fragments) == 2
        only_second = fragments[1]

        ops = OperatorExtractor(project_path=repo, source_commit=fix).mine(
            only_second, "partial_1"
        )
        assert len(ops) == 1
        op = ops[0]
        assert op.text.old_code == "    remaining_old()"
        assert op.text.new_code == "    remaining_new()"
        assert "def second():" in op.text.pre_context
        assert op.anchor is not None
        assert op.anchor.old_line_start == before_lines.index("    remaining_old()") + 1

    def test_compact_source_hunk_keeps_eight_context_lines(
        self, tmp_path: Path
    ) -> None:
        pre_block = [f"    pre_{i} = {i}" for i in range(12)]
        post_block = [f"    post_{i} = {i}" for i in range(12)]
        padding = [f"    # pad {i}" for i in range(90)]
        before_lines = [
            "def first():",
            *pre_block,
            "    target_old()",
            *post_block,
            "",
            *padding,
            "def second():",
            *pre_block,
            "    target_old()",
            *post_block,
            "",
        ]
        after_lines = list(before_lines)
        after_lines[1 + len(pre_block)] = "    target_new()"
        repo = tmp_path / "repo"
        repo.mkdir()
        _git(repo, "init", "-q")
        (repo / "mod.py").write_text("\n".join(before_lines) + "\n")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "base")
        (repo / "mod.py").write_text("\n".join(after_lines) + "\n")
        _git(repo, "commit", "-q", "-am", "fix")
        fix = _git(repo, "rev-parse", "HEAD").strip()
        diff = _git(repo, "show", "--format=", fix)

        ops = OperatorExtractor(project_path=repo, source_commit=fix).mine(
            diff, "compact_u8"
        )
        assert len(ops) == 1
        hunk_lines = ops[0].source_hunk.splitlines()
        assert "     pre_4 = 4" in hunk_lines
        assert "     post_7 = 7" in hunk_lines
        assert "     pre_3 = 3" not in hunk_lines
        assert "     post_8 = 8" not in hunk_lines
