"""Tests for unified-diff parsing, segment splitting / context growth and move pairing."""

from __future__ import annotations

import pytest

from backops.core.operator_extraction.diff_parser import (
    DiffHunk,
    detect_move_pairs,
    detect_segment_move_pairs,
    infer_semantic_op_type,
    is_change_or_blank_pm,
    is_semantic_change_line,
    normalized_content_lines,
    PatchStructureError,
    parse_hunks,
    render_hunk_fragment,
    segment_text,
    split_hunk_segments,
)


def _diff(*lines: str) -> str:
    return "\n".join(lines) + "\n"


def _single(diff: str) -> DiffHunk:
    hunks = parse_hunks(diff)
    assert len(hunks) == 1
    return hunks[0]


_DELETED_FILE = _diff(
    "diff --git a/pkg/legacy.py b/pkg/legacy.py",
    "deleted file mode 100644",
    "index 67446a85e968..000000000000",
    "--- a/pkg/legacy.py",
    "+++ /dev/null",
    "@@ -1,3 +0,0 @@",
    '-"""Legacy helpers."""',
    "-def old():",
    "-    return 1",
)

_EMPTIED_FILE = _diff(
    "diff --git a/pkg/empty.py b/pkg/empty.py",
    "index 9405325..e69de29 100644",
    "--- a/pkg/empty.py",
    "+++ b/pkg/empty.py",
    "@@ -1,2 +0,0 @@",
    "-a = 1",
    "-b = 2",
)

_NEW_FILE = _diff(
    "diff --git a/src/util.js b/src/util.js",
    "new file mode 100644",
    "index 000000000000..9405325",
    "--- /dev/null",
    "+++ b/src/util.js",
    "@@ -0,0 +1,2 @@",
    "+export const A = 1;",
    "+export const B = 2;",
)

_PARTIAL_DELETE = _diff(
    "diff --git a/pkg/mod.py b/pkg/mod.py",
    "--- a/pkg/mod.py",
    "+++ b/pkg/mod.py",
    "@@ -5,3 +5,0 @@",
    "-c = 3",
    "-d = 4",
    "-e = 5",
)


class TestParseHunks:
    def test_deleted_file_is_flagged(self) -> None:
        h = _single(_DELETED_FILE)
        assert h.file_path == "pkg/legacy.py"
        assert h.file_deleted is True
        assert h.file_created is False
        assert h.is_whole_file_delete is True

    def test_emptied_file_is_not_header_delete(self) -> None:
        h = _single(_EMPTIED_FILE)
        assert (h.old_start, h.new_start, h.new_count) == (1, 0, 0)
        assert h.file_deleted is False
        assert h.is_whole_file_delete is False
        assert h.is_whole_file_create is False

    def test_new_file_is_flagged_as_created(self) -> None:
        h = _single(_NEW_FILE)
        assert h.file_created is True
        assert h.file_deleted is False
        assert h.is_whole_file_delete is False
        assert h.is_whole_file_create is True
        assert h.old_file_path == ""

    def test_partial_delete_is_not_whole_file(self) -> None:
        h = _single(_PARTIAL_DELETE)
        assert h.file_deleted is False
        assert h.is_whole_file_delete is False
        assert h.is_whole_file_create is False

    def test_multifile_diff_flags_only_deleted_file(self) -> None:
        hunks = parse_hunks(_PARTIAL_DELETE + _DELETED_FILE)
        assert [h.file_path for h in hunks] == ["pkg/mod.py", "pkg/legacy.py"]
        assert [h.is_whole_file_delete for h in hunks] == [False, True]
        assert hunks[0].lines == ["-c = 3", "-d = 4", "-e = 5"]

    def test_rename_keeps_pre_image_path(self) -> None:
        h = _single(
            _diff(
                "--- a/src/Old.java",
                "+++ b/src/New.java",
                "@@ -1,3 +1,3 @@",
                " class A {",
                "-  int oldName;",
                "+  int newName;",
                " }",
            )
        )
        assert h.file_path == "src/New.java"
        assert h.old_file_path == "src/Old.java"

    def test_removed_line_starting_with_dashes_stays_in_hunk(self) -> None:
        h = _single(
            _diff(
                "--- a/src/count.js",
                "+++ b/src/count.js",
                "@@ -1,3 +1,3 @@",
                " function tick() {",
                "---counter;",
                "+++counter;",
                " }",
            )
        )
        assert h.lines == [" function tick() {", "---counter;", "+++counter;", " }"]
        assert segment_text(h.lines) == ("--counter;", "++counter;")

    def test_omitted_counts_default_to_one(self) -> None:
        h = _single(
            _diff("--- a/x.py", "+++ b/x.py", "@@ -2 +2 @@", "-a = 1", "+a = 2")
        )
        assert (h.old_start, h.old_count, h.new_start, h.new_count) == (2, 1, 2, 1)

    def test_combined_diff_of_a_merge_commit_is_refused(self) -> None:
        combined = _diff(
            "diff --cc arch/x86/Kconfig",
            "index 4fff6ed46e90,29a7b69a1316..10a6251f58f3",
            "--- a/arch/x86/Kconfig",
            "+++ b/arch/x86/Kconfig",
            "@@@ -2633,6 -2633,31 +2633,32 @@@ config MITIGATION_RFDS",
            " \t  stored in floating point",
            "-\tdefault SPECTRE_BHI_AUTO",
            "++\tdefault SPECTRE_BHI_ON",
        )
        with pytest.raises(
            PatchStructureError, match="combined diff of a merge commit"
        ):
            parse_hunks(combined)

    def test_mixed_unified_and_combined_diff_is_refused(self) -> None:
        unified = _diff(
            "diff --git a/a.py b/a.py",
            "--- a/a.py",
            "+++ b/a.py",
            "@@ -1 +1 @@",
            "-x = 1",
            "+x = 2",
        )
        combined = _diff(
            "diff --cc b.py",
            "--- a/b.py",
            "+++ b/b.py",
            "@@@ -1 -1 +1 @@@",
            "  x = 1",
            " -x = 2",
            "++x = 3",
        )
        for patch in (unified + combined, combined + unified):
            with pytest.raises(
                PatchStructureError, match="combined diff of a merge commit"
            ):
                parse_hunks(patch)


class TestLineClassification:
    def test_segment_text_keeps_blank_lines_and_strips_trailing_space(self) -> None:
        lines = ["-x = 1  ", "-", "+y = 2", " z"]
        assert segment_text(lines) == ("x = 1\n", "y = 2")
        # A context line inside the changed region belongs to both sides.
        assert segment_text(["-a", " c", "-b", " d"]) == ("a\nc\nb", "c")
        assert segment_text([" a", " b"]) == ("", "")

    def test_change_line_predicates(self) -> None:
        assert is_semantic_change_line("+x")
        assert not is_semantic_change_line("+   ")
        assert is_change_or_blank_pm("+")
        assert not is_change_or_blank_pm(" x")

    def test_infer_semantic_op_type(self) -> None:
        def hunk(*lines: str) -> DiffHunk:
            return DiffHunk("f.py", 1, 1, 1, 1, list(lines))

        assert infer_semantic_op_type(hunk("-a", "+b")) == "replace"
        assert infer_semantic_op_type(hunk(" a", "-b")) == "delete"
        assert infer_semantic_op_type(hunk(" a", "+# note")) == "insert"
        assert infer_semantic_op_type(hunk(" a", "+", "-")) is None
        assert infer_semantic_op_type(hunk(" a", "+", " b")) == "insert"
        assert infer_semantic_op_type(hunk(" a", "-", " b")) == "delete"
        # A deletion that leaves a blank line behind replaces text with it.
        assert infer_semantic_op_type(hunk(" a", "-x", " ", "-y", " b")) == "replace"
        assert infer_semantic_op_type(hunk(" a", "-", "+code", " b")) == "replace"
        assert infer_semantic_op_type(hunk(" a", "-code", "+", " b")) == "replace"

    def test_render_hunk_fragment(self) -> None:
        h = DiffHunk("f.py", 3, 2, 4, 2, [" a", "-b", "+c"])
        assert render_hunk_fragment(h) == "@@ -3,2 +4,2 @@\n a\n-b\n+c"

    def test_normalized_content_lines(self) -> None:
        assert normalized_content_lines("  a\n\n\tb  \n") == ["a", "b"]


class TestSplitHunkSegments:
    def test_no_change_returns_whole_hunk(self) -> None:
        lines = [" a", " b"]
        assert split_hunk_segments(lines) == [(lines, 0)]

    def test_blank_only_group_is_its_own_segment(self) -> None:
        lines = [" a", "+", " b", " c", "+code", " d"]
        segments = split_hunk_segments(lines)
        assert [segment_text(seg) for seg, _ in segments] == [
            ("", ""),
            ("", "code"),
        ]

    def test_growth_stops_as_soon_as_pair_is_unique(self) -> None:
        lines = [" line A", " line B", "-OLD", "+NEW", " line D", " line E"]
        source = ["line A", "line B", "OLD", "line D", "line E"]
        assert split_hunk_segments(lines, source_lines=source) == [
            ([" line B", "-OLD", "+NEW", " line D"], 1)
        ]

    def test_pre_grows_before_post_when_ambiguous(self) -> None:
        lines = [" before2", " dup", "-OLD", "+NEW", " post1", " tail"]
        source = ["before2", "dup", "OLD", "post1", "tail", "unrelated1", "dup", "x"]
        assert split_hunk_segments(lines, source_lines=source) == [
            ([" before2", " dup", "-OLD", "+NEW", " post1"], 0)
        ]

    def test_post_keeps_growing_after_pre_hits_boundary(self) -> None:
        lines = [" dup", "-OLD", "+NEW", " dup", " tail"]
        source = ["dup", "OLD", "dup", "tail", "dup"]
        assert split_hunk_segments(lines, source_lines=source) == [
            ([" dup", "-OLD", "+NEW", " dup", " tail"], 0)
        ]

    def test_line_unique_only_by_indentation_keeps_context_growing(self) -> None:
        # ")" at column 0 occurs once, but lines holding only ")" occur 3 times.
        lines = [
            " from pkg import (",
            "     Last,",
            "+    Added,",
            " )",
            " from other import x",
        ]
        source = [
            "from pkg import (",
            "    Last,",
            ")",
            "from other import x",
            "def f():",
            "    call(",
            "        )",
            "    )",
        ]
        assert split_hunk_segments(lines, source_lines=source) == [(lines, 0)]

    def test_multi_line_context_counts_source_lines_with_other_indentation(
        self,
    ) -> None:
        # The pair ")" + "from other import x" occurs twice: once as shown,
        # once indented inside a function.
        lines = ["     Last,", "+    Added,", " )", " from other import x"]
        source = [
            "     Last,",
            ")",
            "from other import x",
            "def f():",
            "        )",
            "   from other import x",
        ]
        assert split_hunk_segments(lines, source_lines=source) == [(lines, 0)]

    def test_boundary_stop_accepts_ambiguous_context(self) -> None:
        lines = ["-PRIOR_OLD", "+PRIOR_NEW", " dup", "-OLD", "+NEW", " post1"]
        source = ["dup", "post1", "elsewhere", "dup", "tail"]
        segments = split_hunk_segments(lines, source_lines=source)
        assert len(segments) == 2
        assert segments[0] == (["-PRIOR_OLD", "+PRIOR_NEW", " dup"], 0)
        assert segments[1] == ([" dup", "-OLD", "+NEW", " post1"], 2)

    def test_without_source_uses_fixed_three_line_cap(self) -> None:
        lines = [" l1", " l2", " l3", " l4", "-OLD", "+NEW", " l5", " l6", " l7", " l8"]
        assert split_hunk_segments(lines, source_lines=None) == [
            ([" l2", " l3", " l4", "-OLD", "+NEW", " l5", " l6", " l7"], 1)
        ]

    def test_blank_context_lines_join_one_change_group(self) -> None:
        lines = [" a", "-b", " ", "+c", " d"]
        assert split_hunk_segments(lines) == [(lines, 0)]


class TestDetectMovePairs:
    def test_single_hunk_move_pair(self) -> None:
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
        pairs = detect_move_pairs(parse_hunks(diff))
        assert len(pairs) == 1
        assert pairs[0].single_hunk
        assert pairs[0].origin_idx == pairs[0].dest_idx == 0
        assert pairs[0].block == "    if ready:\n        run()"

    def test_blocks_without_code_never_pair(self) -> None:
        javadoc = _diff(
            "--- a/A.java",
            "+++ b/A.java",
            "@@ -1,6 +1,6 @@",
            " /**",
            "- *",
            "  * Returns the code.",
            "+ *",
            "  */",
            " class A {}",
        )
        assert detect_move_pairs(parse_hunks(javadoc)) == []
        brace = _diff(
            "--- a/a.js",
            "+++ b/a.js",
            "@@ -1,3 +1,2 @@",
            " f();",
            "-}",
            " g();",
            "@@ -8,2 +7,3 @@",
            " h();",
            "+}",
            " k();",
        )
        hunks = parse_hunks(brace)
        assert detect_move_pairs(hunks) == []
        assert detect_segment_move_pairs(hunks) == []

    def test_same_position_reindent_is_not_a_move(self) -> None:
        diff = _diff(
            "--- a/app.py",
            "+++ b/app.py",
            "@@ -1,2 +1,2 @@",
            " a()",
            "-  b()",
            "+    b()",
        )
        assert detect_move_pairs(parse_hunks(diff)) == []

    def test_content_differs_is_not_a_move(self) -> None:
        diff = _diff(
            "--- a/app.py",
            "+++ b/app.py",
            "@@ -1,3 +1,3 @@",
            "-    if a():",
            "+    if b():",
            "         bar()",
            "     baz()",
        )
        assert detect_move_pairs(parse_hunks(diff)) == []

    def test_one_to_many_pairs_first_insert_only(self) -> None:
        diff = _diff(
            "--- a/app.py",
            "+++ b/app.py",
            "@@ -1,3 +1,2 @@",
            "-    foo()",
            "     ctx1()",
            "     ctx2()",
            "@@ -4,2 +4,3 @@",
            "     ctx3()",
            "+    foo()",
            "@@ -7,1 +8,2 @@",
            "     ctx4()",
            "+    foo()",
        )
        pairs = detect_move_pairs(parse_hunks(diff))
        assert [(p.origin_idx, p.dest_idx, p.single_hunk) for p in pairs] == [
            (0, 1, False)
        ]

    def test_cross_file_hunks_not_paired(self) -> None:
        diff = _diff(
            "--- a/a.py",
            "+++ b/a.py",
            "@@ -1,1 +0,0 @@",
            "-    foo()",
            "--- a/b.py",
            "+++ b/b.py",
            "@@ -0,0 +1,1 @@",
            "+    foo()",
        )
        assert detect_move_pairs(parse_hunks(diff)) == []

    def test_segment_pairs_ignore_unrelated_insert(self) -> None:
        segments = [
            DiffHunk("a.py", 1, 9, 1, 9, [" x()", "-    moved()", " y()"]),
            DiffHunk("a.py", 1, 9, 1, 9, [" y()", "+    # new note", " z()"]),
            DiffHunk("a.py", 1, 9, 1, 9, [" z()", "+    moved()", " w()"]),
        ]
        pairs = detect_segment_move_pairs(segments)
        assert [(p.origin_idx, p.dest_idx) for p in pairs] == [(0, 2)]
        assert pairs[0].block == "    moved()"


def test_header_like_changed_lines_are_not_file_headers():
    diff = _diff(
        "--- a/old.py",
        "+++ b/new.py",
        "@@ -1,2 +1,2 @@",
        " keep",
        "--- old text",
        "+++ new text",
        "\\ No newline at end of file",
        "--- a/next.py",
        "+++ b/next.py",
        "@@ -1 +1 @@",
        "-x",
        "+y",
    )
    hunks = parse_hunks(diff)
    assert [(h.old_file_path, h.file_path) for h in hunks] == [
        ("old.py", "new.py"),
        ("next.py", "next.py"),
    ]
    assert hunks[0].lines == [
        " keep",
        "--- old text",
        "+++ new text",
        "\\ No newline at end of file",
    ]
