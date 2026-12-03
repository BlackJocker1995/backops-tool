"""GumTree locator tests: node-mapping locate over a synthetic git repo.

The bridge matcher is faked deterministically (leaves matched by unique
label, ancestors by agreeing node type), so these tests run without the JVM;
one test exercises the real bridge when the local tools dir provides it.
"""

from __future__ import annotations

import subprocess
from collections import defaultdict
from pathlib import Path

import pytest

from backops.core.execution import gumtree_locate
from backops.core.execution.gumtree_locate import (
    GumTreeLocator,
    _gumtree_tools,
    _ladder_levels,
    _match_all_in_region,
    _match_old_in_region,
    _parse_flat_nodes,
)
from backops.core.models import OperatorAnchor, TextLevel, make_operator

PREIMAGE = (
    "class Widget:\n"
    "    def handle(self, request):\n"
    "        x = 1\n"
    "        return x\n"
    "\n"
    "    def process(self, payload):\n"
    "        y = 2\n"
    "        return y\n"
)

# Same file with drifted surroundings: a new statement above the edit, a
# comment change, and an extra blank line -- x = 1 itself is untouched.
TARGET = (
    "class Widget:\n"
    "    def handle(self, request):\n"
    "        guard = request is not None\n"
    "        # keep the counter\n"
    "        x = 1\n"
    "        return x\n"
    "\n"
    "    def process(self, payload):\n"
    "        y = 2\n"
    "        return y\n"
)


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    )


@pytest.fixture()
def repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    (repo / "base.py").write_text(PREIMAGE, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    (repo / "base.py").write_text("# fix\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "fix")
    fix = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return repo, fix


def _fake_bridge(gumtree_dir, java, pairs):
    """Deterministic stand-in for the JVM bridge.

    Leaves with a label that is unique on both sides map to each other, and
    each mapped pair extends upward while node types agree.
    """
    mappings = []
    for pre_payload, post_payload in pairs:
        post_by_label = defaultdict(list)
        for idx, rec in enumerate(post_payload):
            if rec[2]:
                post_by_label[rec[2]].append(idx)
        pre_by_label = defaultdict(list)
        for idx, rec in enumerate(pre_payload):
            if rec[2]:
                pre_by_label[rec[2]].append(idx)
        mapping: dict[int, int] = {}
        for label, pre_indices in pre_by_label.items():
            post_indices = post_by_label.get(label, [])
            if len(pre_indices) != 1 or len(post_indices) != 1:
                continue
            a, b = pre_indices[0], post_indices[0]
            while a >= 0 and b >= 0 and pre_payload[a][1] == post_payload[b][1]:
                mapping[a] = b
                a = pre_payload[a][0]
                b = post_payload[b][0]
        mappings.append(mapping)
    return mappings


@pytest.fixture()
def locator(repo, monkeypatch) -> GumTreeLocator:
    repo_path, fix = repo
    monkeypatch.setattr(
        gumtree_locate, "_gumtree_tools", lambda: (Path("/x"), Path("/x/java"))
    )
    locator = GumTreeLocator(repo_path, fix)
    monkeypatch.setattr(gumtree_locate, "_run_bridge", _fake_bridge)
    return locator


def _replace_op(old: str, new: str, line_start: int, line_end: int):
    return make_operator(
        "replace",
        file_path="base.py",
        text=TextLevel(old_code=old, new_code=new),
        anchor=OperatorAnchor(
            old_line_start=line_start,
            old_line_end=line_end,
        ),
    )


def test_replace_located_through_mapped_member(locator):
    op = _replace_op("        x = 1", "        x = 42", 3, 3)
    resolution = locator.resolve(op, TARGET)
    assert resolution is not None
    assert resolution.span is not None
    assert TARGET[resolution.span[0] : resolution.span[1]] == "        x = 1"


def test_insert_after_mapped_member(locator):
    op = make_operator(
        "insert",
        file_path="base.py",
        text=TextLevel(new_code="        z = 3"),
        anchor=OperatorAnchor(
            old_line_start=8,
            old_line_end=8,
        ),
    )
    resolution = locator.resolve(op, TARGET)
    assert resolution is not None
    assert resolution.insert_at is not None
    inserted = (
        TARGET[: resolution.insert_at] + "z = 3\n" + TARGET[resolution.insert_at :]
    )
    # lands between the y = 2 / return y statements of process in the target
    assert "y = 2\nz = 3\n        return y" in inserted


def test_insert_into_target_without_trailing_newline(locator):
    # Regression: a mapped last statement in a file with no trailing newline
    # must yield insert_at == len(target), never len(target) + 1.
    target = TARGET.rstrip("\n")
    op = make_operator(
        "insert",
        file_path="base.py",
        text=TextLevel(new_code="        z = 3"),
        anchor=OperatorAnchor(
            old_line_start=len(PREIMAGE.splitlines()) + 1,
            old_line_end=len(PREIMAGE.splitlines()) + 1,
        ),
    )
    resolution = locator.resolve(op, target)
    assert resolution is not None
    assert resolution.insert_at is not None
    assert 0 <= resolution.insert_at <= len(target)


def test_stale_payload_abstains(locator):
    op = _replace_op("        guard = 7", "        guard = 8", 3, 3)
    assert locator.resolve(op, TARGET) is None


def test_no_anchor_abstains(locator):
    op = make_operator(
        "replace",
        file_path="base.py",
        text=TextLevel(old_code="        x = 1", new_code="        x = 42"),
    )
    assert locator.resolve(op, TARGET) is None


def test_unmapped_region_abstains(locator, monkeypatch):
    monkeypatch.setattr(
        gumtree_locate, "_run_bridge", lambda gumtree_dir, java, pairs: [{}]
    )
    op = _replace_op("        x = 1", "        x = 42", 3, 3)
    assert locator.resolve(op, TARGET) is None


@pytest.mark.skipif(_gumtree_tools() is None, reason="gumtree bridge not installed")
def test_real_bridge_replace(repo):
    repo_path, fix = repo
    locator = GumTreeLocator(repo_path, fix)
    assert locator.available
    op = _replace_op("        x = 1", "        x = 42", 3, 3)
    resolution = locator.resolve(op, TARGET)
    assert resolution is not None
    assert resolution.span is not None
    assert TARGET[resolution.span[0] : resolution.span[1]] == "        x = 1"


def test_js_and_c_function_body_members_locate_via_gumtree(tmp_path: Path, monkeypatch):
    js_pre = (
        "function handle(cond) {\n"
        "    if (cond) {\n"
        "        let inner_only = 1;\n"
        "    }\n"
        "    let target_stmt = 9;\n"
        "    return target_stmt;\n"
        "}\n"
    )
    js_tgt = (
        "function handle(cond) {\n"
        "    // drifted comment\n"
        "    if (cond) {\n"
        "        let inner_only = 1;\n"
        "    }\n"
        "    let target_stmt = 9;\n"
        "    return target_stmt;\n"
        "}\n"
    )
    c_pre = (
        "int handle(int cond) {\n"
        "    if (cond) {\n"
        "        int inner_only = 1;\n"
        "    }\n"
        "    return 0;\n"
        "}\n"
    )
    c_tgt = (
        "int handle(int cond) {\n"
        "    /* drifted */\n"
        "    if (cond) {\n"
        "        int inner_only = 1;\n"
        "    }\n"
        "    return 0;\n"
        "}\n"
    )
    repo = tmp_path / "poly_repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    (repo / "mod.js").write_text(js_pre, encoding="utf-8")
    (repo / "mod.c").write_text(c_pre, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    (repo / "mod.js").write_text("# fix\n", encoding="utf-8")
    (repo / "mod.c").write_text("# fix\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "fix")
    fix = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    monkeypatch.setattr(
        gumtree_locate, "_gumtree_tools", lambda: (Path("/x"), Path("/x/java"))
    )
    loc = GumTreeLocator(repo, fix)
    monkeypatch.setattr(gumtree_locate, "_run_bridge", _fake_bridge)

    js_replace = make_operator(
        "replace",
        file_path="mod.js",
        text=TextLevel(
            old_code="    let target_stmt = 9;", new_code="    let target_stmt = 42;"
        ),
        anchor=OperatorAnchor(
            old_line_start=5,
            old_line_end=5,
        ),
    )
    js_res = loc.resolve(js_replace, js_tgt)
    assert js_res is not None
    assert js_res.span is not None
    assert js_tgt[js_res.span[0] : js_res.span[1]] == "    let target_stmt = 9;"

    # Insert right after the closed if-block in C: must land outside the `}`,
    # never inside the `if` body after `int inner_only = 1;`.
    c_insert = make_operator(
        "insert",
        file_path="mod.c",
        text=TextLevel(new_code="    int after_if = 2;"),
        anchor=OperatorAnchor(
            old_line_start=5,
            old_line_end=5,
        ),
    )
    c_res = loc.resolve(c_insert, c_tgt)
    assert c_res is not None
    assert c_res.insert_at is not None
    c_inserted = (
        c_tgt[: c_res.insert_at] + "    int after_if = 2;\n" + c_tgt[c_res.insert_at :]
    )
    assert "    }\n    int after_if = 2;\n    return 0;" in c_inserted


def test_r2_ladder_walks_named_levels_across_deep_nesting():
    src = (
        "class Outer:\n"
        "    def run(self, items, flag):\n"
        "        if flag:\n"
        "            for item in items:\n"
        "                while item > 0:\n"
        "                    x = item - 1\n"
        "        return 0\n"
    )
    nodes = _parse_flat_nodes(src, "deep.py")
    assert nodes is not None
    stmt = next(
        i
        for i, n in enumerate(nodes)
        if n.type == "expression_statement" and src[n.start : n.end] == "x = item - 1"
    )
    levels = _ladder_levels(nodes, stmt)
    assert [nodes[i].type for i in levels] == [
        "expression_statement",
        "block",
        "block",
    ]
    # Second block must be run()'s body, never Outer's class body.
    assert nodes[nodes[levels[1]].parent].type == "while_statement"
    assert nodes[nodes[levels[2]].parent].type == "function_definition"


def test_replace_uses_r2_def_body_when_deeply_nested_inner_levels_unmapped(
    tmp_path: Path, monkeypatch
):
    pre = (
        "class Outer:\n"
        "    def run(self, items, flag):\n"
        "        if flag:\n"
        "            for item in items:\n"
        "                while item > 0:\n"
        "                    x = item - 1\n"
        "        return 0\n"
    )
    tgt = (
        "class Outer:\n"
        "    def run(self, items, flag):\n"
        "        # drifted comment\n"
        "        if flag:\n"
        "            for item in items:\n"
        "                while item > 0:\n"
        "                    x = item - 1\n"
        "        return 0\n"
    )
    repo = tmp_path / "r2_repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    (repo / "deep.py").write_text(pre, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    (repo / "deep.py").write_text("# fix\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "fix")
    fix = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    pre_nodes = _parse_flat_nodes(pre, "deep.py")
    tgt_nodes = _parse_flat_nodes(tgt, "deep.py")
    assert pre_nodes is not None and tgt_nodes is not None
    pre_def_body = next(
        i
        for i, n in enumerate(pre_nodes)
        if n.type == "block" and pre_nodes[n.parent].type == "function_definition"
    )
    tgt_def_body = next(
        i
        for i, n in enumerate(tgt_nodes)
        if n.type == "block" and tgt_nodes[n.parent].type == "function_definition"
    )

    monkeypatch.setattr(
        gumtree_locate, "_gumtree_tools", lambda: (Path("/x"), Path("/x/java"))
    )
    loc = GumTreeLocator(repo, fix)
    # Only the enclosing def body is mapped; stmt and inner blocks are unmapped.
    monkeypatch.setattr(
        gumtree_locate, "_run_bridge", lambda *_args: [{pre_def_body: tgt_def_body}]
    )

    op = make_operator(
        "replace",
        file_path="deep.py",
        text=TextLevel(
            old_code="                    x = item - 1",
            new_code="                    x = item - 2",
        ),
        anchor=OperatorAnchor(
            old_line_start=6,
            old_line_end=6,
        ),
    )
    res = loc.resolve(op, tgt)
    assert res is not None
    assert res.span is not None
    assert tgt[res.span[0] : res.span[1]] == "                    x = item - 1"


def test_insert_never_climbs_to_ancestor_boundary_when_adjacent_unmapped(
    tmp_path: Path, monkeypatch
):
    pre = "def handle():\n    first = 1\n    second = 2\n\ndef tail():\n    return 0\n"
    tgt = (
        "def handle():\n"
        "    first_changed = 10\n"
        "    second = 2\n"
        "\n"
        "def tail():\n"
        "    return 0\n"
    )
    repo = tmp_path / "ins_repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    (repo / "m.py").write_text(pre, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    (repo / "m.py").write_text("# fix\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "fix")
    fix = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    pre_nodes = _parse_flat_nodes(pre, "m.py")
    tgt_nodes = _parse_flat_nodes(tgt, "m.py")
    assert pre_nodes is not None and tgt_nodes is not None

    def _find(nodes, ntype, snippet):
        src = pre if nodes is pre_nodes else tgt
        return next(
            i
            for i, n in enumerate(nodes)
            if n.type == ntype and src[n.start : n.end] == snippet
        )

    pre_block = next(
        i
        for i, n in enumerate(pre_nodes)
        if n.type == "block" and pre_nodes[n.parent].type == "function_definition"
    )
    tgt_block = next(
        i
        for i, n in enumerate(tgt_nodes)
        if n.type == "block" and tgt_nodes[n.parent].type == "function_definition"
    )
    pre_second = _find(pre_nodes, "expression_statement", "second = 2")
    tgt_second = _find(tgt_nodes, "expression_statement", "second = 2")

    monkeypatch.setattr(
        gumtree_locate, "_gumtree_tools", lambda: (Path("/x"), Path("/x/java"))
    )
    loc = GumTreeLocator(repo, fix)
    op = make_operator(
        "insert",
        file_path="m.py",
        text=TextLevel(new_code="    mid = 99"),
        anchor=OperatorAnchor(
            old_line_start=3,
            old_line_end=3,
        ),
    )

    # 1) prev (`first = 1`) is unmapped, block is mapped, next (`second = 2`) is mapped:
    # must fall through to `next` inside handle(), never climb `prev` to block end.
    monkeypatch.setattr(
        gumtree_locate,
        "_run_bridge",
        lambda *_args: [{pre_block: tgt_block, pre_second: tgt_second}],
    )
    res = loc.resolve(op, tgt)
    assert res is not None and res.insert_at is not None
    inserted = tgt[: res.insert_at] + "    mid = 99\n" + tgt[res.insert_at :]
    assert "    first_changed = 10\n    mid = 99\n    second = 2" in inserted

    # 2) Neither adjacent statement is mapped, only the enclosing block is mapped:
    # must abstain rather than inserting before/after the whole function body.
    loc_abstain = GumTreeLocator(repo, fix)
    monkeypatch.setattr(
        gumtree_locate,
        "_run_bridge",
        lambda *_args: [{pre_block: tgt_block}],
    )
    assert loc_abstain.resolve(op, tgt) is None


def test_resolve_span_uses_line_extended_region_for_first_statement(
    tmp_path: Path, monkeypatch
):
    pre = "def handle(cond):\n    if cond:\n        x = 1\n    return 0\n"
    tgt_exact = "def handle(cond):\n    if cond:\n        x = 1\n    return 0\n"
    tgt_outdented = "def handle(cond):\n    x = 1\n    return 0\n"

    repo = tmp_path / "r3_repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    (repo / "m.py").write_text(pre, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    (repo / "m.py").write_text("# fix\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "fix")
    fix = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    pre_nodes = _parse_flat_nodes(pre, "m.py")
    assert pre_nodes is not None
    pre_stmt = next(
        i
        for i, n in enumerate(pre_nodes)
        if n.type == "expression_statement" and pre[n.start : n.end] == "x = 1"
    )

    op = make_operator(
        "replace",
        file_path="m.py",
        text=TextLevel(old_code="        x = 1", new_code="        x = 2"),
        anchor=OperatorAnchor(
            old_line_start=3,
            old_line_end=3,
        ),
    )
    monkeypatch.setattr(
        gumtree_locate, "_gumtree_tools", lambda: (Path("/x"), Path("/x/java"))
    )

    for tgt, expected in (
        (tgt_exact, "        x = 1"),
        (tgt_outdented, "    x = 1\n"),
    ):
        tgt_nodes = _parse_flat_nodes(tgt, "m.py")
        assert tgt_nodes is not None
        tgt_stmt = next(
            i
            for i, n in enumerate(tgt_nodes)
            if n.type == "expression_statement" and tgt[n.start : n.end] == "x = 1"
        )
        loc = GumTreeLocator(repo, fix)
        # Only the statement node itself is mapped (no ancestor block fallback).
        monkeypatch.setattr(
            gumtree_locate,
            "_run_bridge",
            lambda *_a, m=(pre_stmt, tgt_stmt): [{m[0]: m[1]}],
        )
        res = loc.resolve(op, tgt)
        assert res is not None and res.span is not None
        assert tgt[res.span[0] : res.span[1]] == expected


def test_match_old_in_region_never_overflows_shorter_region_or_wraps_last_line():
    target = "def f():\n    x = 1\n    y = 2\n"
    # Region covers only line 1 ("    x = 1"); 2-line old_code must not overflow into line 2.
    line1_start = target.index("    x = 1")
    line1_end = line1_start + len("    x = 1")
    assert (
        _match_old_in_region(target, (line1_start, line1_end), "x = 1\ny = 2") is None
    )

    # Raw mid-line region on the last line must not wrap lo back to line 0.
    last_target = "    x = 1\n    y = 2\n    z = 3\n"
    z_start = last_target.index("z = 3")
    z_end = z_start + len("z = 3")
    assert _match_old_in_region(last_target, (z_start, z_end), "x = 1") is None
    assert _match_old_in_region(last_target, (z_start, z_end), "z = 3") == (
        z_start,
        z_end,
    )
    # Stripped match on a raw mid-line region must still see that line itself.
    assert _match_old_in_region(last_target, (z_start, z_end), "        z = 3") == (
        last_target.index("    z = 3"),
        len(last_target),
    )


def test_r4_match_all_abstains_on_multiple_occurrences():
    # Three identical exact occurrences inside the region -> ambiguous, must abstain.
    target = (
        "def f():\n"
        "    step()\n"
        "    pad_a = 1\n"
        "    pad_b = 2\n"
        "    step()\n"
        "    pad_c = 3\n"
        "    step()\n"
    )
    region = (target.index("    step()"), len(target))
    all_exact = _match_all_in_region(target, region, "    step()")
    assert len(all_exact) == 3
    assert _match_old_in_region(target, region, "    step()") is None

    # Reindented (stripped) multi-hit inside region also abstains.
    assert _match_old_in_region(target, region, "        step()") is None

    # Unique exact-indent match takes precedence over a reindented occurrence.
    mixed = "def g():\n    step()\n        step()\n    pad_tail = 9999\n"
    mixed_region = (mixed.index("    step()"), len(mixed))
    assert _match_old_in_region(mixed, mixed_region, "    step()") == (
        mixed.index("    step()"),
        mixed.index("    step()") + len("    step()"),
    )

    # Prefix of a longer line must never count as an exact match.
    prefix_target = "    x = 10\n    x = 1\n"
    assert _match_old_in_region(
        prefix_target, (0, len(prefix_target)), "    x = 1"
    ) == (
        prefix_target.rindex("    x = 1"),
        prefix_target.rindex("    x = 1") + len("    x = 1"),
    )


def test_r4_multiple_identical_spans_abstain():
    target = "xx\nmid_\nxx\n"
    region = (0, len(target) - 1)  # [0, 10); matches [0,2) and [8,10)
    assert _match_all_in_region(target, region, "xx") == [(0, 2), (8, 10)]
    assert _match_old_in_region(target, region, "xx") is None


def test_r4_locator_abstains_on_multiple_hits_in_mapped_block(
    tmp_path: Path, monkeypatch
):
    pre = "def f():\n    keep = 0\n    reset()\n    return 1\n"
    # Target has two `reset()` calls inside f()'s body -> ambiguous, must abstain.
    tgt = (
        "def f():\n"
        "    reset()\n"
        "    alpha = 1\n"
        "    beta = 2\n"
        "    reset()\n"
        "    gamma = 3\n"
        "    delta = 4\n"
        "    epsilon = 5\n"
        "    return 1\n"
    )
    repo = tmp_path / "r4_repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    (repo / "m.py").write_text(pre, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    (repo / "m.py").write_text("# fix\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "fix")
    fix = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    pre_nodes = _parse_flat_nodes(pre, "m.py")
    tgt_nodes = _parse_flat_nodes(tgt, "m.py")
    assert pre_nodes is not None and tgt_nodes is not None
    pre_block = next(
        i
        for i, n in enumerate(pre_nodes)
        if n.type == "block" and pre_nodes[n.parent].type == "function_definition"
    )
    tgt_block = next(
        i
        for i, n in enumerate(tgt_nodes)
        if n.type == "block" and tgt_nodes[n.parent].type == "function_definition"
    )

    monkeypatch.setattr(
        gumtree_locate, "_gumtree_tools", lambda: (Path("/x"), Path("/x/java"))
    )
    loc = GumTreeLocator(repo, fix)
    # Statement itself is unmapped; only the enclosing def block is mapped.
    monkeypatch.setattr(
        gumtree_locate, "_run_bridge", lambda *_args: [{pre_block: tgt_block}]
    )
    op = make_operator(
        "replace",
        file_path="m.py",
        text=TextLevel(old_code="    reset()", new_code="    reset_v2()"),
        anchor=OperatorAnchor(
            old_line_start=3,
            old_line_end=3,
        ),
    )
    assert loc.resolve(op, tgt) is None


def test_python_insert_after_compound_if_uses_statement_indent_not_body_indent(
    tmp_path: Path, monkeypatch
):
    pre = (
        "def parse(items):\n"
        "    for item in items:\n"
        "        if item:\n"
        "            inner = 1\n"
        "\n"
        "        after_if = 2\n"
    )
    tgt = (
        "def _parse(items):\n"
        "    for item in items:\n"
        "        if item:\n"
        "            inner = 1\n"
        "\n"
        "        after_if = 2\n"
    )
    repo = tmp_path / "py_compound_repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    (repo / "m.py").write_text(pre, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    (repo / "m.py").write_text("# fix\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "fix")
    fix = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    pre_nodes = _parse_flat_nodes(pre, "m.py")
    tgt_nodes = _parse_flat_nodes(tgt, "m.py")
    assert pre_nodes is not None and tgt_nodes is not None
    pre_if = next(i for i, n in enumerate(pre_nodes) if n.type == "if_statement")
    tgt_if = next(i for i, n in enumerate(tgt_nodes) if n.type == "if_statement")
    pre_next = next(
        i
        for i, n in enumerate(pre_nodes)
        if n.type == "expression_statement" and pre[n.start : n.end] == "after_if = 2"
    )
    tgt_next = next(
        i
        for i, n in enumerate(tgt_nodes)
        if n.type == "expression_statement" and tgt[n.start : n.end] == "after_if = 2"
    )

    monkeypatch.setattr(
        gumtree_locate, "_gumtree_tools", lambda: (Path("/x"), Path("/x/java"))
    )
    loc = GumTreeLocator(repo, fix)

    # 1) Sibling insert after `if item:` via mapped prev_idx -> 8 spaces, not 12.
    sibling_op = make_operator(
        "insert",
        file_path="m.py",
        text=TextLevel(
            new_code="        check = 1",
            pre_context="            inner = 1\n",
            post_context="        after_if = 2\n",
        ),
        anchor=OperatorAnchor(
            old_line_start=6,
            old_line_end=6,
        ),
    )
    monkeypatch.setattr(gumtree_locate, "_run_bridge", lambda *_a: [{pre_if: tgt_if}])
    res_sibling = loc.resolve(sibling_op, tgt)
    assert res_sibling is not None
    assert res_sibling.indent == "        "

    # 2) Insert inside `if item:` body after `inner = 1` -> 12 spaces.
    inner_op = make_operator(
        "insert",
        file_path="m.py",
        text=TextLevel(
            new_code="            extra = 1",
            pre_context="            inner = 1\n",
            post_context="        after_if = 2\n",
        ),
        anchor=OperatorAnchor(
            old_line_start=5,
            old_line_end=5,
        ),
    )
    res_inner = loc.resolve(inner_op, tgt)
    assert res_inner is not None
    assert res_inner.indent == "            "

    # 3) Sibling fallback via next_idx preceded by a blank line -> 8 spaces.
    loc_next = GumTreeLocator(repo, fix)
    monkeypatch.setattr(
        gumtree_locate, "_run_bridge", lambda *_a: [{pre_next: tgt_next}]
    )
    res_next = loc_next.resolve(sibling_op, tgt)
    assert res_next is not None
    assert res_next.indent == "        "


def _identity_repo(tmp_path: Path, file_name: str, text: str) -> tuple[Path, str]:
    repo = tmp_path / f"site_{file_name.replace('.', '_')}"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    (repo / file_name).write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    (repo / file_name).write_text("# fix\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "fix")
    fix = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return repo, fix


def _resolve_same_tree(
    tmp_path: Path, monkeypatch, file_name: str, text: str, line: int, payload: str
):
    """Resolve an insert against the identical tree with identity mapping."""
    repo, fix = _identity_repo(tmp_path, file_name, text)
    nodes = _parse_flat_nodes(text, file_name)
    assert nodes is not None
    monkeypatch.setattr(
        gumtree_locate, "_gumtree_tools", lambda: (Path("/x"), Path("/x/java"))
    )
    locator = GumTreeLocator(repo, fix)
    monkeypatch.setattr(
        gumtree_locate,
        "_run_bridge",
        lambda *_a: [{i: i for i in range(len(nodes))}],
    )
    op = make_operator(
        "insert",
        file_path=file_name,
        text=TextLevel(new_code=payload),
        anchor=OperatorAnchor(
            old_line_start=line,
            old_line_end=line,
        ),
    )
    return locator.resolve(op, text)


def test_same_tree_statement_gap_preserves_position(tmp_path, monkeypatch):
    src = "def handle():\n    first()\n    second()\n"
    res = _resolve_same_tree(tmp_path, monkeypatch, "m.py", src, 3, "    added()")
    assert res is not None
    assert res.insert_at == src.index("    second()")


def test_same_tree_function_entry_stays_inside_body(tmp_path, monkeypatch):
    src = "before = 0\n\ndef handle():\n    existing()\n"
    res = _resolve_same_tree(tmp_path, monkeypatch, "m.py", src, 4, "    added()")
    assert res is not None
    assert res.insert_at == src.index("    existing()")
    assert res.indent == "    "


def test_same_tree_function_end_stays_inside_body(tmp_path, monkeypatch):
    src = "def handle():\n    existing()\n\nafter = 1\n"
    res = _resolve_same_tree(tmp_path, monkeypatch, "m.py", src, 3, "    added()")
    assert res is not None
    assert res.insert_at == len("def handle():\n    existing()\n")
    assert "existing()\n" in src[: res.insert_at]


@pytest.mark.parametrize(
    ("file_name", "src", "line", "payload"),
    [
        (
            "m.py",
            "before = 0\nitems = [\n    first,\n    second,\n]\nafter = 1\n",
            4,
            "    added,",
        ),
        (
            "m.py",
            "result = call(\n    first,\n    second,\n)\nafter = 1\n",
            3,
            "    added,",
        ),
        (
            "o.js",
            "const before = 0;\nconst options = {\n    first: 1,\n"
            "    second: 2,\n};\nconst after = 1;\n",
            4,
            "    added: 3,",
        ),
        (
            "i.c",
            "int before = 0;\nint items[] = {\n    1,\n    2,\n};\nint after = 1;\n",
            4,
            "    3,",
        ),
    ],
)
def test_expression_member_insert_abstains(
    tmp_path, monkeypatch, file_name, src, line, payload
):
    # A payload that joins a list/call/object/initializer has no
    # statement-member site; identical trees must abstain rather than
    # relocate the insert outside the expression.
    assert (
        _resolve_same_tree(tmp_path, monkeypatch, file_name, src, line, payload) is None
    )


def test_mapped_member_in_other_container_rejected(tmp_path, monkeypatch):
    # Source site is the gap between first()/second() in handle().  When the
    # two members map into different containers and no mapped container can
    # arbitrate, the layer abstains; with only the in-place member mapped it
    # resolves through that member.
    pre = "def handle():\n    first()\n    second()\n\ndef other():\n    unrelated()\n"
    repo, fix = _identity_repo(tmp_path, "m.py", pre)
    pre_nodes = _parse_flat_nodes(pre, "m.py")
    tgt = (
        "def handle():\n"
        "    first_changed()\n"
        "    second()\n"
        "\n"
        "def other():\n"
        "    unrelated()\n"
    )
    tgt_nodes = _parse_flat_nodes(tgt, "m.py")

    def find(nodes, text, snippet, node_type):
        return next(
            i
            for i, n in enumerate(nodes)
            if n.type == node_type and text[n.start : n.end] == snippet
        )

    pre_first = find(pre_nodes, pre, "first()", "expression_statement")
    pre_second = find(pre_nodes, pre, "second()", "expression_statement")
    tgt_unrelated = find(tgt_nodes, tgt, "unrelated()", "expression_statement")
    tgt_second = find(tgt_nodes, tgt, "second()", "expression_statement")

    monkeypatch.setattr(
        gumtree_locate, "_gumtree_tools", lambda: (Path("/x"), Path("/x/java"))
    )
    loc = GumTreeLocator(repo, fix)
    op = make_operator(
        "insert",
        file_path="m.py",
        text=TextLevel(new_code="    added()"),
        anchor=OperatorAnchor(
            old_line_start=3,
            old_line_end=3,
        ),
    )
    # Both members map but into different containers: contradictory evidence.
    monkeypatch.setattr(
        gumtree_locate,
        "_run_bridge",
        lambda *_a: [
            {pre_first: tgt_unrelated, pre_second: tgt_second},
        ],
    )
    assert loc.resolve(op, tgt) is None

    # Only the left member maps, with no mapped container to confirm or
    # refute it: single-sided member evidence is used as-is.
    loc_left = GumTreeLocator(repo, fix)
    monkeypatch.setattr(
        gumtree_locate, "_run_bridge", lambda *_a: [{pre_first: tgt_unrelated}]
    )
    res_left = loc_left.resolve(op, tgt)
    assert res_left is not None
    assert res_left.insert_at == len(tgt)

    # Only the right member maps, in place: resolve before it.
    loc_right = GumTreeLocator(repo, fix)
    monkeypatch.setattr(
        gumtree_locate, "_run_bridge", lambda *_a: [{pre_second: tgt_second}]
    )
    res = loc_right.resolve(op, tgt)
    assert res is not None
    assert res.insert_at == tgt.index("    second()")


def test_same_tree_multiline_comment_insert_resolves(tmp_path, monkeypatch):
    # A multi-line comment payload contributes one member node per line;
    # only the first is the site member and the rest must not be mistaken
    # for a right neighbour that has no pre-image counterpart.
    src = "def handle():\n    first()\n    second()\n"
    payload = "    # note line one\n    # note line two"
    res = _resolve_same_tree(tmp_path, monkeypatch, "m.py", src, 3, payload)
    assert res is not None
    assert res.insert_at == src.index("    second()")


def test_continuation_after_multiline_call_hops_to_member_end(tmp_path, monkeypatch):
    # The anchor line falls inside the multi-line raise call; the except
    # payload attaches to the try statement, so the site is the gap after
    # that member, never the call's continuation lines.
    src = (
        "def validate(value):\n"
        "    try:\n"
        "        raise ValidationError(_('msg'),\n"
        "                              code='invalid',\n"
        "                              params={'value': value})\n"
        "\n"
        "def next_fn():\n"
        "    return 0\n"
    )
    payload = "    except ValueError:\n        pass"
    # Anchor on the call's continuation line (line 5).
    res = _resolve_same_tree(tmp_path, monkeypatch, "m.py", src, 5, payload)
    assert res is not None
    assert res.insert_at == src.index("\n\ndef next_fn") + 1
    assert res.indent == "    "


def test_r4_inner_ambiguity_stops_ladder_before_outer_exact_match(
    tmp_path: Path, monkeypatch
):
    pre = (
        "def f(flag):\n"
        "    if flag:\n"
        "        reset()\n"
        "    return 1\n"
    )
    tgt = (
        "def f(flag, other):\n"
        "    if flag:\n"
        "        if nested:\n"
        "            reset()\n"
        "            step()\n"
        "            reset()\n"
        "    if other:\n"
        "        reset()\n"
        "    return 1\n"
    )
    pre_nodes = _parse_flat_nodes(pre, "m.py")
    tgt_nodes = _parse_flat_nodes(tgt, "m.py")
    assert pre_nodes is not None and tgt_nodes is not None
    pre_if_block = next(
        i
        for i, n in enumerate(pre_nodes)
        if n.type == "block" and pre_nodes[n.parent].type == "if_statement"
    )
    tgt_if_block = next(
        i
        for i, n in enumerate(tgt_nodes)
        if n.type == "block" and tgt_nodes[n.parent].type == "if_statement"
    )
    pre_def_block = next(
        i
        for i, n in enumerate(pre_nodes)
        if n.type == "block" and pre_nodes[n.parent].type == "function_definition"
    )
    tgt_def_block = next(
        i
        for i, n in enumerate(tgt_nodes)
        if n.type == "block" and tgt_nodes[n.parent].type == "function_definition"
    )

    monkeypatch.setattr(
        gumtree_locate, "_gumtree_tools", lambda: (Path("/x"), Path("/x/java"))
    )
    monkeypatch.setattr(
        gumtree_locate,
        "_run_bridge",
        lambda *_a: [{pre_if_block: tgt_if_block, pre_def_block: tgt_def_block}],
    )
    loc = GumTreeLocator(tmp_path, "deadbeef", preimage=lambda _p: pre)
    op = make_operator(
        "delete",
        file_path="m.py",
        text=TextLevel(old_code="        reset()"),
        anchor=OperatorAnchor(old_line_start=3, old_line_end=3),
    )
    assert loc.resolve(op, tgt) is None
