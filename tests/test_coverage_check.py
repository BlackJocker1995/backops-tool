"""Coverage check: the final snapshot held to the source-patch file list."""

from backops.core.execution.coverage import compute_coverage
from backops.core.operator_extraction.file_list import build_patch_file_list
from backops.core.models import TextLevel, make_operator

PATCH = (
    "--- a/changed.py\n+++ b/changed.py\n@@ -1 +1 @@\n-a = 1\n+a = 2\n"
    "--- a/sibling.py\n+++ b/sibling.py\n@@ -1 +1 @@\n-b = 1\n+b = 2\n"
    "--- /dev/null\n+++ b/pkg/new.py\n@@ -0,0 +1 @@\n+n = 1\n"
    "--- a/gone.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-g = 1\n"
)
MANIFEST = build_patch_file_list(PATCH)


def op(path):
    return make_operator(
        "replace",
        file_path=path,
        text=TextLevel(old_code="a = 1", new_code="a = 2"),
    )


def _run(
    file_list=MANIFEST,
    *,
    remap_log=None,
    base=None,
    current=None,
    ops=(),
    stage_map=None,
    direct_applied=frozenset(),
    diverted=None,
):
    return compute_coverage(
        file_list,
        remap_log=remap_log or {},
        base_files=base or {},
        current_files=current or {},
        operators=list(ops),
        stage_map=stage_map or {},
        direct_applied_paths=direct_applied,
        diverted=diverted,
    )


def entry_for(entries, path):
    return next(entry for entry in entries if entry.source_path == path)


def test_changed_file_is_covered():
    entries = _run(base={"changed.py": "a = 1\n"}, current={"changed.py": "a = 2\n"})

    entry = entry_for(entries, "changed.py")
    assert entry.status == "covered"
    assert entry.target_path == "changed.py"


def test_untouched_file_with_failed_operators_is_uncovered():
    operator = op("changed.py")
    entries = _run(
        base={"changed.py": "a = 1\n"},
        current={"changed.py": "a = 1\n"},
        ops=[operator],
        stage_map={str(operator.stable_id): "unresolved"},
    )

    entry = entry_for(entries, "changed.py")
    assert entry.status == "uncovered"
    assert entry.has_failed_ops
    assert "1 operator(s) failed" in entry.detail


def test_all_noop_is_a_justified_skip():
    operator = op("changed.py")
    entries = _run(
        base={"changed.py": "a = 1\n"},
        current={"changed.py": "a = 1\n"},
        ops=[operator],
        stage_map={str(operator.stable_id): "skipped_noop"},
    )

    assert entry_for(entries, "changed.py").status == "justified"


def test_remapped_merge_is_justified_when_target_changed():
    # db.py and cache.py are both source-patch files; cache.py remaps onto db.py,
    # whose operators landed. cache.py's change is subsumed, not lost.
    operator = op("db.py")
    file_list = build_patch_file_list(
        "--- a/db.py\n+++ b/db.py\n@@ -1 +1 @@\n-a = 1\n+a = 2\n"
        "--- a/cache.py\n+++ b/cache.py\n@@ -1 +1 @@\n-b = 1\n+b = 2\n"
    )
    entries = _run(
        file_list,
        remap_log={"cache.py": "db.py"},
        base={"db.py": "a = 1\n"},
        current={"db.py": "a = 2\n"},
        ops=[operator],
        stage_map={str(operator.stable_id): "deterministic_execution"},
    )

    assert entry_for(entries, "db.py").status == "covered"
    cache = entry_for(entries, "cache.py")
    assert cache.status == "justified"
    assert "db.py" in cache.detail


def test_remapped_file_is_covered_when_its_new_target_changed():
    operator = op("renamed_impl.py")
    entries = _run(
        remap_log={"changed.py": "renamed_impl.py"},
        base={"renamed_impl.py": "a = 1\n"},
        current={"renamed_impl.py": "a = 2\n"},
        ops=[operator],
        stage_map={str(operator.stable_id): "deterministic_execution"},
    )

    entry = entry_for(entries, "changed.py")
    assert entry.status == "covered"
    assert entry.target_path == "renamed_impl.py"


def test_direct_applied_noop_change_is_justified():
    entries = _run(
        base={"changed.py": "a = 2\n"},
        current={"changed.py": "a = 2\n"},
        direct_applied={"changed.py"},
    )

    entry = entry_for(entries, "changed.py")
    assert entry.status == "justified"
    assert "direct apply" in entry.detail


def test_corresponding_file_recovery_covers_at_the_landed_path():
    operator = op("missing.py")
    file_list = build_patch_file_list(
        "--- a/missing.py\n+++ b/missing.py\n@@ -1 +1 @@\n-a = 1\n+a = 2\n"
    )
    entries = _run(
        file_list,
        base={},
        current={"real_impl.py": "a = 2\n"},
        ops=[operator],
        stage_map={str(operator.stable_id): "file_adapter"},
        diverted={"missing.py": "real_impl.py"},
    )

    entry = entry_for(entries, "missing.py")
    assert entry.status == "covered"
    assert entry.target_path == "real_impl.py"


def test_created_file_with_content_is_covered_and_empty_is_uncovered():
    created_ok = _run(base={}, current={"pkg/new.py": "n = 1\n"})
    assert entry_for(created_ok, "pkg/new.py").status == "covered"

    operator = op("pkg/new.py")
    failed = _run(
        base={},
        current={"pkg/new.py": ""},
        ops=[operator],
        stage_map={str(operator.stable_id): "unresolved"},
    )
    entry = entry_for(failed, "pkg/new.py")
    assert entry.status == "uncovered" and entry.has_failed_ops


def test_vacuous_delete_is_justified_and_landed_delete_is_covered():
    vacuous = _run(base={}, current={})
    assert entry_for(vacuous, "gone.py").status == "justified"

    landed = _run(base={"gone.py": "g = 1\n"}, current={"gone.py": ""})
    assert entry_for(landed, "gone.py").status == "covered"


def test_corresponding_file_diverted_reverted_to_base_is_uncovered():
    operator = op("missing.py")
    file_list = build_patch_file_list(
        "--- a/missing.py\n+++ b/missing.py\n@@ -1 +1 @@\n-a = 1\n+a = 2\n"
    )
    entries = _run(
        file_list,
        base={"real_impl.py": "a = 1\n"},
        current={"real_impl.py": "a = 1\n"},
        ops=[operator],
        stage_map={str(operator.stable_id): "file_adapter"},
        diverted={"missing.py": "real_impl.py"},
    )
    entry = entry_for(entries, "missing.py")
    assert entry.status == "uncovered"
    assert entry.target_path == "real_impl.py"
