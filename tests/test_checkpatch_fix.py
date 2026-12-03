"""Tests for ``shared.patch.checkpatch_fix`` and ``c_linux`` pipeline integration."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from backops.core.execution.checks import CheckChain
from backops.core.execution.existence import ExistenceCheck
from backops.core.models import CodeSnapshot
from backops.core.operator_extraction.file_list import build_patch_file_list
from backops.runner import migration
from backops.runner.direct_apply import DirectApplyAttempt
from backops.runner.final_output import (
    apply_unified_diff_to_files,
    render_unified_patch,
    unchecked_changed_files,
)
from backops.runner.pipeline import BackopsPipeline
from backops.runner.run_state import RunState
from shared.native_shell import CommandResult
from shared.patch.checkpatch_fix import checkpatch_fix_patch
from shared.runner.task_artifacts import save_patch

_PATCH_GIT = """\
diff --git a/x.c b/x.c
--- a/x.c
+++ b/x.c
@@ -1,4 +1,7 @@
 int foo(int x)
 {
+\tint a = 1;
+\tif (a)
+\t\treturn 0;
 \treturn 1;
 }
"""

_PATCH_UNIFIED = _PATCH_GIT.split("\n", 1)[1]

_FAKE_CHECKPATCH = """\
#!/usr/bin/env perl
use strict;
use warnings;
my $in = $ARGV[-1];
my $fix = "$in.EXPERIMENTAL-checkpatch-fixes";
open(my $fh, '>', $fix) or die $!;
print $fh "__MARKER__\\n";
close $fh;
print "total: 0 errors, 1 warnings, 0 checks, 1 lines checked\\n";
exit 1;
"""


def _perl_available() -> bool:
    try:
        subprocess.run(["perl", "-e", "1"], capture_output=True, timeout=10, check=True)
        return True
    except (FileNotFoundError, subprocess.SubprocessError):
        return False


def _write_checkpatch(base: Path, marker: str = "TARGET_TREE") -> None:
    scripts = base / "scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    (scripts / "checkpatch.pl").write_text(
        _FAKE_CHECKPATCH.replace("__MARKER__", marker)
    )
    (scripts / "spelling.txt").write_text("")
    (scripts / "const_structs.checkpatch").write_text("")


def _direct_attempt() -> DirectApplyAttempt:
    before = "int foo(int x)\n{\n\treturn 1;\n}\n"
    after = "int foo(int x)\n{\n\tint a = 1;\n\tif (a)\n\t\treturn 0;\n\treturn 1;\n}\n"
    return DirectApplyAttempt(
        success_mode="full",
        touched_paths=["x.c"],
        base_files={"x.c": before},
        current_files={"x.c": after},
    )


def _pipeline(root: Path, *, enable_checkpatch_fix: bool = True) -> BackopsPipeline:
    return BackopsPipeline(
        SimpleNamespace(name="vllm", url="http://example", api_key="k"),
        "test-model",
        root,
        disabled_stages={"check_chain"},
        enable_checkpatch_fix=enable_checkpatch_fix,
    )


def test_passthrough_when_empty_or_missing_script(tmp_path):
    patch, report = checkpatch_fix_patch("", tmp_path)
    assert (patch, report.was_fixed, report.lines_added, report.skipped_reason) == (
        "",
        False,
        0,
        "empty patch",
    )

    with mock.patch(
        "shared.patch.checkpatch_fix._find_bundled_base", return_value=None
    ):
        patch, report = checkpatch_fix_patch(_PATCH_GIT, tmp_path)
    assert (patch, report.was_fixed, report.skipped_reason) == (
        _PATCH_GIT,
        False,
        "checkpatch.pl not found",
    )


@pytest.mark.parametrize(
    ("execute_side_effect", "expected_reason"),
    [
        (
            CommandResult(output="no obvious style problems\n", returncode=0),
            "clean",
        ),
        (
            CommandResult(
                output="total: 0 errors, 1 warnings, 1 lines checked\n", returncode=1
            ),
            "no auto-fixable violations",
        ),
        (
            CommandResult(output="perl compilation error\n", returncode=2),
            "checkpatch failed (rc=2)",
        ),
        (
            CommandResult(
                output="",
                returncode=-1,
                exception_info="Command timed out; its process group was terminated.",
            ),
            "timeout",
        ),
        (
            RuntimeError("Native shell isolation startup failed: sandbox error"),
            "invocation failed: Native shell isolation startup failed: sandbox error",
        ),
    ],
)
def test_sandbox_passthrough_outcomes(tmp_path, execute_side_effect, expected_reason):
    _write_checkpatch(tmp_path)
    with mock.patch(
        "shared.patch.checkpatch_fix.NativeShell.execute",
        side_effect=[execute_side_effect],
    ):
        patch, report = checkpatch_fix_patch(_PATCH_GIT, tmp_path)
    assert patch == _PATCH_GIT
    assert report.was_fixed is False
    assert report.skipped_reason == expected_reason
    assert report.script_source == "target_worktree"
    assert len(report.script_sha256) == 64


def test_host_staging_and_output_reject_symlinks_and_bad_outputs(tmp_path, monkeypatch):
    if not _perl_available():
        pytest.skip("perl not available")
    monkeypatch.delenv("CHECKPATCH_DIR", raising=False)

    # Target checkout with symlinked scripts/checkpatch.pl must NOT be staged/run.
    sym_repo = tmp_path / "symrepo"
    (sym_repo / "scripts").mkdir(parents=True)
    evil = tmp_path / "outside.pl"
    evil.write_text(_FAKE_CHECKPATCH.replace("__MARKER__", "SYMLINKED"))
    (sym_repo / "scripts" / "checkpatch.pl").symlink_to(evil)
    monkeypatch.setenv("CHECKPATCH_DIR", str(sym_repo))
    patch, report = checkpatch_fix_patch(_PATCH_GIT, tmp_path)
    assert report.script_source == "bundled"
    assert patch != "SYMLINKED\n"

    # Symlinked scripts/ directory must also NOT be traversed.
    sym_dir_repo = tmp_path / "symdir_repo"
    sym_dir_repo.mkdir()
    real_scripts = tmp_path / "real_scripts"
    real_scripts.mkdir()
    (real_scripts / "checkpatch.pl").write_text(
        _FAKE_CHECKPATCH.replace("__MARKER__", "SYMDIR")
    )
    (sym_dir_repo / "scripts").symlink_to(real_scripts)
    monkeypatch.setenv("CHECKPATCH_DIR", str(sym_dir_repo))
    patch, report = checkpatch_fix_patch(_PATCH_GIT, tmp_path)
    assert report.script_source == "bundled"
    assert patch != "SYMDIR\n"

    # FIFO at scripts/checkpatch.pl must fail non-blockingly without hanging.
    fifo_repo = tmp_path / "fiforepo"
    (fifo_repo / "scripts").mkdir(parents=True)
    import os as _os

    _os.mkfifo(fifo_repo / "scripts" / "checkpatch.pl")
    monkeypatch.setenv("CHECKPATCH_DIR", str(fifo_repo))
    patch, report = checkpatch_fix_patch(_PATCH_GIT, tmp_path)
    assert report.script_source == "bundled"

    # Non-UTF8 .EXPERIMENTAL-checkpatch-fixes written in sandbox is rejected safely.
    monkeypatch.delenv("CHECKPATCH_DIR", raising=False)
    _write_checkpatch(tmp_path)
    (tmp_path / "scripts" / "checkpatch.pl").write_text(
        "#!/usr/bin/env perl\n"
        "my $in = $ARGV[-1];\n"
        'open(my $fh, ">:raw", "$in.EXPERIMENTAL-checkpatch-fixes") or die $!;\n'
        'print $fh "\\xff\\xfe\\xfd";\n'
        "close $fh;\n"
        'print "total: 0 errors, 0 warnings, 0 lines checked\\n";\n'
        "exit 0;\n"
    )
    patch, report = checkpatch_fix_patch(_PATCH_GIT, tmp_path)
    assert report.was_fixed is False
    assert patch == _PATCH_GIT
    assert "invalid fix output" in report.skipped_reason

    # Non-0/1 rc even when fix file was written must be rejected.
    (tmp_path / "scripts" / "checkpatch.pl").write_text(
        "#!/usr/bin/env perl\n"
        "my $in = $ARGV[-1];\n"
        'open(my $fh, ">", "$in.EXPERIMENTAL-checkpatch-fixes") or die $!;\n'
        'print $fh "PARTIAL\\n";\n'
        "close $fh;\n"
        "exit 2;\n"
    )
    patch, report = checkpatch_fix_patch(_PATCH_GIT, tmp_path)
    assert (patch, report.was_fixed, report.skipped_reason) == (
        _PATCH_GIT,
        False,
        "checkpatch failed (rc=2)",
    )


def test_checkpatch_verify_failure_rejects_rewrite(tmp_path, monkeypatch):
    if not _perl_available():
        pytest.skip("perl not available")
    monkeypatch.delenv("CHECKPATCH_DIR", raising=False)
    _write_checkpatch(tmp_path)
    (tmp_path / "scripts" / "checkpatch.pl").write_text(
        "#!/usr/bin/env perl\n"
        'if (grep { $_ eq "--fix" } @ARGV) {\n'
        "  my $in = $ARGV[-1];\n"
        '  open(my $fh, ">", "$in.EXPERIMENTAL-checkpatch-fixes") or die $!;\n'
        '  print $fh "FIXED\\n";\n'
        "  close $fh;\n"
        "  exit 1;\n"
        "}\n"
        "exit 2;\n"
    )
    patch, report = checkpatch_fix_patch(_PATCH_GIT, tmp_path)
    assert (patch, report.was_fixed, report.skipped_reason) == (
        _PATCH_GIT,
        False,
        "verify failed (rc=2)",
    )


def test_checkpatch_discovery_precedence_sparse_head_and_relative_paths(
    tmp_path, monkeypatch
):
    if not _perl_available():
        pytest.skip("perl not available")

    repo = tmp_path / "repo"
    scripts = repo / "scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    head_script_text = _FAKE_CHECKPATCH.replace("__MARKER__", "SPARSE_HEAD")
    (scripts / "checkpatch.pl").write_text(head_script_text)
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "init"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "rm", "-rq", "scripts"], cwd=repo, check=True)

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CHECKPATCH_DIR", raising=False)
    patch, report = checkpatch_fix_patch(_PATCH_GIT, Path("repo"))
    assert report.was_fixed is True
    assert report.script_source == "target_head"
    assert report.script_sha256 == hashlib.sha256(head_script_text.encode()).hexdigest()
    assert patch == "SPARSE_HEAD\n"

    env_dir = tmp_path / "envcp"
    _write_checkpatch(env_dir, marker="ENV_OVERRIDE")
    monkeypatch.setenv("CHECKPATCH_DIR", "envcp")
    patch, report = checkpatch_fix_patch(_PATCH_GIT, Path("repo"))
    assert report.was_fixed is True
    assert report.script_source == "env"
    assert patch == "ENV_OVERRIDE\n"


@pytest.mark.parametrize(
    ("patch_input", "expected_warnings"),
    [(_PATCH_GIT, 0), (_PATCH_UNIFIED, 1)],
)
def test_bundled_real_checkpatch_fixes_missing_blank(
    tmp_path, monkeypatch, patch_input, expected_warnings
):
    if not _perl_available():
        pytest.skip("perl not available")
    monkeypatch.delenv("CHECKPATCH_DIR", raising=False)
    fixed, report = checkpatch_fix_patch(patch_input, tmp_path)
    assert report.was_fixed is True
    assert (report.lines_added, report.lines_removed) == (2, 1)
    assert report.script_source == "bundled"
    assert len(report.script_sha256) == 64
    assert "+\n+\tif (a)" in fixed
    assert report.remaining_warnings == expected_warnings


def test_kernel_tree_runs_checkpatch_on_direct_and_finalize(kernel_tree, monkeypatch):
    if not _perl_available():
        pytest.skip("perl not available")
    monkeypatch.delenv("CHECKPATCH_DIR", raising=False)

    pipeline = _pipeline(kernel_tree, enable_checkpatch_fix=True)
    direct = _direct_attempt()
    direct_out = pipeline._direct_apply_output(direct)
    assert "+\n+\tif (a)" in direct_out.unified_diff
    assert [s.stage for s in direct_out.stage_spans] == [
        "direct_apply",
        "checkpatch_fix",
    ]

    pipeline._file_list = build_patch_file_list(_PATCH_GIT)
    state = RunState(
        base_snapshot=CodeSnapshot(files=direct.base_files),
        current_snapshot=CodeSnapshot(files=direct.current_files),
        requested_paths=["x.c"],
    )
    final_out = pipeline._finalize_run(
        direct_apply_attempted=True,
        direct_attempt=None,
        ordered_operators=[],
        active_operators=[],
        unresolved_operators=[],
        state=state,
    )
    assert "+\n+\tif (a)" in final_out.unified_diff
    assert [s.stage for s in final_out.stage_spans] == ["checkpatch_fix"]


def test_pipeline_rejects_inapplicable_or_failing_checkpatch_rewrite(
    kernel_tree, monkeypatch
):
    direct = _direct_attempt()
    base_multi = {**direct.base_files, "y.c": "int bar(void) { return 0; }\n"}
    curr_multi = {**direct.current_files, "y.c": "int bar(void) { return 1; }\n"}
    multi_attempt = DirectApplyAttempt(
        success_mode="full",
        touched_paths=["x.c", "y.c"],
        base_files=base_multi,
        current_files=curr_multi,
    )
    pipeline = _pipeline(kernel_tree, enable_checkpatch_fix=True)

    fake_report = SimpleNamespace(
        was_fixed=True,
        lines_added=1,
        lines_removed=1,
        remaining_errors=0,
        remaining_warnings=0,
        script_source="bundled",
        script_sha256="a" * 64,
        skipped_reason="",
    )
    bad_patch = _PATCH_UNIFIED.replace("\treturn 1;", "\treturn 999;")
    monkeypatch.setattr(
        "backops.runner.pipeline.checkpatch_fix_patch",
        lambda *_a, **_kw: (bad_patch, fake_report),
    )
    out = pipeline._direct_apply_output(direct)
    assert "+\tif (a)" in out.unified_diff
    assert "+\n+\tif (a)" not in out.unified_diff

    # Interior space change (string literal / macro spacing) requires an active check chain.
    macro_before = {"x.c": "#define M (x)\n", "y.c": "int bar(void) { return 0; }\n"}
    macro_curr = {
        "x.c": '#define M (x)\nconst char *s = "a b";\n',
        "y.c": "int bar(void) { return 1; }\n",
    }
    macro_attempt = DirectApplyAttempt(
        success_mode="full",
        touched_paths=["x.c", "y.c"],
        base_files=macro_before,
        current_files=macro_curr,
    )
    macro_fixed = render_unified_patch(
        macro_before,
        {"x.c": '#define M (x)\nconst char *s = "ab";\n', "y.c": macro_curr["y.c"]},
        ["x.c", "y.c"],
    )
    monkeypatch.setattr(
        "backops.runner.pipeline.checkpatch_fix_patch",
        lambda *_a, **_kw: (macro_fixed, fake_report),
    )
    disabled_chain_out = pipeline._direct_apply_output(macro_attempt)
    assert '"a b"' in disabled_chain_out.unified_diff
    assert '"ab"' not in disabled_chain_out.unified_diff

    # Transactional full-candidate overlay & exception safety.
    seen_overlays: list[dict[str, str]] = []

    class _OverlayRecorder:
        def __init__(self) -> None:
            self.state: dict[str, str] = {}

        def write(self, files: dict[str, str]) -> None:
            self.state.update(files)
            seen_overlays.append(dict(self.state))

    class _RaiseCheck:
        name = "raising"

        def supports(self, _path: str) -> bool:
            return True

        def violations(self, ctx):
            assert seen_overlays[-1]["y.c"] == curr_multi["y.c"]
            raise RuntimeError("boom during recheck")

    full_fixed = render_unified_patch(
        base_multi,
        {
            "x.c": curr_multi["x.c"].replace("int a = 1;", "int a = 2;"),
            "y.c": curr_multi["y.c"],
        },
        ["x.c", "y.c"],
    )
    monkeypatch.setattr(
        "backops.runner.pipeline.checkpatch_fix_patch",
        lambda *_a, **_kw: (full_fixed, fake_report),
    )
    rec = _OverlayRecorder()
    pipeline._overlay = rec
    pipeline._stages = SimpleNamespace(check_chain=True)
    pipeline._check_chain = CheckChain([_RaiseCheck()])
    exc_out = pipeline._direct_apply_output(multi_attempt)
    assert "int a = 1;" in exc_out.unified_diff
    assert "int a = 2;" not in exc_out.unified_diff
    assert rec.state == {"x.c": curr_multi["x.c"], "y.c": curr_multi["y.c"]}

    # Blank line inside backslash-continued multiline macro is NOT formatting-only.
    cont_before = {"x.c": "#define M(a) \\\n\tdo { } while (0)\n"}
    cont_curr = {"x.c": "#define M(a) \\\n\tfoo(a)\n"}
    cont_fixed = render_unified_patch(
        cont_before,
        {"x.c": "#define M(a) \\\n\n\tfoo(a)\n"},
        ["x.c"],
    )
    monkeypatch.setattr(
        "backops.runner.pipeline.checkpatch_fix_patch",
        lambda *_a, **_kw: (cont_fixed, fake_report),
    )
    cont_pipe = _pipeline(kernel_tree, enable_checkpatch_fix=True)
    cont_out = cont_pipe._direct_apply_output(
        DirectApplyAttempt(
            success_mode="full",
            touched_paths=["x.c"],
            base_files=cont_before,
            current_files=cont_curr,
        )
    )
    assert (
        "#define M(a) \\\n+\tfoo(a)" in cont_out.unified_diff
        or "+\tfoo(a)" in cont_out.unified_diff
    )
    assert "+\n+\tfoo(a)" not in cont_out.unified_diff

    # Overlay write error on candidate still restores original files in finally.
    class _FailOnFirstWriteOverlay:
        def __init__(self) -> None:
            self.restored: dict[str, str] | None = None
            self.calls = 0

        def write(self, files: dict[str, str]) -> None:
            self.calls += 1
            if self.calls == 1:
                raise OSError("disk full on second file")
            self.restored = dict(files)

    monkeypatch.setattr(
        "backops.runner.pipeline.checkpatch_fix_patch",
        lambda *_a, **_kw: (full_fixed, fake_report),
    )
    ov = _FailOnFirstWriteOverlay()
    pipeline._overlay = ov
    out_ov = pipeline._direct_apply_output(multi_attempt)
    assert "int a = 1;" in out_ov.unified_diff
    assert ov.restored == {"x.c": curr_multi["x.c"], "y.c": curr_multi["y.c"]}

    # Rejected candidate that marked a file unchecked restores preexisting unchecked_files.
    class _FakeExistence:
        def __init__(self) -> None:
            self._u = {"preexisting.h"}

        def supports_path(self, _path: str) -> bool:
            return True

        def supports(self, _path: str) -> bool:
            return True

        def unchecked_files(self) -> set[str]:
            return set(self._u)

        def restore_unchecked(self, files) -> None:
            self._u = set(files)

    ex = _FakeExistence()

    class _MarkUncheckedCheck:
        name = "unchecked_marker"

        def supports(self, _path: str) -> bool:
            return True

        def violations(self, ctx):
            ex._u.add(ctx.file_path)
            return []

    pipeline._overlay = _OverlayRecorder()
    pipeline._existence_check = ex
    pipeline._check_chain = CheckChain([_MarkUncheckedCheck()])
    out_unch = pipeline._direct_apply_output(multi_attempt)
    assert "int a = 1;" in out_unch.unified_diff
    assert ex.unchecked_files() == {"preexisting.h"}
    assert out_unch.unchecked_files == []


def test_real_worktree_crlf_preserved_without_newline_translation(tmp_path):
    (tmp_path / "crlf.c").write_bytes(b"int f(void)\r\n{\r\n\treturn 1;\r\n}\r\n")
    pipe = _pipeline(tmp_path, enable_checkpatch_fix=False)
    loaded = pipe._load_target_files(["crlf.c"])
    assert loaded["crlf.c"] == "int f(void)\r\n{\r\n\treturn 1;\r\n}\r\n"
    after = {"crlf.c": "int f(void)\r\n{\r\n\treturn 2;\r\n}\r\n"}
    diff = render_unified_patch(loaded, after, ["crlf.c"])
    assert apply_unified_diff_to_files(loaded, diff) == after


def test_non_utf8_surrogateescape_patch_skips_checkpatch_and_writes_bytes(
    kernel_tree, tmp_path, monkeypatch
):
    raw_before = b"/* \xff */\nint f(void)\n{\n\treturn 1;\n}\n"
    raw_after = b"/* \xff */\nint f(void)\n{\n\treturn 2;\n}\n"
    (kernel_tree / "latin.c").write_bytes(raw_before)
    pipe = _pipeline(kernel_tree, enable_checkpatch_fix=True)
    loaded = pipe._load_target_files(["latin.c"])
    after_str = raw_after.decode("utf-8", "surrogateescape")

    # Direct checkpatch_fix_patch must return cleanly without UnicodeEncodeError.
    raw_diff = render_unified_patch(loaded, {"latin.c": after_str}, ["latin.c"])
    fixed, report = checkpatch_fix_patch(raw_diff, kernel_tree)
    assert (fixed, report.was_fixed, report.skipped_reason) == (
        raw_diff,
        False,
        "non-utf8 patch",
    )

    # Full pipeline -> DirectApplyOutput -> save_patch / migration write path preserve 0xff.
    out = pipe._direct_apply_output(
        DirectApplyAttempt(
            success_mode="full",
            touched_paths=["latin.c"],
            base_files=loaded,
            current_files={"latin.c": after_str},
        )
    )
    assert apply_unified_diff_to_files(loaded, out.unified_diff) == {
        "latin.c": after_str
    }

    artifact = tmp_path / "out.patch"
    monkeypatch.delenv("BACKOPS_TASK_DIR", raising=False)
    save_patch(out.unified_diff, artifact)
    assert b"\xff" in artifact.read_bytes()

    repo = tmp_path / "migrepo"
    repo.mkdir()
    for cmd in (
        ["git", "init", "-q"],
        ["git", "config", "user.name", "T"],
        ["git", "config", "user.email", "t@t"],
    ):
        subprocess.run(cmd, cwd=repo, check=True)
    (repo / "latin.c").write_bytes(raw_before)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=repo, check=True)
    mig_out = tmp_path / "mig.patch"

    class _FakePipe:
        def __init__(self, **_kw):
            pass

        def run(self, _req):
            return out

    monkeypatch.setattr(migration, "BackopsPipeline", _FakePipe)
    migration.run_migration(
        repo_path=repo,
        target_ref="HEAD",
        patch=out.unified_diff,
        source_commit=None,
        provider_config=SimpleNamespace(),
        model="m",
        output=mig_out,
    )
    assert b"\xff" in mig_out.read_bytes()


def test_checkpatch_skipped_when_disabled_non_kernel_or_non_c(
    kernel_tree, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        "backops.runner.pipeline.checkpatch_fix_patch",
        lambda *_a, **_kw: pytest.fail("checkpatch should not run"),
    )
    direct = _direct_attempt()

    disabled_out = _pipeline(
        kernel_tree, enable_checkpatch_fix=False
    )._direct_apply_output(direct)
    assert "+\n+\tif (a)" not in disabled_out.unified_diff

    plain = tmp_path / "plain"
    plain.mkdir()
    for name in ("Makefile", "Kconfig", "Kbuild"):
        (plain / name).write_text("")
    plain_out = _pipeline(plain, enable_checkpatch_fix=True)._direct_apply_output(
        direct
    )
    assert "+\tif (a)" in plain_out.unified_diff

    non_c_pipeline = _pipeline(plain, enable_checkpatch_fix=True)
    non_c_pipeline._ecosystem = "c_linux"
    non_c_attempt = DirectApplyAttempt(
        success_mode="full",
        touched_paths=["Makefile"],
        base_files={"Makefile": "obj-y += foo.o\n"},
        current_files={"Makefile": "obj-y += foo.o bar.o\n"},
    )
    assert (
        "+obj-y += foo.o bar.o"
        in non_c_pipeline._direct_apply_output(non_c_attempt).unified_diff
    )


def test_c_linux_ecosystem_runs_checkpatch_on_c_and_mixed_patches(
    tmp_path, monkeypatch
):
    if not _perl_available():
        pytest.skip("perl not available")
    monkeypatch.delenv("CHECKPATCH_DIR", raising=False)

    plain = tmp_path / "plain"
    plain.mkdir()
    pipeline = _pipeline(plain, enable_checkpatch_fix=True)
    pipeline._ecosystem = "c_linux"
    direct = _direct_attempt()
    mixed_attempt = DirectApplyAttempt(
        success_mode="full",
        touched_paths=["Makefile", "x.c"],
        base_files={**direct.base_files, "Makefile": "a := 1\n"},
        current_files={**direct.current_files, "Makefile": "a := 2\n"},
    )
    out = pipeline._direct_apply_output(mixed_attempt)
    assert "+\n+\tif (a)" in out.unified_diff
    assert "+a := 2" in out.unified_diff


def test_apply_unified_diff_to_files_enforces_scope_and_context():
    base = {"x.c": "int foo(int x)\n{\n\treturn 1;\n}\n"}
    applied = apply_unified_diff_to_files(base, _PATCH_UNIFIED, allowed_paths={"x.c"})
    assert applied is not None
    assert "\tint a = 1;\n\tif (a)\n" in applied["x.c"]
    assert (
        apply_unified_diff_to_files(base, _PATCH_UNIFIED, allowed_paths={"other.c"})
        is None
    )
    assert (
        apply_unified_diff_to_files(
            {"x.c": "int f(void)\n{\n\treturn 1;\n}\n"},
            _PATCH_UNIFIED,
            allowed_paths={"x.c"},
        )
        is None
    )

    for before, after in (
        ("a", "b"),
        ("a\r\n", "b\r\n"),
    ):
        diff = render_unified_patch({"x.c": before}, {"x.c": after}, ["x.c"])
        assert apply_unified_diff_to_files({"x.c": before}, diff) == {"x.c": after}

    id_before = "/* $Id: rev1 $ */\nint x = 1;\n"
    id_after = "/* $Id: rev1 $ */\nint x = 2;\n"
    raw_id_diff = render_unified_patch(
        {"x.c": id_before}, {"x.c": id_after}, ["x.c"], normalize_rcs_id=False
    )
    assert apply_unified_diff_to_files({"x.c": id_before}, raw_id_diff) == {
        "x.c": id_after
    }
    normalized_id_diff = render_unified_patch(
        {"x.c": id_before}, {"x.c": id_after}, ["x.c"]
    )
    assert "/* $Id$ */" in normalized_id_diff
    assert "$Id: rev1 $" not in normalized_id_diff
    assert (
        render_unified_patch(
            {"x.java": "// $Id: rev1 $\nclass A {}\n"},
            {"x.java": "// $Id$\nclass A {}\n"},
            ["x.java"],
        )
        == ""
    )

    bad_header = "--- a/x.c\n+++ b/x.c\n@@ -1,8 +6,9 @@\n-a\n+b\n"
    assert apply_unified_diff_to_files({"x.c": "a\n"}, bad_header) is None
    assert (
        apply_unified_diff_to_files({}, "--- a/x.c\n+++ b/x.c\n@@ -1 +1 @@\n-a\n+b\n")
        is None
    )
    assert (
        apply_unified_diff_to_files(
            {"x.c": ""}, "--- a/x.c\n+++ b/x.c\n@@ -1 +1 @@\n-a\n+b\n"
        )
        is None
    )


def test_unchecked_changed_files_distinguishes_c_vs_c_linux(kernel_tree, tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    base = {"x.c": "int a;\n"}
    curr = {"x.c": "int b;\n"}

    assert unchecked_changed_files(
        ExistenceCheck(plain, ecosystem="c"), base, curr
    ) == ["x.c"]
    assert (
        unchecked_changed_files(
            ExistenceCheck(kernel_tree, ecosystem="c_linux"), base, curr
        )
        == []
    )
