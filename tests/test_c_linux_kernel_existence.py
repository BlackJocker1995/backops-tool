"""C (Linux Kernel) backend: SARIF rules, applicability and Kbuild context.

The end-to-end test runs only when ``BACKOPS_C_LINUX_KERNEL_TEST_ROOT`` points at
a git worktree of a Linux source tree (the Kbuild provider needs git and a
configurable environment); everything else is dependency-free.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from backops.core.execution.existence import linux_kernel_kbuild
from backops.core.execution.existence.backends import (
    C_RULE_CATEGORY,
    CheckerError,
    Diag,
    _analysis_argv,
    _clang_diags,
    _missing_includes,
    _sarif_results,
    is_existence_class,
)
from backops.core.execution.existence.classify import (
    category,
    names_entity,
    subject_name,
)
from backops.core.execution.existence.check import ExistenceCheck
from backops.core.execution.existence.introduced import (
    patch_defined_symbols_by_file,
    post_image_defined_symbols_by_file,
)
from backops.core.execution.existence.linux_kernel_kbuild import (
    BuildContextUnavailable,
    CommandContext,
    ancestor_dirs,
    _command_from_transcript,
    _segment_generates,
)


def _diag(kind: str, message: str) -> Diag:
    return Diag(file="a.c", line=1, kind=kind, message=message, syntax=False)


# --- rule tables, subject names, categories ---------------------------------


@pytest.mark.parametrize(
    ("kind", "message", "subject", "cat"),
    [
        ("4839", "use of undeclared identifier 'foo'", "foo", "undefined_name"),
        ("5061", "call to undeclared function 'bar'", "bar", "undefined_name"),
        ("4865", "unknown type name 'backops_t'", "backops_t", "undefined_name"),
        ("3811", "no member named 'count' in 'struct backops'", "count", "no_member"),
        (
            "3383",
            "field designator 'count' does not refer to any field in type 'struct backops'",
            "count",
            "no_member",
        ),
        ("1075", "'flask.h' file not found", "flask.h", "missing_module"),
    ],
)
def test_c_name_bearing_rules(kind, message, subject, cat):
    d = _diag(kind, message)
    assert subject_name("c_linux_kernel", d) == subject
    assert category("c_linux_kernel", d) == cat
    assert names_entity("c_linux_kernel", d)
    assert is_existence_class("c_linux_kernel", d)


@pytest.mark.parametrize(
    "kind",
    ["4718", "4724", "4743", "4767", "5187", "5189", "5190"],
)
def test_c_arity_and_type_rules_carry_no_entity(kind):
    d = _diag(
        kind,
        "incompatible pointer types passing 'struct b *' to parameter of type 'struct a *'",
    )
    assert subject_name("c_linux_kernel", d) is None
    assert not names_entity("c_linux_kernel", d)
    assert category("c_linux_kernel", d) == "call_mismatch"
    assert is_existence_class("c_linux_kernel", d)


def test_c_syntax_and_unknown_rules_are_not_existence_class():
    for kind in ("14", "106", "1459", "4492"):
        d = Diag("a.c", 1, kind, "expected ')'", kind in C_RULE_CATEGORY and False)
        assert not is_existence_class("c_linux_kernel", d)
    assert "4492" not in C_RULE_CATEGORY
    # Unknown rules promoted to SARIF level == "error" are existence-checked
    # unless they are known cascade syntax shapes ("1501" expected identifier).
    assert is_existence_class(
        "c_linux_kernel", Diag("a.c", 1, "4492", "other error", False, is_error=True)
    )
    assert not is_existence_class(
        "c_linux_kernel",
        Diag("a.c", 1, "1501", "expected identifier", False, is_error=True),
    )
    # -Werror-gated rules (e.g. 6864 unused variable) fire only when level == error.
    assert not is_existence_class(
        "c_linux_kernel",
        Diag("a.c", 1, "6864", "unused variable 'x'", False, is_error=False),
    )
    assert is_existence_class(
        "c_linux_kernel",
        Diag("a.c", 1, "6864", "unused variable 'x'", False, is_error=True),
    )
    assert category("c_linux_kernel", _diag("6864", "unused variable 'x'")) == "unused_binding"
    assert subject_name("c_linux_kernel", _diag("4840", "use of undeclared identifier 'x'; did you mean 'y'?")) == "x"
    assert subject_name("c_linux_kernel", _diag("3813", "no member named 'fw_xlate' in 'struct s'; did you mean 'of_xlate'?")) == "fw_xlate"


def test_clang_diags_skips_note_level(tmp_path: Path):
    results = [
        {
            "ruleId": "5694",
            "level": "note",
            "message": {"text": "passing argument here"},
        },
        {
            "ruleId": "5187",
            "level": "warning",
            "message": {"text": "incompatible pointer types"},
        },
    ]
    diags = _clang_diags(tmp_path, "a.c", results)
    assert [d.kind for d in diags] == ["5187"]


def test_c_unreadable_argument_fails_closed():
    d = _diag("4839", "diagnostic with no quoted argument")
    assert subject_name("c_linux_kernel", d) is None
    # names_entity False -> subtraction keys on the source line instead


# --- SARIF output parsing ----------------------------------------------------


def _sarif_stderr(rule_id: str, message: str, uri: str, line: int) -> str:
    payload = {
        "$schema": "https://raw.githubusercontent.com/oasis-tcs/sarif-spec/master/Schemata/sarif-schema-2.1.0.json",
        "runs": [
            {
                "results": [
                    {
                        "ruleId": rule_id,
                        "level": "error",
                        "message": {"text": message},
                        "locations": [
                            {
                                "physicalLocation": {
                                    "artifactLocation": {"uri": uri},
                                    "region": {"startLine": line},
                                }
                            }
                        ],
                    }
                ]
            }
        ],
    }
    return json.dumps(payload) + "\n2 errors generated.\n"


class _Proc:
    def __init__(self, stderr: str, returncode: int) -> None:
        self.stderr = stderr
        self.stdout = ""
        self.returncode = returncode


def test_sarif_parse_separates_json_from_tail_summary(tmp_path: Path):
    uri = (tmp_path / "kernel" / "foo.c").as_uri()
    proc = _Proc(
        _sarif_stderr("4839", "use of undeclared identifier 'foo'", uri, 12), 1
    )
    results = _sarif_results(proc, "kernel/foo.c")
    diags = _clang_diags(tmp_path, "kernel/foo.c", results)
    assert len(diags) == 1
    assert diags[0] == Diag(
        file="kernel/foo.c",
        line=12,
        kind="4839",
        message="use of undeclared identifier 'foo'",
        syntax=False,
        is_error=True,
    )


def test_sarif_missing_output_is_checker_error():
    with pytest.raises(CheckerError):
        _sarif_results(_Proc("clang: error: no input files", 2), "a.c")


def test_missing_include_specifiers_extracted():
    diags = [
        _diag("1075", "'flask.h' file not found"),
        _diag("1075", "'generated/autoconf.h' file not found"),
        _diag("4839", "use of undeclared identifier 'x'"),
    ]
    assert _missing_includes(diags) == ["flask.h", "generated/autoconf.h"]


# --- analysis argv transformation -------------------------------------------


def _ctx(argv: list[str], tmp_path: Path) -> CommandContext:
    return CommandContext(
        argv=tuple(argv),
        cwd=tmp_path,
        owner_dir="kernel/bpf",
        source_abs="/ws/kernel/bpf/syscall.c",
    )


def test_analysis_argv_drops_compile_outputs(tmp_path: Path):
    argv = [
        "-Wp,-MMD,kernel/bpf/.syscall.o.d",
        "-nostdinc",
        "-D__KERNEL__",
        '-DKBUILD_MODNAME="syscall"',
        "-c",
        "-o",
        "kernel/bpf/syscall.o",
        "/ws/kernel/bpf/syscall.c",
    ]
    out = _analysis_argv(_ctx(argv, tmp_path))
    assert out[0] == "-nostdinc"
    assert out[-1] == "/ws/kernel/bpf/syscall.c"
    assert "-c" not in out and "-o" not in out
    assert out.count("kernel/bpf/syscall.o") == 0
    for flag in ("-fsyntax-only", "-ferror-limit=0", "-fdiagnostics-format=sarif"):
        assert flag in out


# --- Kbuild transcript facts --------------------------------------------------


def test_ancestor_dirs_nearest_first():
    assert ancestor_dirs("drivers/gpu/drm/amd/display/dc/core/dc.c") == [
        "drivers/gpu/drm/amd/display/dc/core",
        "drivers/gpu/drm/amd/display/dc",
        "drivers/gpu/drm/amd/display",
        "drivers/gpu/drm/amd",
        "drivers/gpu/drm",
        "drivers/gpu",
        "drivers",
    ]
    assert ancestor_dirs("init/main.c") == ["init"]


def _transcript(source: str) -> str:
    # The echo bookkeeping form stays one quoted token (never contains -c as a
    # separate token); the raw recipe form is what tokenizes.
    echo = (
        "set -e;  echo '  clang -Wp,-MMD,x.o.d -nostdinc -c -o x.o "
        + source
        + "  ';  trap 'rm -f x.o; trap - INT' INT; "
    )
    raw = (
        "trap 'rm -f x.o' HUP; clang -Wp,-MMD,x.o.d -nostdinc "
        '-DKBUILD_MODNAME="\\"m\\"" -c -o x.o '
        + source
        + " ; scripts/basic/fixdep x.d x.o cmd\n"
    )
    return echo + "\n" + raw + "\n"


def _ws_source(tmp_path: Path, rel: str) -> str:
    path = tmp_path / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("int x;\n")
    return str(path)


def test_command_from_transcript_takes_raw_recipe_form(tmp_path):
    source = _ws_source(tmp_path, "drivers/x.c")
    argv = _command_from_transcript(_transcript(source), tmp_path, "drivers/x.c")
    assert argv is not None
    assert argv[0] == "-Wp,-MMD,x.o.d"
    assert source in argv
    assert "-c" in argv


def test_command_from_transcript_matches_dotted_spelling(tmp_path):
    """Composite-member sources appear as ``.../amdgpu/../display/dc.c``."""
    _ws_source(tmp_path, "drivers/x.c")
    dotted = str(tmp_path / "drivers" / "sibling" / ".." / "x.c")
    argv = _command_from_transcript(_transcript(dotted), tmp_path, "drivers/x.c")
    assert argv is not None


def test_command_from_transcript_rejects_ambiguity(tmp_path):
    source = _ws_source(tmp_path, "drivers/x.c")
    transcript = _transcript(source) + _transcript(source).replace("x.o", "y.o")
    with pytest.raises(linux_kernel_kbuild.KbuildError):
        _command_from_transcript(transcript, tmp_path, "drivers/x.c")


def test_command_from_transcript_absent_source(tmp_path):
    _ws_source(tmp_path, "drivers/x.c")
    other = _ws_source(tmp_path, "drivers/y.c")
    assert _command_from_transcript(_transcript(other), tmp_path, "drivers/x.c") is None


def test_segment_generates_filters_bookkeeping_and_compiles():
    assert _segment_generates(
        [
            "scripts/selinux/genheaders/genheaders",
            "security/selinux/flask.h",
            "security/selinux/av_permissions.h",
        ],
        "flask.h",
    )
    assert not _segment_generates(
        ["echo", "GEN", "security/selinux/flask.h"], "flask.h"
    )
    assert not _segment_generates(
        ["trap", "rm", "-f", "security/selinux/flask.h"], "flask.h"
    )
    assert not _segment_generates(
        ["clang", "-nostdinc", "-c", "-o", "hooks.o", "/ws/hooks.c"], "hooks.c"
    )


# --- patch-defined names ------------------------------------------------------


def test_c_patch_defined_names():
    patch = """--- a/kernel/backops.c
+++ b/kernel/backops.c
+long
+backops_two_arg(int a, int b)
+{
+\treturn a + b;
+}
+static int backops_helper(struct device *dev)
+{
+\treturn 0;
+}
+EXPORT_SYMBOL(backops_two_arg);
+#define BACKOPS_NEW_FLAG 1
+struct backops_new_state {
+\tint count;
+};
+typedef unsigned int backops_u32;
+int backops_decl(int arg);
+if (not_a_definition(x))
+\tbackops_indented_call(y);
"""
    names = frozenset().union(*patch_defined_symbols_by_file(patch).values())
    for expected in (
        "backops_two_arg",
        "backops_helper",
        "BACKOPS_NEW_FLAG",
        "backops_new_state",
        "backops_u32",
        "backops_decl",
    ):
        assert expected in names
    assert "not_a_definition" not in names
    assert "backops_indented_call" not in names


# --- post-image extraction (git whole-file parses) ---------------------------


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def _commit_file(repo: Path, rel: str, content: str, message: str) -> str:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD").strip()


def test_post_image_defined_symbols_extracts_bitfield_member(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    _git(tmp_path, "config", "user.email", "tests@example.org")
    _git(tmp_path, "config", "user.name", "tests")
    pre = (
        "struct mptcp_subflow_context {\n"
        "\tunsigned int\t\tstale : 1,\n"
        "\t\t\t\tvalid_csum_seen : 1,\n"
        "\t\t\t\tis_mptfo : 1,\n"
        "\t\t\t\t__unused : 10;\n"
        "};\n"
    )
    _commit_file(tmp_path, "net/mptcp/protocol.h", pre, "pre-image")
    post = pre.replace(
        "\t\t\t\t__unused : 10;",
        "\t\t\t\tclose_event_done : 1,\t    /* post-closed event done */\n"
        "\t\t\t\t__unused : 9;",
    )
    commit = _commit_file(tmp_path, "net/mptcp/protocol.h", post, "post-image")
    patch = (
        "diff --git a/net/mptcp/protocol.h b/net/mptcp/protocol.h\n"
        "--- a/net/mptcp/protocol.h\n"
        "+++ b/net/mptcp/protocol.h\n"
        "@@ -524,7 +524,8 @@ struct mptcp_subflow_context {\n"
        "-\t\t\t\t__unused : 10;\n"
        "+\t\t\t\tclose_event_done : 1,\t    /* post-closed event done */\n"
    )
    fragment = frozenset().union(*patch_defined_symbols_by_file(patch).values())
    assert "close_event_done" not in fragment
    by_file = post_image_defined_symbols_by_file(tmp_path, commit, patch)
    assert "close_event_done" in by_file["net/mptcp/protocol.h"]
    assert post_image_defined_symbols_by_file(tmp_path, "0" * 40, patch) == {}


def test_post_image_defined_symbols_covers_created_file(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    _git(tmp_path, "config", "user.email", "tests@example.org")
    _git(tmp_path, "config", "user.name", "tests")
    commit = _commit_file(
        tmp_path, "drivers/new.c", "int backops_created_fn(void) { return 0; }\n", "new"
    )
    patch = (
        "--- /dev/null\n"
        "+++ b/drivers/new.c\n"
        "+int backops_created_fn(void) { return 0; }\n"
    )
    by_file = post_image_defined_symbols_by_file(tmp_path, commit, patch)
    assert "backops_created_fn" in by_file["drivers/new.c"]


# --- check integration: context absence and base truncation -------------------


def test_check_records_no_build_context(monkeypatch, tmp_path):
    check = ExistenceCheck(tmp_path, ecosystem="c_linux")
    from backops.core.execution.existence import check as check_module

    def unavailable(language, root, rel):
        raise BuildContextUnavailable("no ancestor build compiles it")

    monkeypatch.setattr(check_module, "run_backend", unavailable)
    out = check.violations("kernel/bpf/syscall.c", "int a;\n", "int a; int b;\n")
    assert out == []
    assert "kernel/bpf/syscall.c" in check.unchecked_files()


def test_check_base_unresolved_include_records_the_file_as_unchecked(
    monkeypatch, tmp_path
):
    check = ExistenceCheck(tmp_path, ecosystem="c_linux")
    from backops.core.execution.existence import check as check_module

    base = [Diag("kernel/bpf/syscall.c", 3, "1075", "'flask.h' file not found", False)]
    calls = 0

    def fake_run(language, root, rel):
        nonlocal calls
        calls += 1
        return list(base)

    monkeypatch.setattr(check_module, "run_backend", fake_run)
    out = check.violations("kernel/bpf/syscall.c", "int a;\n", "int a; int b;\n")
    assert out == []
    assert calls == 2
    assert check.unchecked_files() == {"kernel/bpf/syscall.c"}


# --- Clang parse-error diagnostics flow through the syntax channel ------------


def _violations_with_diags(monkeypatch, tmp_path, base_diags, post_diags):
    """Run ExistenceCheck on a one-line insertion with scripted Clang output.

    ``base`` is ``updated`` prefixed with one line, so every base diagnostic
    line N maps to updated line N + 1."""
    check = ExistenceCheck(tmp_path, ecosystem="c_linux")
    from backops.core.execution.existence import check as check_module

    runs = iter([list(base_diags), list(post_diags)])

    def fake_run(language, root, rel):
        return next(runs)

    monkeypatch.setattr(check_module, "run_backend", fake_run)
    base = "int a;\nint b;\nint c;\n"
    updated = "int z;\n" + base
    return check.violations("net/foo.c", base, updated)


def test_exemption_covers_cross_file_definitions_only(monkeypatch, tmp_path):
    patch = (
        "diff --git a/net/mptcp/protocol.c b/net/mptcp/protocol.c\n"
        "--- a/net/mptcp/protocol.c\n"
        "+++ b/net/mptcp/protocol.c\n"
        "@@ -1 +1,2 @@\n"
        "+int mptcp_own_fn(void);\n"
        "diff --git a/net/mptcp/protocol.h b/net/mptcp/protocol.h\n"
        "--- a/net/mptcp/protocol.h\n"
        "+++ b/net/mptcp/protocol.h\n"
        "@@ -1 +1,2 @@\n"
        "+int close_event_done_fn(void);\n"
    )
    check = ExistenceCheck(tmp_path, "", patch, ecosystem="c_linux")
    from backops.core.execution.existence import check as check_module

    runs = iter(
        [
            [],
            [
                Diag(
                    "net/mptcp/protocol.c",
                    2,
                    "3811",
                    "no member named 'close_event_done_fn' in 'struct subflow'",
                    False,
                ),
                Diag(
                    "net/mptcp/protocol.c",
                    3,
                    "3811",
                    "no member named 'mptcp_own_fn' in 'struct subflow'",
                    False,
                ),
            ],
        ]
    )
    monkeypatch.setattr(check_module, "run_backend", lambda *a: next(runs))

    violations = check.violations(
        "net/mptcp/protocol.c", "int a;\n", "int z;\nint a;\n"
    )

    # protocol.h's definition exempts its consumer; protocol.c's own
    # definition does not — the candidate is judged whole.
    assert violations == [
        ("no_member", 3, "no member named 'mptcp_own_fn' in 'struct subflow'")
    ]


def test_clang_parse_error_is_syntax_violation(monkeypatch, tmp_path):
    violations = _violations_with_diags(
        monkeypatch,
        tmp_path,
        base_diags=[],
        post_diags=[Diag("net/foo.c", 2, "14", "expected ')'", True)],
    )
    assert violations == [("syntax_error", 2, "expected ')'")]


def test_clang_base_parse_error_cancels_mapped_post_error(monkeypatch, tmp_path):
    violations = _violations_with_diags(
        monkeypatch,
        tmp_path,
        base_diags=[Diag("net/foo.c", 1, "14", "expected ')'", True)],
        post_diags=[Diag("net/foo.c", 2, "14", "expected ')'", True)],
    )
    assert violations == []


def test_clang_syntax_and_existence_violations_coexist(monkeypatch, tmp_path):
    violations = _violations_with_diags(
        monkeypatch,
        tmp_path,
        base_diags=[],
        post_diags=[
            Diag("net/foo.c", 2, "14", "expected ')'", True),
            Diag(
                "net/foo.c",
                3,
                "4839",
                "use of undeclared identifier 'missing'",
                False,
            ),
        ],
    )
    assert ("syntax_error", 2, "expected ')'") in violations
    assert any(
        kind == "undefined_name" and "missing" in text
        for kind, _line, text in violations
    )


def test_truncated_base_still_checks_post_syntax_and_new_missing_include(
    monkeypatch, tmp_path
):
    check = ExistenceCheck(tmp_path, ecosystem="c_linux")
    from backops.core.execution.existence import check as check_module

    base_code = '#include "gen.h"\nint ok = 1;\nint untouched_tail = 0;\n'
    bad_updated = (
        '#include "gen.h"\n#include "typo.h"\nint broken = ;\nint untouched_tail = 0;\n'
    )
    fixed_updated = '#include "gen.h"\nint ok = 1;\nint also_ok = 2;\nint untouched_tail = 0;\n'

    base_diags = [Diag("net/foo.c", 1, "1075", "'gen.h' file not found", False)]
    bad_post = [
        Diag("net/foo.c", 1, "1075", "'gen.h' file not found", False),
        Diag("net/foo.c", 2, "1075", "'typo.h' file not found", False),
        Diag("net/foo.c", 3, "1459", "expected expression", True),
        # Unchanged line 4 below truncation must not false-positive.
        Diag("net/foo.c", 4, "1459", "expected expression", True),
    ]
    fixed_post = [Diag("net/foo.c", 1, "1075", "'gen.h' file not found", False)]

    calls = iter([base_diags, bad_post, base_diags, fixed_post])
    monkeypatch.setattr(check_module, "run_backend", lambda *_args: next(calls))

    violations = check.violations("net/foo.c", base_code, bad_updated)
    assert check.unchecked_files() == {"net/foo.c"}
    assert ("syntax_error", 3, "expected expression") in violations
    assert ("missing_module", 2, "'typo.h' file not found") in violations
    assert all(line != 4 for _k, line, _m in violations)
    assert all("gen.h" not in m for _k, _l, m in violations)

    # Subsequent candidate after invalidate() is not short-circuited by _unchecked_files.
    check.invalidate()
    assert check.violations("net/foo.c", base_code, fixed_updated) == []
    assert check.unchecked_files() == {"net/foo.c"}


def test_truncated_base_catches_same_name_include_on_changed_line(monkeypatch, tmp_path):
    check = ExistenceCheck(tmp_path, ecosystem="c_linux")
    from backops.core.execution.existence import check as check_module

    base_diags = [Diag("drivers/sub/use.c", 5, "1075", "'gen.h' file not found", False)]
    post_diags = [
        Diag("drivers/sub/use.c", 5, "1075", "'gen.h' file not found", False),
        Diag("drivers/sub/test.h", 2, "1075", "'gen.h' file not found", False),
    ]
    calls = iter([base_diags, post_diags])
    monkeypatch.setattr(check_module, "run_backend", lambda *_args: next(calls))

    violations = check.violations(
        "drivers/sub/test.h", "int a;\n", 'int a;\n#include "gen.h"\n'
    )
    assert violations == [("missing_module", 2, "'gen.h' file not found")]
    assert check.unchecked_files() == {"drivers/sub/test.h"}


def test_truncated_base_recovers_full_diff_when_post_resolves_include(
    monkeypatch, tmp_path
):
    check = ExistenceCheck(tmp_path, ecosystem="c_linux")
    from backops.core.execution.existence import check as check_module

    truncated_base = [
        Diag("drivers/sub/use.c", 5, "1075", "'gen.h' file not found", False)
    ]
    post_diags = [
        Diag(
            "drivers/sub/test.h",
            1,
            "4839",
            "use of undeclared identifier 'unknown'",
            False,
        )
    ]
    # Base truncates -> post resolves header -> refreshed base is clean -> full diff runs.
    calls = iter([truncated_base, post_diags, []])
    monkeypatch.setattr(check_module, "run_backend", lambda *_args: next(calls))

    violations = check.violations(
        "drivers/sub/test.h", "int a;\n", "int a = unknown;\n"
    )
    assert violations == [("undefined_name", 1, "use of undeclared identifier 'unknown'")]
    assert check.unchecked_files() == set()


def test_restore_unchecked_does_not_poison_after_post_crash(monkeypatch, tmp_path):
    check = ExistenceCheck(tmp_path, ecosystem="c_linux")
    from backops.core.execution.existence import check as check_module
    from backops.core.execution.existence.backends import CheckerCrashError

    truncated_base = [
        Diag("drivers/sub/use.c", 5, "1075", "'gen.h' file not found", False)
    ]
    responses: list[object] = [
        truncated_base,
        truncated_base,
        CheckerCrashError("post crash"),
        [Diag("drivers/sub/test.h", 1, "1459", "expected expression", True)],
        truncated_base,
    ]

    def fake_run(*_args):
        item = responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(check_module, "run_backend", fake_run)

    assert check.violations("drivers/sub/test.h", "int a;\n", "int b;\n") == []
    snapshot = check.unchecked_files()
    assert check.violations("drivers/sub/test.h", "int a;\n", "int c;\n") == []
    check.restore_unchecked(snapshot)
    assert check.violations("drivers/sub/test.h", "int a;\n", "int broken = ;\n") == [
        ("syntax_error", 1, "expected expression")
    ]


def test_generate_missing_header_ignores_invalid_paths_and_kbuild_timeout(
    monkeypatch, tmp_path
):
    from backops.core.execution.existence import linux_kernel_kbuild as kbuild

    out_dir = tmp_path / ".kbuild-out" / "x86"
    out_dir.mkdir(parents=True)
    out_resolved = out_dir.resolve()

    # Escaping relative path is rejected; tree-outside absolute input does not shadow output.
    assert (
        kbuild._header_target_from_segment(
            ["gen", "../elsewhere/foo.h"], "foo.h", "foo.h", out_resolved
        )
        is None
    )
    assert (
        kbuild._header_target_from_segment(
            ["gen", "/source/foo.h", str(out_dir / "gen/foo.h")],
            "foo.h",
            "foo.h",
            out_resolved,
        )
        == "gen/foo.h"
    )

    transcript = (
        "mkdir -p drivers/sub/generated; "
        "drivers/sub/gen_tool drivers/sub/generated/gen.h\n"
    )
    monkeypatch.setattr(kbuild, "dry_transcript", lambda *_args: transcript)
    monkeypatch.setattr(kbuild, "_run_generator", lambda *_args: False)

    def timeout_make(*_args, **_kwargs):
        raise kbuild.KbuildError("timed out")

    monkeypatch.setattr(kbuild, "_make", timeout_make)
    assert not kbuild.generate_missing_header(
        tmp_path,
        ["drivers/sub"],
        "generated/gen.h",
        object_targets=["drivers/sub/unit.o"],
    )

    # Object fallback returning rc=0 without producing any header reports False.
    monkeypatch.setattr(kbuild, "_make", lambda *_args, **_kwargs: _Proc("", 0))
    assert not kbuild.generate_missing_header(
        tmp_path,
        ["drivers/sub"],
        "generated/gen.h",
        object_targets=["drivers/sub/unit.o"],
    )


def test_generate_missing_header_uses_kbuild_single_targets_then_object_fallback(
    monkeypatch, tmp_path
):
    from backops.core.execution.existence import linux_kernel_kbuild as kbuild

    out_dir = tmp_path / ".kbuild-out" / "x86"
    out_dir.mkdir(parents=True)
    header_rel = "drivers/sub/generated/gen.h"
    transcript = (
        "mkdir -p drivers/sub/generated; "
        "drivers/sub/gen_tool drivers/sub/generated/gen.h\n"
    )
    monkeypatch.setattr(kbuild, "dry_transcript", lambda *_args: transcript)

    # 1. single-targets=%.h succeeds when Kbuild writes the header.
    make_calls: list[tuple[str, ...]] = []

    def fake_make_single(root, arch, compiler, *args, timeout):
        make_calls.append(args)
        target = out_dir / header_rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("#define GEN 1\n")
        return _Proc("", 0)

    monkeypatch.setattr(kbuild, "_make", fake_make_single)
    monkeypatch.setattr(kbuild, "_run_generator", lambda *_args: False)
    assert kbuild.generate_missing_header(tmp_path, ["drivers/sub"], "generated/gen.h")
    assert make_calls == [("single-targets=%.h", header_rel)]

    # 2. When single-targets fails and standalone generator fails, object_targets runs.
    (out_dir / header_rel).unlink()
    make_calls.clear()

    def fake_make_obj(root, arch, compiler, *args, timeout):
        make_calls.append(args)
        if args == ("drivers/sub/unit.o",):
            (out_dir / header_rel).write_text("#define GEN 1\n")
            return _Proc("", 0)
        return _Proc("No rule to make target", 2)

    monkeypatch.setattr(kbuild, "_make", fake_make_obj)
    assert kbuild.generate_missing_header(
        tmp_path,
        ["drivers/sub"],
        "generated/gen.h",
        object_targets=["drivers/sub/unit.o"],
    )
    assert make_calls == [
        ("single-targets=%.h", header_rel),
        ("drivers/sub/unit.o",),
    ]


def test_run_c_linux_kernel_reruns_clang_after_final_generation_round(
    monkeypatch, tmp_path
):
    from backops.core.execution.existence import backends, linux_kernel_kbuild as kbuild

    (tmp_path / "drivers/sub").mkdir(parents=True)
    src = tmp_path / "drivers/sub/unit.c"
    src.write_text('#include "gen.h"\n')
    ctx = CommandContext(
        argv=("-nostdinc", "-c", "-o", "drivers/sub/unit.o", str(src)),
        cwd=tmp_path / ".kbuild-out" / "x86",
        owner_dir="drivers/sub",
        source_abs=str(src),
    )
    monkeypatch.setattr(kbuild, "require_linux_kernel_tree", lambda _r: None)
    monkeypatch.setattr(kbuild, "arch_for_file", lambda _rel, _r: "x86")
    monkeypatch.setattr(backends, "_resolve_tool", lambda *_a: Path("/usr/bin/clang"))
    monkeypatch.setattr(backends, "_record_tool_version", lambda *_a: None)
    monkeypatch.setattr(kbuild, "compile_command", lambda _r, _rel: ctx)
    monkeypatch.setattr(kbuild, "GENERATION_ROUNDS", 1)

    clang_runs = [
        [_diag("1075", "'gen.h' file not found")],
        [],
    ]
    monkeypatch.setattr(backends, "_run_clang_once", lambda *_a: clang_runs.pop(0))
    gen_calls: list[tuple[str, tuple[str, ...]]] = []

    def fake_gen(root, owner_dirs, spec, arch, *, object_targets=()):
        gen_calls.append((spec, tuple(object_targets)))
        return True

    monkeypatch.setattr(kbuild, "generate_missing_header", fake_gen)
    assert backends.run_c_linux_kernel(tmp_path, "drivers/sub/unit.c") == []
    assert gen_calls == [("gen.h", ("drivers/sub/unit.o",))]


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (
            (
                "--target=x86_64-linux-gnu",
                "-Wall",
                "-flto=auto",
                "-isystem",
                "/tmp/hdr/usr/include",
                "-I",
                "src",
                "cow.c",
                "vm_util.c",
                "helper.o",
                "libfoo.a",
                "-lcap",
                "-L",
                "/usr/lib",
                "-Wl,-z,relro",
                "-Xlinker",
                "--as-needed",
                "-o",
                "/tmp/out/cow",
            ),
            ["--target=x86_64-linux-gnu", "-Wall", "-isystem", "/tmp/hdr/usr/include", "-I", "src"],
        ),
        (
            ("-MD", "-MF", "x.d", "-DREQUIRED=1", "-c", "cow.c"),
            ["-DREQUIRED=1"],
        ),
        (
            ("-MMD", "-DFEATURE", "-iquote", "local", "-idirafter", "tail", "cow.c"),
            ["-DFEATURE", "-iquote", "local", "-idirafter", "tail"],
        ),
    ],
)
def test_single_tu_flags_handles_dep_linker_and_include_flags(argv, expected):
    from backops.core.execution.existence import linux_kernel_kbuild as kbuild

    ctx = CommandContext(
        argv=argv,
        cwd=Path("/ws/tools/testing/selftests/mm"),
        owner_dir="tools/testing/selftests/mm",
        source_abs="/ws/tools/testing/selftests/mm/cow.c",
    )
    assert kbuild.single_tu_flags(ctx) == expected


def test_include_roots_respects_compiler_search_priority(tmp_path):
    from backops.core.execution.existence import linux_kernel_kbuild as kbuild

    (tmp_path / "sys").mkdir()
    (tmp_path / "local").mkdir()
    (tmp_path / "qdir").mkdir()
    (tmp_path / "sys" / "h.h").write_text("")
    (tmp_path / "local" / "h.h").write_text("")
    (tmp_path / "qdir" / "h.h").write_text("")

    # -isystem appears before -I in argv, yet -I must still take precedence.
    ctx = CommandContext(
        argv=("-isystem", "sys", "-I", "local", "-iquote", "qdir", "-c", "a.c"),
        cwd=tmp_path,
        owner_dir="tools/demo",
        source_abs=str(tmp_path / "a.c"),
    )
    assert kbuild._include_resolves(
        tmp_path, ctx, "h.h", False, "a.c", os.path.realpath(str(tmp_path / "local" / "h.h"))
    )
    assert not kbuild._include_resolves(
        tmp_path, ctx, "h.h", False, "a.c", os.path.realpath(str(tmp_path / "sys" / "h.h"))
    )
    # Quoted include prefers -iquote over -I and -isystem.
    assert kbuild._include_resolves(
        tmp_path, ctx, "h.h", True, "other/a.c", os.path.realpath(str(tmp_path / "qdir" / "h.h"))
    )


def test_tools_command_from_transcript_tracks_dirs_pkg_config_and_rejects_ambiguity(
    monkeypatch, tmp_path
):
    from backops.core.execution.existence import linux_kernel_kbuild as kbuild

    sub = tmp_path / "tools" / "gpio"
    src = sub / "lsgpio.c"
    src.parent.mkdir(parents=True)
    src.write_text("int main(void) { return 0; }\n")

    def fake_run(cmd, **kwargs):
        if cmd[:2] == ["pkg-config", "--cflags"] and cmd[2] == "present_pkg":
            return subprocess.CompletedProcess(
                cmd, 0, stdout="-I/opt/present/include\n", stderr=""
            )
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")

    monkeypatch.setattr(kbuild.subprocess, "run", fake_run)
    transcript = "\n".join(
        [
            f"make[1]: Entering directory '{sub}'",
            "gcc -Wall $(pkg-config --cflags present_pkg) -c -o lsgpio.o lsgpio.c",
            f"make[1]: Leaving directory '{sub}'",
        ]
    )
    parsed = kbuild._tools_command_from_transcript(
        transcript, tmp_path, os.path.realpath(str(src)), "gcc"
    )
    assert parsed is not None
    compiler_bin, argv, cmd_cwd = parsed
    assert compiler_bin == "gcc"
    assert cmd_cwd == sub
    assert "-I/opt/present/include" in argv

    # Multiple distinct compile variants for the same source must fail closed as unavailable.
    ambiguous = "\n".join(
        [
            "gcc -DOLD -c -o a.o lsgpio.c",
            "gcc -DNEW -c -o b.o lsgpio.c",
        ]
    )
    with pytest.raises(BuildContextUnavailable, match="ambiguous"):
        kbuild._tools_command_from_transcript(
            ambiguous, sub, os.path.realpath(str(src)), "gcc"
        )

    # cd / env-assignment prefixes cannot be faithfully replayed in initial cwd.
    for unreplayable in ("cd sub && gcc -c lsgpio.c", "EXTRA=1 gcc -c lsgpio.c"):
        assert (
            kbuild._tools_command_from_transcript(
                unreplayable, sub, os.path.realpath(str(src)), "gcc"
            )
            is None
        )


def test_non_uapi_tools_makefile_does_not_run_headers_install(monkeypatch, tmp_path):
    from backops.core.execution.existence import linux_kernel_kbuild as kbuild

    for rel in (
        "Makefile",
        "Kconfig",
        "Kbuild",
        "scripts/Makefile.build",
        "scripts/Kbuild.include",
        "init/main.c",
        "include/linux/kernel.h",
        "scripts/headers_install.sh",
    ):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).touch()
    tool_dir = tmp_path / "tools" / "tracing" / "demo"
    (tool_dir / "src").mkdir(parents=True)
    (tool_dir / "Makefile").write_text(
        "demo: src/hist.o\n\t$(CC) -o $@ $<\n"
    )
    (tool_dir / "src" / "hist.c").write_text("int f(void) { return 0; }\n")

    monkeypatch.setattr(
        kbuild,
        "ensure_headers_installed",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not install headers")),
    )
    monkeypatch.setattr(
        kbuild,
        "_run_tools_dry_make",
        lambda cwd, env, args: subprocess.CompletedProcess(
            args, 0, stdout="clang -Wall -c -o src/hist.o src/hist.c\n", stderr=""
        ),
    )
    ctx = kbuild.tools_compile_command(
        tmp_path, "tools/tracing/demo/src/hist.c", arch="x86", compiler="clang"
    )
    assert ctx.compiler_bin == "clang"
    assert "-isystem" not in ctx.argv


def test_generate_missing_header_skips_tools_owners(monkeypatch, tmp_path):
    from backops.core.execution.existence import linux_kernel_kbuild as kbuild

    monkeypatch.setattr(
        kbuild,
        "dry_transcript",
        lambda *_a: (_ for _ in ()).throw(AssertionError("should not dry-run Kbuild")),
    )
    monkeypatch.setattr(
        kbuild,
        "_make_object_header_fallback",
        lambda *_a: (_ for _ in ()).throw(AssertionError("should not run Kbuild fallback")),
    )
    assert not kbuild.generate_missing_header(
        tmp_path, ["tools/tracing/rtla"], "tracefs.h", object_targets=["tools/tracing/rtla/src/hist.o"]
    )


LINUX_TREE = os.environ.get("BACKOPS_C_LINUX_KERNEL_TEST_ROOT")


@pytest.mark.skipif(not LINUX_TREE, reason="BACKOPS_C_LINUX_KERNEL_TEST_ROOT not set")
def test_kernel_end_to_end_differential():
    """The verified probe facts as one run: real command context, generated
    headers, and a differential verdict on a real kernel tree."""
    root = Path(LINUX_TREE)
    rel = os.environ.get("BACKOPS_C_LINUX_KERNEL_TEST_FILE", "kernel/bpf/syscall.c")
    check = ExistenceCheck(root)
    base = (root / rel).read_text()
    # an edit that references a name this tree does not define
    updated = base + (
        "\nint backops_probe_undefined(void)\n"
        "{\n    return backops_missing_symbol;\n}\n"
    )
    violations = check.violations(rel, base, updated)
    assert any("backops_missing_symbol" in v[2] for v in violations), violations
    assert check.unchecked_files() == set()
