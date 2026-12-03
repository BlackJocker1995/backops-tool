"""C (Linux Kernel) applicability: ordinary C must never run kernel tools."""

from pathlib import Path
from subprocess import CompletedProcess

import pytest

from backops.core.execution.existence import backends, linux_kernel_kbuild
from backops.core.execution.existence.backends import CheckerError, Diag, run_backend
from backops.core.execution.existence.check import ExistenceCheck
from backops.core.execution.existence.classify import ClassifyContext, classify
from backops.core.execution.existence.linux_kernel_kbuild import (
    BuildContextUnavailable,
    CommandContext,
    KbuildError,
    require_linux_kernel_tree,
)


def _forbid_tools(*args, **kwargs):
    pytest.fail("non-kernel C must not resolve Clang or invoke Kbuild")


@pytest.mark.parametrize("rel", ["src/a.c", "include/a.h"])
@pytest.mark.parametrize("base", ["", "int before;\n"])
def test_non_kernel_c_is_recorded_unchecked(monkeypatch, tmp_path, rel, base):
    # A generic C project can also have Makefile/Kconfig/Kbuild files.
    for name in ("Makefile", "Kconfig", "Kbuild"):
        (tmp_path / name).write_text("")
    monkeypatch.setattr(backends, "_resolve_tool", _forbid_tools)
    monkeypatch.setattr(linux_kernel_kbuild, "_make", _forbid_tools)
    path = tmp_path / rel
    if base:
        path.parent.mkdir(parents=True)
        path.write_text(base)
    check = ExistenceCheck(tmp_path)
    assert check.violations(rel, base, "int after;\n") == []
    assert check.unchecked_files() == {rel}
    if base:
        assert path.read_text() == base
    else:
        assert not path.exists()
    assert not (tmp_path / ".kbuild-out").exists()


def test_kernel_tree_applicability_is_structural(kernel_tree):
    require_linux_kernel_tree(kernel_tree)


@pytest.mark.parametrize(
    "missing", ["scripts/Makefile.build", "include/linux/kernel.h", "init/main.c"]
)
def test_incomplete_kernel_structure_is_unavailable(kernel_tree, missing):
    (kernel_tree / missing).unlink()
    with pytest.raises(BuildContextUnavailable, match="c_linux_kernel") as exc:
        require_linux_kernel_tree(kernel_tree)
    assert missing in str(exc.value)


def test_kernel_directory_name_is_insufficient(tmp_path):
    root = tmp_path / "linux"
    root.mkdir()
    with pytest.raises(BuildContextUnavailable):
        require_linux_kernel_tree(root)


@pytest.fixture
def clang_tool(monkeypatch):
    monkeypatch.setattr(backends, "_resolve_tool", lambda *args: Path("/tools/clang"))
    monkeypatch.setattr(backends, "_record_tool_version", lambda *args: None)


def test_registered_kernel_backend_runs_with_kbuild_context(
    monkeypatch, kernel_tree, clang_tool
):
    rel = "init/main.c"
    ctx = CommandContext(("-D__KERNEL__",), kernel_tree, "init", str(kernel_tree / rel))
    requested = []

    def compile_command(root, file_path):
        requested.append((root, file_path))
        return ctx

    def analyze(clang, root, file_path, command):
        assert clang == Path("/tools/clang")
        assert (root, file_path, command) == (kernel_tree, rel, ctx)
        return [Diag(rel, 1, "4839", "use of undeclared identifier 'missing'", False)]

    monkeypatch.setattr(linux_kernel_kbuild, "compile_command", compile_command)
    monkeypatch.setattr(backends, "_run_clang_once", analyze)
    diags = run_backend("c_linux_kernel", kernel_tree, rel)
    assert requested == [(kernel_tree, rel)]
    assert diags[0].kind == "4839"
    context = ClassifyContext(kernel_tree, "", rel, "int x = missing;")
    assert classify("c_linux_kernel", diags[0], context) == "violation"
    with pytest.raises(KeyError):
        run_backend("c", kernel_tree, rel)
    with pytest.raises(KeyError):
        classify("c", diags[0], context)


def test_kernel_preparation_error_is_not_unchecked(
    monkeypatch, kernel_tree, clang_tool
):
    def fail_make(*args, **kwargs):
        raise KbuildError("prepare failed")

    monkeypatch.setattr(linux_kernel_kbuild, "_head_commit", lambda root: "target")
    monkeypatch.setattr(linux_kernel_kbuild, "_exclude_out_dir", lambda root: None)
    monkeypatch.setattr(linux_kernel_kbuild, "_make", fail_make)
    check = ExistenceCheck(kernel_tree)
    with pytest.raises(CheckerError, match="c_linux_kernel Kbuild: prepare failed"):
        check.violations("init/main.c", "int before;\n", "int after;\n")
    assert check.unchecked_files() == set()


def test_kernel_without_clang_is_checker_error(monkeypatch, kernel_tree):
    def missing_tool(*args):
        raise CheckerError("clang missing")

    monkeypatch.setattr(backends, "_resolve_tool", missing_tool)
    check = ExistenceCheck(kernel_tree)
    with pytest.raises(CheckerError, match="clang missing"):
        check.violations("init/main.c", "int before;\n", "int after;\n")
    assert check.unchecked_files() == set()


def test_header_without_includers_is_unchecked(monkeypatch, kernel_tree, clang_tool):
    def grep_empty(command, **kwargs):
        assert "grep" in command
        return CompletedProcess(command, 1, stdout="", stderr="")

    monkeypatch.setattr(linux_kernel_kbuild.subprocess, "run", grep_empty)
    check = ExistenceCheck(kernel_tree)
    rel = "include/linux/kernel.h"
    assert check.violations(rel, "int before;\n", "int after;\n") == []
    assert check.unchecked_files() == {rel}


def test_source_without_compile_command_is_unchecked(
    monkeypatch, kernel_tree, clang_tool
):
    def unavailable(root, rel):
        raise BuildContextUnavailable(f"no ancestor build compiles {rel}")

    monkeypatch.setattr(linux_kernel_kbuild, "compile_command", unavailable)
    check = ExistenceCheck(kernel_tree)
    assert check.violations("init/main.c", "int before;\n", "int after;\n") == []
    assert check.unchecked_files() == {"init/main.c"}
