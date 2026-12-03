"""Existence check: classification rules, differential subtraction, tool handling."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

from backops.core.execution.existence import (
    CheckerCrashError,
    CheckerError,
    ExistenceCheck,
    ProjectOverlay,
    overlay_file,
)
from backops.core.execution.existence import backends
from backops.core.execution.existence.backends import (
    Diag,
    resolve_python2_tool,
    run_python2,
)
from backops.core.execution.existence.classify import (
    ClassifyContext,
    _JavaTree,
    _location,
    _py_definition_regex,
    category,
    classify,
    subject_name,
)
from backops.core.execution.existence.introduced import patch_defined_symbols_by_file
from backops.core.execution.existence.python_version import (
    project_python_major,
    resolve_python_major,
)

GATE_RUN_BACKEND = "backops.core.execution.existence.check.run_backend"


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", *args],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _two_commit_repo(
    root: Path, base_files: dict[str, str], upstream_files: dict[str, str]
) -> str:
    """Target tree = first commit (checked out); returns the upstream commit sha."""
    root.mkdir(parents=True, exist_ok=True)
    _git(root, "init", "-q")
    for rel, content in base_files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(content)
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "target")
    target = _git(root, "rev-parse", "HEAD")
    for rel, content in upstream_files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(content)
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "--allow-empty", "-m", "upstream")
    upstream = _git(root, "rev-parse", "HEAD")
    _git(root, "checkout", "-q", "--detach", target)
    return upstream


def _diag(kind: str, message: str, file: str = "m.py", line: int = 1) -> Diag:
    return Diag(file=file, line=line, kind=kind, message=message, syntax=False)


def _tool_installed(name: str, relative: str) -> bool:
    try:
        backends._resolve_tool(name, relative)
        if name == "tsc":
            backends._node_types_dir()
    except CheckerError:
        return False
    return True


needs_pyright = pytest.mark.skipif(
    not _tool_installed("pyright", "node/node_modules/.bin/pyright"),
    reason="pyright is not installed",
)
needs_tsc = pytest.mark.skipif(
    not _tool_installed("tsc", "node/node_modules/.bin/tsc"),
    reason="tsc is not installed",
)
needs_javac = pytest.mark.skipif(
    not _tool_installed("javac", "jdk/bin/javac"), reason="javac is not installed"
)


class TestPythonClassification:
    @pytest.fixture
    def ctx(self, tmp_path):
        upstream = _two_commit_repo(
            tmp_path,
            {"pkg/__init__.py": "", "pkg/core.py": "def existing():\n    pass\n"},
            {
                "pkg/core.py": "def existing():\n    pass\n\ndef only_upstream():\n    pass\n"
            },
        )
        return lambda content="", commit=upstream: ClassifyContext(
            root=tmp_path, source_commit=commit, file_path="m.py", content=content
        )

    def test_member_access_uses_the_tree_rule(self, ctx):
        assert (
            classify(
                "python",
                _diag(
                    "reportAttributeAccessIssue",
                    'Cannot access attribute "existing" for class "X"',
                ),
                ctx(),
            )
            == "in_tree"
        )
        assert (
            classify(
                "python",
                _diag(
                    "reportAttributeAccessIssue",
                    'Cannot access attribute "only_upstream" for class "X"',
                ),
                ctx(),
            )
            == "violation"
        )
        assert (
            classify(
                "python",
                _diag(
                    "reportAttributeAccessIssue",
                    'Cannot access attribute "nowhere" for class "X"',
                ),
                ctx(),
            )
            == "external"
        )
        assert (
            classify(
                "python",
                _diag(
                    "reportAttributeAccessIssue",
                    'Cannot assign to attribute "nowhere" for class "X*"',
                ),
                ctx(),
            )
            == "external"
        )

    def test_tree_rule_sees_untracked_files(self, ctx, tmp_path):
        (tmp_path / "pkg/new.py").write_text("def fresh():\n    pass\n")
        assert (
            classify(
                "python",
                _diag(
                    "reportAttributeAccessIssue",
                    'Cannot access attribute "fresh" for class "X"',
                ),
                ctx(),
            )
            == "in_tree"
        )

    def test_missing_module_internal_vs_external(self, ctx):
        assert (
            classify(
                "python",
                _diag(
                    "reportMissingImports", 'Import "pkg.gone" could not be resolved'
                ),
                ctx(),
            )
            == "violation"
        )
        assert (
            classify(
                "python",
                _diag(
                    "reportMissingImports", 'Import "requests" could not be resolved'
                ),
                ctx(),
            )
            == "external"
        )

    def test_unknown_import_symbol_follows_its_module(self, ctx):
        d = _diag("reportAttributeAccessIssue", '"thing" is unknown import symbol')
        assert classify("python", d, ctx("from pkg.core import thing\n")) == "violation"
        assert classify("python", d, ctx("from os.path import thing\n")) == "external"

    def test_unknown_import_symbol_in_exploded_import(self, ctx):
        # The from-header sits 41 lines above the reported name — beyond any
        # fixed look-back window. The enclosing-statement lookup still follows
        # the module; the old 32-line window returned None here and misjudged
        # the os.path case as a violation.
        names = "\n".join(f"    pad{i}," for i in range(40))
        internal = f"from pkg.core import (\n{names}\n    thing,\n)\n"
        external = f"from os.path import (\n{names}\n    thing,\n)\n"
        d = _diag(
            "reportAttributeAccessIssue",
            '"thing" is unknown import symbol',
            "m.py",
            42,
        )
        assert classify("python", d, ctx(internal)) == "violation"
        assert classify("python", d, ctx(external)) == "external"

    def test_unknown_import_symbol_outside_any_import_fails_closed(self, ctx):
        d = _diag("reportAttributeAccessIssue", '"thing" is unknown import symbol')
        assert classify("python", d, ctx("x = thing\n")) == "violation"

    def test_unbound_name_always_counts(self, ctx):
        assert (
            classify(
                "python",
                _diag("reportUndefinedVariable", '"existing" is not defined'),
                ctx(),
            )
            == "violation"
        )

    def test_overload_callee_uses_the_tree_rule(self, ctx):
        d = _diag(
            "reportCallIssue", 'No overloads for "relpath" match the provided arguments'
        )
        assert classify("python", d, ctx()) == "external"
        d = _diag(
            "reportCallIssue",
            'No overloads for "existing" match the provided arguments',
        )
        assert classify("python", d, ctx()) == "in_tree"
        d = _diag(
            "reportCallIssue",
            'No overloads for "only_upstream" match the provided arguments',
        )
        assert classify("python", d, ctx()) == "violation"

    def test_git_failure_raises(self, ctx):
        d = _diag(
            "reportAttributeAccessIssue",
            'Cannot access attribute "nowhere" for class "X"',
        )
        with pytest.raises(CheckerError):
            classify("python", d, ctx(commit="0" * 40))

    def test_unused_binding_distinguishes_consumed_unpacking_from_dead_bindings(
        self, tmp_path
    ):
        def make_ctx(code: str, diags: tuple[Diag, ...] = ()) -> ClassifyContext:
            return ClassifyContext(
                root=tmp_path,
                source_commit="",
                file_path="m.py",
                content=code,
                post_diags=diags,
            )

        # Single-variable dead binding remains a violation (both Pyright and Python 2 shapes).
        single = (
            "def f(url, data):\n    substitutions = wrap(data)\n    return url % data\n"
        )
        d_py3 = _diag(
            "reportUnusedVariable",
            'Variable "substitutions" is not accessed',
            "m.py",
            2,
        )
        d_py2 = _diag(
            "reportUnusedVariable",
            "local variable 'substitutions' is assigned but never used",
            "m.py",
            2,
        )
        assert classify("python", d_py3, make_ctx(single, (d_py3,))) == "violation"
        assert classify("python", d_py2, make_ctx(single, (d_py2,))) == "violation"

        # Sequence unpacking in a for-loop where sibling k is accessed -> in_tree.
        for_unpack = (
            "def get_environ(self):\n"
            "    for k, v in self.headers.items():\n"
            "        if '_' in k:\n"
            "            del self.headers[k]\n"
        )
        d_v = _diag("reportUnusedVariable", 'Variable "v" is not accessed', "m.py", 2)
        assert classify("python", d_v, make_ctx(for_unpack, (d_v,))) == "in_tree"

        # Sequence unpacking in assignment where siblings iterations/salt are accessed -> in_tree.
        assign_unpack = (
            "def harden_runtime(self, password, encoded):\n"
            "    algorithm, iterations, salt, hash = encoded.split('$', 3)\n"
            "    return self.encode(password, salt, int(iterations))\n"
        )
        d_alg = _diag(
            "reportUnusedVariable", 'Variable "algorithm" is not accessed', "m.py", 2
        )
        d_hash = _diag(
            "reportUnusedVariable", 'Variable "hash" is not accessed', "m.py", 2
        )
        assert (
            classify("python", d_alg, make_ctx(assign_unpack, (d_alg, d_hash)))
            == "in_tree"
        )
        assert (
            classify("python", d_hash, make_ctx(assign_unpack, (d_alg, d_hash)))
            == "in_tree"
        )

        # Sequence unpacking where ALL unpacked bindings are unused -> violation.
        all_unused = "def f():\n    a, b = pair()\n    return 0\n"
        d_a = _diag("reportUnusedVariable", 'Variable "a" is not accessed', "m.py", 2)
        d_b = _diag("reportUnusedVariable", 'Variable "b" is not accessed', "m.py", 2)
        assert classify("python", d_a, make_ctx(all_unused, (d_a, d_b))) == "violation"
        assert classify("python", d_b, make_ctx(all_unused, (d_a, d_b))) == "violation"

        # Sequence unpacking where the only other binding is a '_' throwaway -> violation.
        throwaway_only = (
            "def f(data):\n    _, substitutions = pair(data)\n    return data\n"
        )
        assert (
            classify("python", d_py3, make_ctx(throwaway_only, (d_py3,))) == "violation"
        )

        # Chained assignment where one target is unused is not sequence unpacking -> violation.
        chained = "def f():\n    a = b = pair()\n    return b\n"
        assert classify("python", d_a, make_ctx(chained, (d_a,))) == "violation"

        # Attribute/subscript siblings must not be mistaken for accessed local variable bindings.
        attr_unpack = (
            "def f(self, arr, i):\n    self.x, a = pair()\n    arr[i], b = pair()\n"
        )
        d_b3 = _diag("reportUnusedVariable", 'Variable "b" is not accessed', "m.py", 3)
        assert classify("python", d_a, make_ctx(attr_unpack, (d_a,))) == "violation"
        assert classify("python", d_b3, make_ctx(attr_unpack, (d_b3,))) == "violation"


def test_py_definition_regex():
    cases = [
        ("def timeout(self):", True),
        ("    async def timeout(self):", True),
        ("class timeout:", True),
        ("timeout = 3", True),
        ("    timeout: int = 3", True),
        ("    timeout: int", True),
        ("        self.timeout = 3", True),
        ("        cls.timeout: float = 3.0", True),
        ("from pkg.conf import other, timeout", True),
        ("import pkg.conf as timeout", True),
        ("call(timeout=3)", False),
        ("    timeout=3,", False),
        ("    timeout: int = 3,", False),
        ("if timeout == 3:", False),
        ("x = obj.timeout", False),
        ("timeouts = 3", False),
    ]
    for line, defines in cases:
        assert bool(re.search(_py_definition_regex("timeout"), line, re.M)) is defines


def test_javascript_module_specifiers(tmp_path):
    ctx = ClassifyContext(root=tmp_path, source_commit="", file_path="a.js", content="")
    assert (
        classify(
            "javascript",
            _diag(
                "TS2307",
                "Cannot find module './missing' or its corresponding type declarations.",
                "a.js",
            ),
            ctx,
        )
        == "violation"
    )
    assert (
        classify(
            "javascript",
            _diag(
                "TS2307",
                "Cannot find module 'lodash' or its corresponding type declarations.",
                "a.js",
            ),
            ctx,
        )
        == "external"
    )
    assert (
        classify(
            "javascript", _diag("TS2304", "Cannot find name 'noSuch'.", "a.js"), ctx
        )
        == "violation"
    )


def test_ts2724_names_the_member_and_follows_its_module(tmp_path):
    ctx = ClassifyContext(root=tmp_path, source_commit="", file_path="a.ts", content="")
    builtin = _diag(
        "TS2724",
        "'\"fs\"' has no exported member named 'readFileSynx'. Did you mean 'readFileSync'?",
        "a.ts",
    )
    local = _diag(
        "TS2724",
        "'\"./b\"' has no exported member named 'hepler'. Did you mean 'helper'?",
        "a.ts",
    )
    assert subject_name("javascript", builtin) == "readFileSynx"
    assert classify("javascript", builtin, ctx) == "external"
    assert classify("javascript", local, ctx) == "violation"


def test_java_upstream_vs_target_trees(tmp_path):
    existing = "package org.app;\npublic class Existing {}\n"
    upstream = _two_commit_repo(
        tmp_path,
        {"src/main/java/org/app/Existing.java": existing},
        {
            "src/main/java/org/app/NewThing.java": "package org.app;\npublic class NewThing {}\n"
        },
    )
    ctx = ClassifyContext(
        root=tmp_path,
        source_commit=upstream,
        file_path="src/main/java/org/app/User.java",
        content="package org.app;\nimport org.junit.Test;\npublic class User {}\n",
    )
    in_pkg = "kindname.class, {}, , , (compiler.misc.location: kindname.package, org.app, null)"
    assert (
        classify(
            "java",
            _diag("compiler.err.cant.resolve.location", in_pkg.format("NewThing")),
            ctx,
        )
        == "violation"
    )
    assert (
        classify(
            "java",
            _diag("compiler.err.cant.resolve.location", in_pkg.format("Existing")),
            ctx,
        )
        == "in_tree"
    )
    assert (
        classify("java", _diag("compiler.err.doesnt.exist", "org.junit"), ctx)
        == "external"
    )
    imported = "kindname.class, Test, , , (compiler.misc.location: kindname.class, org.app.User, null)"
    assert (
        classify("java", _diag("compiler.err.cant.resolve.location", imported), ctx)
        == "external"
    )


def test_java_generic_and_nested_locations():
    tree = _JavaTree(["src/org/app/Box.java", "src/org/app/Outer.java"])
    assert tree.has_class("org.app.Box<java.util.Map<K, V>>")
    assert tree.has_class("org.app.Box<T>.Inner")
    assert tree.has_class("org.app.Outer.Inner")
    assert tree.has_class("org.app.Outer$Inner")
    assert not tree.has_class("org.app.Missing.Inner")
    msg = "kindname.method, zz, , , (compiler.misc.location: kindname.class, org.app.Box<java.util.Map<K, V>>, null)"
    assert _location(msg) == ("class", "org.app.Box<java.util.Map<K, V>>")


def test_java_package_root_needs_a_path_boundary(tmp_path):
    (tmp_path / "src/myorg/app").mkdir(parents=True)
    (tmp_path / "src/myorg/app/A.java").write_text("package org.app;\nclass A {}\n")
    (tmp_path / "lib/org/app").mkdir(parents=True)
    (tmp_path / "lib/org/app/B.java").write_text("package org.app;\nclass B {}\n")
    assert backends._package_roots(
        tmp_path, ["src/myorg/app/A.java", "lib/org/app/B.java"]
    ) == {"lib"}


def test_subject_names_and_categories():
    assert (
        subject_name("python", _diag("reportUndefinedVariable", '"foo" is not defined'))
        == "foo"
    )
    assert (
        subject_name(
            "python", _diag("reportCallIssue", 'Argument missing for parameter "b"')
        )
        is None
    )
    assert (
        subject_name(
            "javascript",
            _diag("TS2305", "Module '\"./a\"' has no exported member 'thing'.", "a.ts"),
        )
        == "thing"
    )
    assert (
        subject_name(
            "javascript",
            _diag(
                "TS2724",
                "'\"fs\"' has no exported member named 'readFileSynx'. Did you mean 'readFileSync'?'",
                "a.ts",
            ),
        )
        == "readFileSynx"
    )
    assert (
        subject_name("javascript", _diag("TS2304", "Cannot find name 'nope'.", "a.ts"))
        == "nope"
    )
    assert (
        subject_name(
            "javascript",
            _diag("TS2339", "Property 'y' does not exist on type 'Z'.", "a.ts"),
        )
        == "y"
    )
    assert (
        subject_name(
            "javascript",
            _diag(
                "TS2307",
                "Cannot find module './missing' or its corresponding type declarations.",
                "a.ts",
            ),
        )
        is None
    )
    assert (
        subject_name(
            "java", _diag("compiler.err.cant.resolve", "kindname.method, run, , ")
        )
        == "run"
    )
    assert (
        category(
            "python", _diag("reportMissingImports", 'Import "x" could not be resolved')
        )
        == "missing_module"
    )
    assert (
        category(
            "python",
            _diag("reportAttributeAccessIssue", '"x" is unknown import symbol'),
        )
        == "unknown_import"
    )
    assert (
        category(
            "javascript",
            _diag("TS2339", "Property 'y' does not exist on type 'Z'.", "a.ts"),
        )
        == "no_member"
    )


def test_overlay_restores_prior_state(tmp_path):
    existing = tmp_path / "keep.py"
    existing.write_text("original\n")
    with overlay_file(tmp_path, "keep.py", "changed\n"):
        assert existing.read_text() == "changed\n"
    assert existing.read_text() == "original\n"

    with overlay_file(tmp_path, "new/dir/file.py", "x = 1\n"):
        assert (tmp_path / "new/dir/file.py").exists()
    assert not (tmp_path / "new").exists()

    with overlay_file(tmp_path, "keep.py", "bad \udcff byte\n"):
        assert existing.read_bytes() == b"bad \xff byte\n"
    assert existing.read_text() == "original\n"


def test_overlay_write_failure_restores_original(tmp_path, monkeypatch):
    existing = tmp_path / "keep.py"
    existing.write_text("original\n")
    real_write = Path.write_bytes
    calls = []

    def failing_write(self, data):
        calls.append(self)
        if len(calls) == 1:
            self.open("wb").close()
            raise OSError("disk full")
        return real_write(self, data)

    monkeypatch.setattr(Path, "write_bytes", failing_write)
    with pytest.raises(OSError):
        with overlay_file(tmp_path, "keep.py", "changed\n"):
            pass
    assert existing.read_text() == "original\n"

    calls.clear()
    with pytest.raises(OSError):
        with overlay_file(tmp_path, "new/dir/file.py", "x = 1\n"):
            pass
    assert not (tmp_path / "new").exists()


def test_project_overlay_context_manager_and_path_validation(tmp_path):
    (tmp_path / "existing.py").write_text("old\n")
    changes = []
    with ProjectOverlay(
        tmp_path, on_change=lambda: changes.append(1), empty_removes=False
    ) as overlay:
        overlay.write({"existing.py": "", "sub/empty.py": ""})
        assert (tmp_path / "existing.py").read_text() == ""
        assert (tmp_path / "sub/empty.py").read_text() == ""
        with pytest.raises(ValueError):
            overlay.write({"../escape.py": "x\n"})
    assert (tmp_path / "existing.py").read_text() == "old\n"
    assert not (tmp_path / "sub").exists()
    assert len(changes) == 2


def _undefined_name_backend(runs: list[str] | None = None):
    def fake_run_backend(language, root, rel):
        content = (root / rel).read_text()
        if runs is not None:
            runs.append(content)
        return [
            _diag("reportUndefinedVariable", f'"{m.group()}" is not defined', rel, i)
            for i, line in enumerate(content.splitlines(), 1)
            for m in [re.search(r"MISSING_\w+", line)]
            if m
        ]

    return fake_run_backend


def test_check_subtracts_base_and_exempts_cross_file_patch_names(tmp_path, monkeypatch):
    runs: list[str] = []
    monkeypatch.setattr(GATE_RUN_BACKEND, _undefined_name_backend(runs))
    (tmp_path / "m.py").write_text("ON DISK\n")
    patch = (
        "--- a/m.py\n+++ b/m.py\n@@ -1 +1 @@\n+x = 1\n"
        "+MISSING_same = 1\n"
        "--- a/other.py\n+++ b/other.py\n@@ -1 +1 @@\n+MISSING_patch = 1\n"
    )
    check = ExistenceCheck(tmp_path, "", patch)
    base = "x = MISSING_old\n"
    updated = (
        "x = MISSING_old\ny = MISSING_old\nz = MISSING_new\n"
        "w = MISSING_patch\nv = MISSING_same\n"
    )

    violations = check.violations("m.py", base, updated)

    # MISSING_patch is defined by the patch in another file (ordering); a name
    # the patch defines in m.py itself is a measured fact when it stays
    # unresolved in m.py's whole candidate.
    assert violations == [
        ("undefined_name", 3, '"MISSING_new" is not defined'),
        ("undefined_name", 5, '"MISSING_same" is not defined'),
    ]


def test_unnamed_messages_are_mapped_across_unchanged_lines(tmp_path, monkeypatch):
    def fake_run_backend(language, root, rel):
        lines = (root / rel).read_text().splitlines()
        return [
            _diag("reportCallIssue", "Expected 1 positional argument", rel, i)
            for i, line in enumerate(lines, 1)
            if "(1, 2)" in line
        ]

    monkeypatch.setattr(GATE_RUN_BACKEND, fake_run_backend)
    check = ExistenceCheck(tmp_path, "")
    base = "f(1, 2)\n"

    assert check.violations("m.py", base, "g(0)\nf(1, 2)\ng(1, 2)\n") == [
        ("call_mismatch", 3, "Expected 1 positional argument")
    ]


def test_unnamed_messages_retain_multiplicity_and_line_mapping(tmp_path, monkeypatch):
    def fake_run_backend(language, root, rel):
        lines = (root / rel).read_text().splitlines()
        return [
            _diag("reportCallIssue", "Expected 1 positional argument", rel, i)
            for i, line in enumerate(lines, 1)
            if "f(1, 2)" in line
        ]

    monkeypatch.setattr(GATE_RUN_BACKEND, fake_run_backend)
    check = ExistenceCheck(tmp_path, "")
    base = "header\nf(1, 2)\n"
    # Baseline has 1 call to f(1, 2) at line 2.
    # Updated shifts line 2 to line 4, and adds a duplicate call at line 5.
    updated = "inserted_1\ninserted_2\nheader\nf(1, 2)\nf(1, 2)\n"
    violations = check.violations("m.py", base, updated)
    # Exactly one violation on the newly introduced duplicate call at line 5:
    assert violations == [("call_mismatch", 5, "Expected 1 positional argument")]


def test_invalidate_drops_stale_base_diagnostics(tmp_path, monkeypatch):
    def fake_run_backend(language, root, rel):
        defined = "value = 1" in (root / "dep.py").read_text()
        content = (root / rel).read_text()
        if defined or "value" not in content:
            return []
        return [
            _diag(
                "reportAttributeAccessIssue", '"value" is unknown import symbol', rel, 1
            )
        ]

    monkeypatch.setattr(GATE_RUN_BACKEND, fake_run_backend)
    (tmp_path / "dep.py").write_text("value = 1\n")
    check = ExistenceCheck(tmp_path, "")
    base = "from dep import value\n"
    updated = base + "print(value)\n"
    assert check.violations("m.py", base, updated) == []

    (tmp_path / "dep.py").write_text("other = 1\n")
    assert check.violations("m.py", base, updated) != []
    check.invalidate()
    assert check.violations("m.py", base, updated) == []


def test_paths_are_normalized_and_confined_to_the_root(tmp_path, monkeypatch):
    monkeypatch.setattr(GATE_RUN_BACKEND, _undefined_name_backend())
    check = ExistenceCheck(tmp_path / "repo", "")
    (tmp_path / "repo").mkdir()
    updated = "x = MISSING_new\n"

    assert check.violations("./pkg/../m.py", "", updated) == [
        ("undefined_name", 1, '"MISSING_new" is not defined')
    ]
    for bad in (str(tmp_path / "repo/m.py"), "../escape.py", "pkg/../../escape.py"):
        with pytest.raises(ValueError):
            check.violations(bad, "", updated)
        with pytest.raises(ValueError):
            with overlay_file(tmp_path / "repo", bad, updated):
                pass
    assert not (tmp_path / "escape.py").exists()


def test_unsupported_language_is_not_judged(tmp_path):
    assert (
        ExistenceCheck(tmp_path).violations("a.go", "package x\n", "package y\n") == []
    )


def test_non_kernel_c_has_no_applicable_existence_backend(tmp_path):
    """Generic C syntax support does not imply a usable kernel backend.

    Applicable kernel preparation failures are tested separately in
    test_c_linux_kernel_context.py and must still raise CheckerError.
    """
    check = ExistenceCheck(tmp_path)
    assert check.violations("a.c", "int x;\n", "int y;\n") == []
    assert check.unchecked_files() == {"a.c"}


def test_missing_checker_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("BACKOPS_TOOLS_DIR", str(tmp_path))
    monkeypatch.setenv("PATH", "")
    with pytest.raises(CheckerError):
        backends.run_pyright(tmp_path, "a.py")


def _fake_tool(tmp_path: Path, monkeypatch, stdout: str, rc: int) -> None:
    (tmp_path / "out.txt").write_text(stdout)
    script = tmp_path / "fake-tool"
    script.write_text(f"#!/bin/sh\ncat '{tmp_path / 'out.txt'}'\nexit {rc}\n")
    script.chmod(0o755)
    monkeypatch.setattr(backends, "_resolve_tool", lambda name, relative: script)
    monkeypatch.setattr(backends, "_node_types_dir", lambda: tmp_path)


def test_tsc_nonzero_exit_without_diagnostics_raises(tmp_path, monkeypatch):
    stdout = "Debug Failure. False expression.\n    at foo (tsc.js:1:1)\n"
    _fake_tool(tmp_path, monkeypatch, stdout, 1)
    with pytest.raises(CheckerError, match="tsc rc=1"):
        backends.run_tsc(tmp_path, "a.ts")


def test_pyright_error_exit_without_errors_raises(tmp_path, monkeypatch):
    output = {
        "generalDiagnostics": [],
        "summary": {"filesAnalyzed": 1, "errorCount": 0},
    }
    _fake_tool(tmp_path, monkeypatch, json.dumps(output), 1)
    with pytest.raises(CheckerError, match="pyright rc=1"):
        backends.run_pyright(tmp_path, "a.py")
    assert not list(tmp_path.glob(".backops-pyright-*"))


def test_javac_error_exit_without_diagnostics_raises(tmp_path, monkeypatch):
    _git(tmp_path, "init", "-q")
    (tmp_path / "A.java").write_text("class A {}\n")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "init")
    _fake_tool(tmp_path, monkeypatch, "", 1)
    with pytest.raises(CheckerError, match="javac rc=1"):
        backends.run_javac(tmp_path, "A.java")


def test_git_listing_failure_raises(tmp_path):
    with pytest.raises(CheckerError, match="git"):
        backends.java_source_roots(tmp_path, "A.java")


def test_patch_defined_symbols_keyed_by_file_across_languages():
    patch = (
        "--- a/pkg/mod.py\n+++ b/pkg/mod.py\n@@ -1 +1,3 @@\n"
        "+def helper():\n+    pass\n+LIMIT = 3\n"
        "--- a/web/a.js\n+++ b/web/a.js\n@@ -1 +1,2 @@\n"
        "+export function render() {}\n+exports.parseThing = parse;\n"
        "--- a/src/A.java\n+++ b/src/A.java\n@@ -1 +1,2 @@\n"
        "+public class Holder {\n+    public static String encodeValue(String v) {\n"
    )
    by_file = patch_defined_symbols_by_file(patch)
    assert {"helper", "LIMIT"} <= by_file["pkg/mod.py"]
    assert {"render", "parseThing"} <= by_file["web/a.js"]
    assert {"Holder", "encodeValue"} <= by_file["src/A.java"]


@pytest.mark.integration
@needs_pyright
def test_pyright_backend_end_to_end(tmp_path):
    upstream = _two_commit_repo(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/core.py": "def existing():\n    pass\n",
            "app.py": "from pkg.core import existing\n",
        },
        {"pkg/extra.py": "VALUE = 1\n"},
    )
    check = ExistenceCheck(tmp_path, upstream)
    base = "from pkg.core import existing\n"
    updated = base + "from pkg.gone import x\nimport not_installed_pkg_xyz\n"

    violations = check.violations("app.py", base, updated)

    assert [(kind, line) for kind, line, _ in violations] == [("missing_module", 2)]
    assert (tmp_path / "app.py").read_text() == base


@pytest.mark.integration
@needs_pyright
def test_pyright_ignores_project_config_that_disables_rules(tmp_path):
    off = {
        "typeCheckingMode": "off",
        "reportUndefinedVariable": "none",
        "reportMissingImports": "none",
    }
    pyproject = (
        '[tool.pyright]\ntypeCheckingMode = "off"\nreportUndefinedVariable = "none"\n'
    )
    _two_commit_repo(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/core.py": "def existing():\n    pass\n",
            "sub/app.py": "from pkg.core import existing\n",
            "pyrightconfig.json": json.dumps(off),
            "pyproject.toml": pyproject,
        },
        {},
    )
    check = ExistenceCheck(tmp_path, "")
    base = "from pkg.core import existing\n"

    for rel in ("sub/app.py", "app.py"):
        violations = check.violations(rel, base, base + "print(undefined_xyz)\n")
        assert [(kind, line) for kind, line, _ in violations] == [("undefined_name", 2)]
    assert (
        sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(".backops"))
        == []
    )


@pytest.mark.integration
@needs_tsc
def test_tsc_backend_module_members(tmp_path):
    _two_commit_repo(
        tmp_path, {"b.ts": "export function helper() {}\n", "a.ts": "export {};\n"}, {}
    )
    check = ExistenceCheck(tmp_path, "")
    base = "export {};\n"
    updated = 'import { readFileSynx } from "fs";\nimport { hepler } from "./b";\nexport {};\n'

    violations = check.violations("a.ts", base, updated)

    assert [(kind, line) for kind, line, _ in violations] == [("unknown_import", 2)]


@pytest.mark.integration
@needs_javac
def test_javac_generic_and_nested_owner_is_a_violation(tmp_path):
    root = tmp_path / "my repo"
    box = "package org.app;\npublic class Box<T> {\n  public void put(T t) {}\n}\n"
    outer = (
        "package org.app;\npublic class Outer {\n  public static class Inner {}\n}\n"
    )
    user = "package org.app;\npublic class User {\n  void u() {\n  }\n}\n"
    upstream = _two_commit_repo(
        root,
        {
            "src/main/java/org/app/Box.java": box,
            "src/main/java/org/app/Outer.java": outer,
            "src/main/java/org/app/User.java": user,
        },
        {
            "src/main/java/org/app/Box.java": box.replace(
                "put(T t) {}", "put(T t) {}\n  public void zz() {}"
            ),
            "src/main/java/org/app/Outer.java": outer.replace(
                "Inner {}", "Inner {\n    public static void yy() {}\n  }"
            ),
        },
    )
    check = ExistenceCheck(root, upstream)
    updated = user.replace(
        "void u() {\n",
        "void u() {\n    new Box<String>().zz();\n    Outer.Inner.yy();\n",
    )

    violations = check.violations("src/main/java/org/app/User.java", user, updated)

    assert [(kind, line) for kind, line, _ in violations] == [
        ("undefined_symbol", 4),
        ("undefined_symbol", 5),
    ]


@pytest.mark.parametrize(
    ("filename", "content", "major"),
    [
        (
            "setup.py",
            "from setuptools import setup\nsetup(classifiers=['Programming Language :: Python :: 3 :: Only'])\n",
            3,
        ),
        (
            "setup.py",
            "from setuptools import setup\nsetup(python_requires='>=2.7,<3')\n",
            2,
        ),
        ("setup.cfg", "[options]\npython_requires = >=3.5\n", 3),
        (
            "setup.cfg",
            "[metadata]\nclassifiers =\n    Programming Language :: Python :: 2\n",
            2,
        ),
        ("pyproject.toml", '[project]\nrequires-python = ">=3.8"\n', 3),
        ("pyproject.toml", '[project]\nrequires-python = ">=2.7,<3"\n', 2),
        ("tox.ini", "[testenv]\nbasepython = python2.7\n", 2),
        ("tox.ini", "[testenv:py3]\nbasepython = python3\n", 3),
        ("tox.ini", "[tox]\nenvlist = py26,py27,py33,pep8\n", 2),
        ("tox.ini", "[tox]\nenvlist = py{27,33}\n", 2),
        ("tox.ini", "[tox]\nenvlist = py38,py39,pep8\n", 3),
        ("tox.ini", "[tox]\nenvlist = pep8,docs\n", None),
        (
            "tox.ini",
            "[testenv]\nbasepython = python3\n\n[tox]\nenvlist = py27\n",
            3,
        ),
    ],
)
def test_project_python_major(tmp_path, monkeypatch, filename, content, major):
    monkeypatch.delenv("BACKOPS_TARGET_PYTHON_VERSION", raising=False)
    (tmp_path / filename).write_text(content)
    assert project_python_major(tmp_path) == major


@pytest.mark.parametrize("classifiers", [[], ["Programming Language :: Python :: 2.7"]])
def test_lower_bound_requirement_does_not_override_python2(
    tmp_path, monkeypatch, classifiers
):
    monkeypatch.delenv("BACKOPS_TARGET_PYTHON_VERSION", raising=False)
    if resolve_python2_tool() is None:
        pytest.skip("python2 interpreter not installed")
    (tmp_path / "setup.py").write_text(
        "from setuptools import setup\n"
        f"setup(python_requires='>=2.7', classifiers={classifiers!r})\n"
    )
    base = "print 'hello'\n"
    (tmp_path / "app.py").write_text(base)
    check = ExistenceCheck(tmp_path)
    candidate = base + "value = unicode(123)\nprint value\n"
    assert check.violations("app.py", base, candidate) == []
    assert check.violations("app.py", base, candidate + "print MISSING_VALUE\n") == [
        ("undefined_name", 4, '"MISSING_VALUE" is not defined')
    ]


@pytest.mark.parametrize("exit_code", [0, 1])
def test_python2_probe_failure_aborts_check(tmp_path, monkeypatch, exit_code):
    monkeypatch.delenv("BACKOPS_TARGET_PYTHON_VERSION", raising=False)
    tool = tmp_path / "failed-python2"
    tool.write_text(
        f"#!/bin/sh\necho 'interpreter startup failed' >&2\nexit {exit_code}\n"
    )
    tool.chmod(0o755)
    monkeypatch.setenv("BACKOPS_PYTHON2", str(tool))
    base = "print 'hello'\n"
    (tmp_path / "app.py").write_text(base)
    check = ExistenceCheck(tmp_path)
    with pytest.raises(CheckerError):
        check.violations("app.py", base, base + "value = 1\n")
    assert (tmp_path / "app.py").read_text() == base


def test_setup_metadata_is_not_executed(tmp_path, monkeypatch):
    monkeypatch.delenv("BACKOPS_TARGET_PYTHON_VERSION", raising=False)
    (tmp_path / "setup.py").write_text(
        "raise RuntimeError('must not execute setup.py')\n"
        "from setuptools import setup\n"
        "setup(classifiers=['Programming Language :: Python :: 3 :: Only'])\n"
    )
    assert project_python_major(tmp_path) == 3


def test_python_requires_overrides_tox_envlist(tmp_path, monkeypatch):
    monkeypatch.delenv("BACKOPS_TARGET_PYTHON_VERSION", raising=False)
    (tmp_path / "setup.py").write_text(
        "from setuptools import setup\nsetup(python_requires='>=3.6')\n"
    )
    (tmp_path / "tox.ini").write_text("[tox]\nenvlist = py27\n")
    assert project_python_major(tmp_path) == 3


def test_tox_envlist_py2_selects_python2_checker(tmp_path, monkeypatch):
    # A py2-supporting envlist must route the check to the Python 2
    # checker, which reports the used-before-assignment name that a
    # pyright pass under Python 3 semantics would silently accept.
    monkeypatch.delenv("BACKOPS_TARGET_PYTHON_VERSION", raising=False)
    if resolve_python2_tool() is None:
        pytest.skip("python2 interpreter not installed")
    (tmp_path / "tox.ini").write_text("[tox]\nenvlist = py26,py27,py33,pep8\n")
    base = "import os\n\n\ndef format_url(url, data):\n    return url % data\n"
    (tmp_path / "app.py").write_text(base)
    check = ExistenceCheck(tmp_path)
    candidate = base.replace(
        "    return url % data\n",
        "    substitutions = os.path.join(data, substitutions)\n"
        "    return url % data\n",
    )
    assert check.violations("app.py", base, candidate) == [
        ("undefined_name", 5, '"substitutions" is not defined'),
        (
            "unused_binding",
            5,
            "local variable 'substitutions' is assigned but never used",
        ),
    ]


def test_unused_binding_is_flagged_and_base_cancels(tmp_path, monkeypatch):
    monkeypatch.delenv("BACKOPS_TARGET_PYTHON_VERSION", raising=False)
    if resolve_python2_tool() is None:
        pytest.skip("python2 interpreter not installed")
    (tmp_path / "tox.ini").write_text("[tox]\nenvlist = py27,pep8\n")
    base = (
        "import os\n"
        "\n"
        "\n"
        "def keep(path):\n"
        "    dead = os.getcwd()\n"  # pre-existing unused binding: base-side
        "    return path\n"
    )
    (tmp_path / "app.py").write_text(base)
    check = ExistenceCheck(tmp_path)
    # Inserting a line above shifts `dead`; the base diagnostic must cancel
    # through the unchanged-line map and leave no violation.
    shifted = base.replace(
        "    return path\n",
        "    extra = os.linesep\n    print extra\n    return path\n",
    )
    assert check.violations("app.py", base, shifted) == []
    # A newly created binding that nothing reads is a violation.
    unused = base.replace(
        "    return path\n",
        "    wrapped = os.getcwd()\n    return path\n",
    )
    assert check.violations("app.py", base, unused) == [
        ("unused_binding", 6, "local variable 'wrapped' is assigned but never used")
    ]


def test_argument_fix_that_leaves_binding_unused_is_flagged(tmp_path, monkeypatch):
    # The two one-token fixes for a used-before-assignment violation both
    # resolve the name; only rebinding the parameter keeps the binding in
    # use, and the unused-binding rule must reject the other one.
    monkeypatch.delenv("BACKOPS_TARGET_PYTHON_VERSION", raising=False)
    if resolve_python2_tool() is None:
        pytest.skip("python2 interpreter not installed")
    (tmp_path / "tox.ini").write_text("[tox]\nenvlist = py26,py27,py33,pep8\n")
    base = "import os\n\n\ndef format_url(url, data):\n    return url % data\n"
    (tmp_path / "app.py").write_text(base)
    check = ExistenceCheck(tmp_path)
    wrong_fix = base.replace(
        "    return url % data\n",
        "    substitutions = os.path.join(data)\n    return url % data\n",
    )
    assert check.violations("app.py", base, wrong_fix) == [
        (
            "unused_binding",
            5,
            "local variable 'substitutions' is assigned but never used",
        )
    ]
    right_fix = base.replace(
        "    return url % data\n",
        "    data = os.path.join(data)\n    return url % data\n",
    )
    assert check.violations("app.py", base, right_fix) == []


def test_resolve_python_major_compiler_acceptance():
    tool = resolve_python2_tool()
    if tool is None:
        pytest.skip("python2 interpreter not installed")
    assert resolve_python_major("print 'hello'\n", "legacy.py", tool) == 2
    assert resolve_python_major("def broken(:\n", "broken.py", tool) == 3
    assert resolve_python_major("print 'hello'\n", "legacy.py", None) is None


def test_preflight_fixes_declared_frontend_for_every_listed_file(tmp_path, monkeypatch):
    monkeypatch.delenv("BACKOPS_TARGET_PYTHON_VERSION", raising=False)
    (tmp_path / "setup.py").write_text(
        "from setuptools import setup\n"
        "setup(classifiers=['Programming Language :: Python :: 3 :: Only'])\n"
    )
    (tmp_path / "app.py").write_text("value = 1\n")
    check = ExistenceCheck(tmp_path)
    check.preflight(["app.py", "missing.py"])

    def _fail(content, filename, python2):
        raise AssertionError("python major must already be fixed by preflight")

    monkeypatch.setattr(
        "backops.core.execution.existence.check.resolve_python_major", _fail
    )
    frontends: list[str] = []

    def _stub_backend(backend_id, root, rel):
        frontends.append(backend_id)
        return []

    monkeypatch.setattr(
        "backops.core.execution.existence.check.run_backend", _stub_backend
    )
    base = "value = 1\n"
    check.violations("app.py", base, base + "value = 2\n")
    assert frontends == ["python", "python"]


def test_preflight_undeclared_uses_pristine_target_bytes(tmp_path, monkeypatch):
    monkeypatch.delenv("BACKOPS_TARGET_PYTHON_VERSION", raising=False)
    if resolve_python2_tool() is None:
        pytest.skip("python2 interpreter not installed")
    (tmp_path / "legacy.py").write_text("print 'hello'\n")
    check = ExistenceCheck(tmp_path)
    check.preflight(["legacy.py"])

    def _fail(content, filename, python2):
        raise AssertionError("python major must already be fixed by preflight")

    monkeypatch.setattr(
        "backops.core.execution.existence.check.resolve_python_major", _fail
    )
    frontends: list[str] = []

    def _stub_python2(root, rel):
        frontends.append("python2")
        return []

    monkeypatch.setattr(
        "backops.core.execution.existence.check.run_python2", _stub_python2
    )
    base = "print 'hello'\n"
    check.violations("legacy.py", base, base + "value = 1\n")
    assert frontends == ["python2", "python2"]


def test_preflight_records_unchecked_when_no_compiler_accepts_base(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("BACKOPS_TARGET_PYTHON_VERSION", raising=False)
    monkeypatch.setattr(
        "backops.core.execution.existence.check.resolve_python2_tool", lambda: None
    )
    (tmp_path / "legacy.py").write_text("print 'hello'\n")
    check = ExistenceCheck(tmp_path)
    check.preflight(["legacy.py"])
    assert check.unchecked_files() == {"legacy.py"}

    def _fail(*args, **kwargs):
        raise AssertionError("unchecked files must not reach a frontend")

    monkeypatch.setattr("backops.core.execution.existence.check.run_backend", _fail)
    monkeypatch.setattr("backops.core.execution.existence.check.run_python2", _fail)
    base = "print 'hello'\n"
    assert check.violations("legacy.py", base, base + "value = 1\n") == []
    assert (tmp_path / "legacy.py").read_text() == base


def test_preflight_declared_python2_without_interpreter_aborts(tmp_path, monkeypatch):
    monkeypatch.delenv("BACKOPS_TARGET_PYTHON_VERSION", raising=False)
    (tmp_path / "pyrightconfig.json").write_text('{"pythonVersion": "2.7"}\n')
    (tmp_path / "app.py").write_text("value = 1\n")
    monkeypatch.setattr(
        "backops.core.execution.existence.check.resolve_python2_tool", lambda: None
    )
    check = ExistenceCheck(tmp_path)
    with pytest.raises(CheckerError):
        check.preflight(["app.py"])


@needs_pyright
@pytest.mark.parametrize(
    "metadata",
    [
        None,
        "from setuptools import setup\nsetup(classifiers=['Programming Language :: Python :: 3 :: Only'])\n",
    ],
)
def test_python3_candidate_errors_do_not_change_backend(
    tmp_path, monkeypatch, metadata
):
    monkeypatch.delenv("BACKOPS_TARGET_PYTHON_VERSION", raising=False)
    if metadata is not None:
        (tmp_path / "setup.py").write_text(metadata)
    base = "value = 1\n"
    (tmp_path / "app.py").write_text(base)
    check = ExistenceCheck(tmp_path)

    violations = check.violations("app.py", base, "def broken(:\n")
    assert any(kind == "syntax_error" for kind, _, _ in violations)
    assert (tmp_path / "app.py").read_text() == base

    # An overlay or cache invalidation must not change the original target choice.
    (tmp_path / "setup.py").write_text(
        "from setuptools import setup\nsetup(python_requires='>=2.7,<3')\n"
    )
    monkeypatch.setenv("BACKOPS_TARGET_PYTHON_VERSION", "2.7")
    check.invalidate()
    for rel in ("app.py", "other.py"):
        violations = check.violations(rel, base, base + "value = MISSING_VALUE\n")
        assert ("undefined_name", 2, '"MISSING_VALUE" is not defined') in violations


def test_python2_syntax_errors_are_diagnostics(tmp_path):
    tool = resolve_python2_tool()
    if tool is None:
        pytest.skip("python2 interpreter not installed")
    (tmp_path / "legacy.py").write_text("def broken(:\n")
    diags = run_python2(tmp_path, "legacy.py")
    assert [(diag.line, diag.kind, diag.syntax) for diag in diags] == [
        (1, "syntax", True)
    ]
    assert diags[0].message.startswith("SyntaxError:")


def test_python2_candidate_errors_keep_original_backend(tmp_path, monkeypatch):
    monkeypatch.delenv("BACKOPS_TARGET_PYTHON_VERSION", raising=False)
    tool = resolve_python2_tool()
    if tool is None:
        pytest.skip("python2 interpreter not installed")
    base = "print 'hello'\n"
    (tmp_path / "legacy.py").write_text(base)
    check = ExistenceCheck(tmp_path)
    violations = check.violations("legacy.py", base, base + "def broken(:\n")
    assert any(kind == "syntax_error" and line == 2 for kind, line, _ in violations)
    assert (tmp_path / "legacy.py").read_text() == base

    monkeypatch.setenv("BACKOPS_TARGET_PYTHON_VERSION", "3")
    check.invalidate()
    violations = check.violations("legacy.py", base, base + "print(MISSING_VALUE)\n")
    assert violations == [("undefined_name", 2, '"MISSING_VALUE" is not defined')]


def test_python2_backend_finds_undefined_names(tmp_path):
    tool = resolve_python2_tool()
    if tool is None:
        pytest.skip("python2 interpreter not installed")
    (tmp_path / "legacy.py").write_text("print 'hello'\nprint MISSING_VAR\n")
    diags = run_python2(tmp_path, "legacy.py")
    assert len(diags) == 1
    assert diags[0].line == 2
    assert diags[0].kind == "reportUndefinedVariable"
    assert diags[0].message == '"MISSING_VAR" is not defined'
    assert not diags[0].syntax


@needs_javac
def test_javac_catches_weaker_access_override(tmp_path):
    root = tmp_path / "repo"
    iface = (
        "package org.app;\n"
        "public interface Store {\n"
        "  default String zonify(String code) { return code; }\n"
        "}\n"
    )
    impl_base = "package org.app;\npublic class JdbcStore implements Store {\n}\n"
    impl_bad = (
        "package org.app;\n"
        "public class JdbcStore implements Store {\n"
        "  protected String zonify(String code) { return code; }\n"
        "}\n"
    )
    upstream = _two_commit_repo(
        root,
        {
            "src/main/java/org/app/Store.java": iface,
            "src/main/java/org/app/JdbcStore.java": impl_base,
        },
        {},
    )
    check = ExistenceCheck(root, upstream)

    violations = check.violations(
        "src/main/java/org/app/JdbcStore.java", impl_base, impl_bad
    )

    assert [(kind, line) for kind, line, _ in violations] == [("inaccessible", 3)]


def test_python2_backend_checks_internal_imports_only(tmp_path):
    tool = resolve_python2_tool()
    if tool is None:
        pytest.skip("python2 interpreter not installed")
    root = tmp_path / "py2repo"
    base = "print 'ok'\nfrom pkg.core import existing\n"
    upstream = _two_commit_repo(
        root,
        {
            "setup.py": "Programming Language :: Python :: 2\n",
            "pkg/__init__.py": "",
            "pkg/core.py": "def existing():\n    pass\n",
            "app.py": base,
        },
        {},
    )
    updated = (
        base
        + "from external_pkg import something\n"
        + "from pkg.missing_mod import x\n"
        + "from pkg.core import missing_sym\n"
    )
    check = ExistenceCheck(root, upstream)

    violations = check.violations("app.py", base, updated)

    assert [(kind, line) for kind, line, _ in violations] == [
        ("missing_module", 4),
        ("unknown_import", 5),
    ]


def test_java_doesnt_exist_unimported_project_class(tmp_path):
    upstream = _two_commit_repo(
        tmp_path,
        {
            "src/main/java/org/c/OriginKeys.java": 'package org.c;\npublic class OriginKeys { public static final String UAA = "uaa"; }\n',
            "src/main/java/org/u/Svc.java": "package org.u;\npublic class Svc {}\n",
        },
        {},
    )
    unimported = ClassifyContext(
        root=tmp_path,
        source_commit=upstream,
        file_path="src/main/java/org/u/Svc.java",
        content="package org.u;\npublic class Svc { void f(String r) { if (OriginKeys.UAA.equals(r)) {} } }\n",
    )
    assert (
        classify("java", _diag("compiler.err.doesnt.exist", "OriginKeys"), unimported)
        == "violation"
    )
    imported_external = ClassifyContext(
        root=tmp_path,
        source_commit=upstream,
        file_path="src/main/java/org/u/Svc.java",
        content="package org.u;\nimport org.ext.OriginKeys;\npublic class Svc { void f(String r) { if (OriginKeys.UAA.equals(r)) {} } }\n",
    )
    assert (
        classify(
            "java",
            _diag("compiler.err.doesnt.exist", "OriginKeys"),
            imported_external,
        )
        == "external"
    )
    unimported_with_external_wildcard = ClassifyContext(
        root=tmp_path,
        source_commit=upstream,
        file_path="src/main/java/org/u/Svc.java",
        content="package org.u;\nimport org.ext.*;\npublic class Svc { void f(String r) { if (OriginKeys.UAA.equals(r)) {} } }\n",
    )
    assert (
        classify(
            "java",
            _diag("compiler.err.doesnt.exist", "OriginKeys"),
            unimported_with_external_wildcard,
        )
        == "violation"
    )
    assert (
        classify(
            "java",
            _diag("compiler.err.doesnt.exist", "ExtHelper"),
            unimported_with_external_wildcard,
        )
        == "external"
    )


@needs_javac
def test_javac_catches_deleted_import_used_in_chained_access(tmp_path):
    root = tmp_path / "repo"
    origin_keys = 'package org.c;\npublic class OriginKeys {\n  public static final String UAA = "uaa";\n}\n'
    base = (
        "package org.u;\n"
        "import org.c.OriginKeys;\n"
        "public class Svc {\n"
        "  void f(String r) {\n"
        "    if (OriginKeys.UAA.equals(r)) {}\n"
        "  }\n"
        "}\n"
    )
    updated = (
        "package org.u;\n"
        "public class Svc {\n"
        "  void f(String r) {\n"
        "    if (OriginKeys.UAA.equals(r)) {}\n"
        "  }\n"
        "}\n"
    )
    upstream = _two_commit_repo(
        root,
        {
            "src/main/java/org/c/OriginKeys.java": origin_keys,
            "src/main/java/org/u/Svc.java": base,
        },
        {},
    )
    check = ExistenceCheck(root, upstream)
    violations = check.violations("src/main/java/org/u/Svc.java", base, updated)
    assert [(kind, line) for kind, line, _ in violations] == [("missing_module", 4)]


@needs_javac
def test_javac_catches_duplicate_method_definition_and_allows_overload(tmp_path):
    root = tmp_path / "repo"
    base = (
        "package org.u;\n"
        "public class Util {\n"
        "  public static boolean same(String a) { return a == null; }\n"
        "}\n"
    )
    duplicated = (
        "package org.u;\n"
        "public class Util {\n"
        "  public static boolean same(String a) { return a == null; }\n"
        "  public static boolean same(String a) { return a != null; }\n"
        "}\n"
    )
    overloaded = (
        "package org.u;\n"
        "public class Util {\n"
        "  public static boolean same(String a) { return a == null; }\n"
        "  public static boolean same(String a, String b) { return a.equals(b); }\n"
        "}\n"
    )
    upstream = _two_commit_repo(
        root,
        {"src/main/java/org/u/Util.java": base},
        {},
    )
    check = ExistenceCheck(root, upstream)

    assert check.violations("src/main/java/org/u/Util.java", base, overloaded) == []
    violations = check.violations("src/main/java/org/u/Util.java", base, duplicated)
    assert [(kind, line) for kind, line, _ in violations] == [
        ("duplicate_definition", 4)
    ]


class TestCheckerCrashDegradation:
    """A frontend crash on one file is recorded as unchecked, not fatal."""

    def test_crash_records_unchecked_and_skips(self, tmp_path, monkeypatch):
        check = ExistenceCheck(tmp_path)
        monkeypatch.setattr(
            "backops.core.execution.existence.check.existence_backend_for_path",
            lambda path, **_kw: "python",
        )

        def crash(*args, **kwargs):
            raise CheckerCrashError("python2 checker failed (1): NameError")

        monkeypatch.setattr(check, "_run_frontend", crash)
        monkeypatch.setattr(check, "_fix_major", lambda rel, content, tool: True)
        violations = check.violations("a.py", "x = 1\n", "x = 2\n")
        assert violations == []
        assert "a.py" in check.unchecked_files()

    def test_unavailable_checker_still_raises(self, tmp_path, monkeypatch):
        check = ExistenceCheck(tmp_path)
        monkeypatch.setattr(
            "backops.core.execution.existence.check.existence_backend_for_path",
            lambda path, **_kw: "python",
        )

        def unavailable(*args, **kwargs):
            raise CheckerError("python2 interpreter unavailable")

        monkeypatch.setattr(check, "_run_frontend", unavailable)
        monkeypatch.setattr(check, "_fix_major", lambda rel, content, tool: True)
        with pytest.raises(CheckerError):
            check.violations("a.py", "x = 1\n", "x = 2\n")
        assert "a.py" not in check.unchecked_files()


def test_python2_checker_syntax_error_branch():
    """The SyntaxError branch must still emit valid JSON with empty imports.

    Regression for the script bug where ``imports`` was only bound inside the
    successful-parse branch (NameError on the json.dump line).
    """
    tool = resolve_python2_tool()
    if tool is None:
        pytest.skip("no python2 interpreter available")
    py3_only = 'print("x", file=sys.stderr)\n'
    proc = subprocess.run(
        [str(tool), "-E", "-s", "-c", backends._CHECK_PY2],
        input=json.dumps({"source": py3_only, "path": "t.py"}),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["diags"], "expected the SyntaxError diagnostic"
    assert payload["diags"][0]["code"] == "SyntaxError"
    assert payload["imports"] == []
