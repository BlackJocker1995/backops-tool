"""Language registry: single-place profiles, validated registration."""

from __future__ import annotations

import pytest

import backops.core.languages as languages
from backops.core.languages import (
    PROFILES,
    LanguageProfile,
    existence_backend_for_path,
    existence_backends,
    patch_postprocessors_for_paths,
    profile_for_path,
)
from backops.core.execution.definition_extraction import (
    ts_extract_definitions,
    ts_extract_defined_names,
)


def test_registry_profiles_and_families() -> None:
    assert sorted(PROFILES) == [
        "c",
        "c_linux",
        "java",
        "javascript",
        "python",
        "tsx",
        "typescript",
    ]
    assert PROFILES["tsx"].family == "typescript"
    assert PROFILES["tsx"].named_defs == PROFILES["typescript"].named_defs
    assert PROFILES["tsx"].parser_factory == "language_tsx"
    assert PROFILES["c_linux"].family == "c"
    assert PROFILES["c_linux"].named_defs == PROFILES["c"].named_defs
    assert PROFILES["c_linux"].scheme == "linux_kernel"
    assert PROFILES["c"].existence_backend is None
    assert PROFILES["c"].syntax_backend == "tree_sitter"
    assert PROFILES["c"].patch_postprocessor is None
    assert PROFILES["c_linux"].existence_backend == "c_linux_kernel"
    assert PROFILES["c_linux"].syntax_backend == "existence_backend"
    assert PROFILES["c_linux"].patch_postprocessor == "checkpatch"
    for name, profile in PROFILES.items():
        if name not in ("tsx", "c_linux"):
            assert profile.family == name


def test_profile_for_path(kernel_tree, tmp_path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    assert profile_for_path("pkg/mod.py").name == "python"
    assert profile_for_path("src/a.mts").name == "typescript"
    assert profile_for_path("src/a.tsx").name == "tsx"
    assert profile_for_path("src/a.cjs").name == "javascript"
    assert profile_for_path("src/A.java").name == "java"
    assert profile_for_path("src/a.c").name == "c"
    assert profile_for_path("include/a.h").name == "c"
    assert profile_for_path("src/a.c", ecosystem="c_linux").name == "c_linux"
    assert profile_for_path("src/a.c", project_path=kernel_tree).name == "c_linux"
    assert profile_for_path("include/a.h", project_path=kernel_tree).name == "c_linux"
    assert profile_for_path("src/a.c", project_path=plain).name == "c"
    assert "c_linux" in PROFILES
    assert "c_linux_kernel" not in PROFILES
    assert profile_for_path("src/a.go") is None


def test_existence_dispatch_follows_registry(kernel_tree, tmp_path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    assert existence_backends() == frozenset(
        {"python", "javascript", "java", "c_linux_kernel"}
    )
    assert existence_backend_for_path("a.py") == "python"
    assert existence_backend_for_path("a.ts") == "javascript"
    assert existence_backend_for_path("a.tsx") == "javascript"
    assert existence_backend_for_path("a.java") == "java"
    assert existence_backend_for_path("a.c") is None
    assert existence_backend_for_path("a.c", project_path=plain) is None
    assert existence_backend_for_path("a.c", ecosystem="c_linux") == "c_linux_kernel"
    assert (
        existence_backend_for_path("include/linux/a.h", project_path=kernel_tree)
        == "c_linux_kernel"
    )
    assert existence_backend_for_path("a.go") is None
    assert (
        patch_postprocessors_for_paths(["Makefile", "README.md"], ecosystem="c_linux")
        == ()
    )
    assert patch_postprocessors_for_paths(["Makefile", "a.c"], ecosystem="c_linux") == (
        "checkpatch",
    )
    assert patch_postprocessors_for_paths(["a.c"], project_path=kernel_tree) == (
        "checkpatch",
    )
    assert patch_postprocessors_for_paths(["a.c"], project_path=plain) == ()


def test_tsx_shares_typescript_extraction() -> None:
    code = "export function helper(): void {}\ninterface Opts { x: number }\n"
    names = ts_extract_definitions(code, "comp.tsx")
    assert ("comp", "helper") in names
    assert ("comp", "Opts") in names
    assert "helper" in ts_extract_defined_names(code, "comp.tsx")


def _profile(**overrides) -> LanguageProfile:
    base = dict(
        name="testlang",
        family="testlang",
        extensions=(".tl",),
        parser_module="tree_sitter_python",
        parser_factory="language",
        top_level_def_nodes=frozenset({"function_definition"}),
        named_defs={"function_definition": "name"},
        binding_sites={"parameters": ""},
        import_nodes=frozenset({"import_statement"}),
        local_scope_nodes=frozenset(),
        ref_leaf_types=frozenset({"identifier"}),
        signature_def_nodes=frozenset({"function_definition"}),
        keywords=frozenset({"let"}),
        existence_backend=None,
        comment_style="hash",
        block_opener_suffixes=frozenset(),
    )
    return LanguageProfile(**{**base, **overrides})


def test_registration_rejects_parser_without_tables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broken = _profile(signature_def_nodes=frozenset())
    monkeypatch.setattr(languages, "PROFILES", {"testlang": broken})
    with pytest.raises(ValueError, match="signature_def_nodes"):
        languages._validate_registry()


def test_registration_rejects_extension_conflict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conflicting = _profile(extensions=(".py",))
    monkeypatch.setattr(languages, "PROFILES", {**PROFILES, "testlang": conflicting})
    with pytest.raises(ValueError, match="claimed by both"):
        languages._validate_registry()


def test_registration_allows_parserless_declared_absence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A language with no parser is a legitimate declared absence: empty
    # extraction tables must NOT be rejected for it.
    parserless = _profile(
        parser_module=None,
        top_level_def_nodes=frozenset(),
        named_defs={},
        binding_sites={},
        import_nodes=frozenset(),
        ref_leaf_types=frozenset(),
        signature_def_nodes=frozenset(),
        keywords=frozenset(),
    )
    monkeypatch.setattr(languages, "PROFILES", {"testlang": parserless})
    languages._validate_registry()  # must not raise
