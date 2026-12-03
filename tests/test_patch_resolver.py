"""Tests for backops.core.patch_resolver.

Covers:
- is_test_file: ecosystem-specific test-file detection (positive + negative)
- is_non_source_file: ecosystem-agnostic docs/config blacklist (non-source drop)
- should_drop_file: combined test + non-source exclusion
- strip_commit_header: git show preamble removal
- filter_excluded_files: block removal of test + non-source files from a diff
- resolve_source_patch: commit-preferred + YAML-fallback paths (with a real
  git fixture)
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from backops.core.patch_resolver import (
    filter_excluded_files,
    is_non_source_file,
    is_test_file,
    resolve_source_patch,
    should_drop_file,
    strip_commit_header,
)


# ---------------------------------------------------------------------------
# is_test_file
# ---------------------------------------------------------------------------


class TestIsTestFile:
    """is_test_file per-ecosystem rules."""

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "path,expected",
        [
            ("test_views.py", True),
            ("django/tests/test_views.py", True),
            ("django/contrib/auth/tests/views.py", True),
            ("tests.py", True),
            ("django/views/debug.py", False),
            ("views.py", False),
        ],
    )
    def test_pypi(self, path, expected):
        assert is_test_file(path, "pypi") is expected

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "path,expected",
        [
            ("foo.spec.js", True),
            ("pkg/__tests__/main.js", True),
            ("__tests__/main.js", True),
            ("playground/fs-serve/root/vite.config-deny.js", True),
            ("playground/fs-serve/root/src/index.html", True),
            ("playground/fs-serve/root/src/deny/.deny", True),
            ("packages/vite/src/node/server/index.ts", False),
            ("lib/playground.ts", False),
            ("lib/index.js", False),
            ("lib/spec.ts", False),
        ],
    )
    def test_npm(self, path, expected):
        assert is_test_file(path, "npm") is expected

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "path,expected",
        [
            ("src/test/java/com/foo/BarTest.java", True),
            ("uaa/src/test/resources/foo.properties", True),
            ("test/org/apache/naming/TestNamingContext.java", True),
            ("src/main/java/com/foo/Bar.java", False),
            ("contest/rules.java", False),
        ],
    )
    def test_maven(self, path, expected):
        assert is_test_file(path, "maven") is expected

    @pytest.mark.unit
    def test_unknown_ecosystem_conservative(self):
        """Unknown ecosystem never classifies a file as test (no false drops)."""
        assert is_test_file("test_foo.py", "rust") is False
        assert is_test_file("foo.spec.js", "gem") is False


class TestBenchmarkRuleAlignment:
    """Extraction input filtering matches the benchmark test-file rule.

    The benchmark strips every file under a ``test``/``tests`` directory
    from a predicted patch; the extraction input must drop the same paths
    for any ecosystem value, so the two stages can never disagree.
    """

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "path",
        [
            "tests/foo.py",
            "test/path-reservations.js",
            "src/test/java/com/foo/BarTest.java",
            "pkg/tests/helper.ts",
            "django/contrib/auth/tests/models.py",
        ],
    )
    def test_test_directory_segments_always_drop(self, path):
        for ecosystem in ("pypi", "npm", "maven", ""):
            assert is_test_file(path, ecosystem) is True


# ---------------------------------------------------------------------------
# is_non_source_file
# ---------------------------------------------------------------------------


class TestIsNonSourceFile:
    """is_non_source_file via the ecosystem-agnostic docs/config blacklist."""

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "path,expected",
        [
            ("django/views/debug.py", False),
            ("lib/index.js", False),
            ("src/main/java/com/foo/Bar.java", False),
            ("docs/releases/1.6.6.txt", True),
            ("docs/spelling_wordlist", True),
            ("README.md", True),
            ("setup.cfg", True),
            ("src/main/resources/application.properties", True),
            ("server/src/main/resources/login-ui.xml", False),
            ("pom.xml", True),
            ("module-a/pom.xml", True),
            ("CHANGES", True),
        ],
    )
    def test_blacklist_universal(self, path, expected):
        for ecosystem in ("pypi", "npm", "maven", "rust", "gem"):
            assert is_non_source_file(path, ecosystem) is expected, (
                f"{path} under {ecosystem}: expected {expected}"
            )


# ---------------------------------------------------------------------------
# should_drop_file
# ---------------------------------------------------------------------------


class TestShouldDropFile:
    """should_drop_file combines test-file and non-source-file logic."""

    @pytest.mark.unit
    def test_drops_test_file(self):
        assert should_drop_file("test_views.py", "pypi") is True

    @pytest.mark.unit
    def test_drops_non_source_file(self):
        assert should_drop_file("docs/releases/1.6.6.txt", "pypi") is True
        assert should_drop_file("docs/spelling_wordlist", "pypi") is True
        assert should_drop_file("README.md", "pypi") is True

    @pytest.mark.unit
    def test_keeps_source_file(self):
        assert should_drop_file("django/views/debug.py", "pypi") is False

    @pytest.mark.unit
    def test_keeps_cross_language_source(self):
        """Regression: a pypi project's non-.py source (admin JS/CSS) must NOT
        be dropped just because the ecosystem whitelist would exclude it."""
        assert (
            should_drop_file(
                "django/contrib/admin/static/admin/js/admin/RelatedObjectLookups.js",
                "pypi",
            )
            is False
        )
        assert (
            should_drop_file("django/contrib/admin/static/admin/css/base.css", "pypi")
            is False
        )


# ---------------------------------------------------------------------------
# strip_commit_header
# ---------------------------------------------------------------------------


class TestStripCommitHeader:
    @pytest.mark.unit
    def test_strips_commit_message_preamble(self):
        show_output = (
            "commit abc123\n"
            "Author: Dev <dev@example.com>\n"
            "Date:   Mon Jan 1\n"
            "\n"
            "    fix the bug\n"
            "\n"
            "diff --git a/mod.py b/mod.py\n"
            "index 111..222 100644\n"
            "--- a/mod.py\n"
            "+++ b/mod.py\n"
            "@@ -1,3 +1,3 @@\n"
            " def foo():\n"
            "-    return 1\n"
            "+    return 2\n"
        )
        result = strip_commit_header(show_output)
        assert result.startswith("diff --git a/mod.py")
        assert "Author" not in result
        assert "fix the bug" not in result

    @pytest.mark.unit
    def test_passthrough_when_already_diff(self):
        diff = "diff --git a/mod.py b/mod.py\n--- a/mod.py\n+++ b/mod.py\n"
        assert strip_commit_header(diff) == diff

    @pytest.mark.unit
    def test_passthrough_when_no_diff_header(self):
        """Non-diff input returned unchanged (no crash)."""
        assert strip_commit_header("just text\n") == "just text\n"


# ---------------------------------------------------------------------------
# filter_excluded_files
# ---------------------------------------------------------------------------

# A reusable source-file hunk and a test-file hunk.
_SRC_HUNK = (
    "diff --git a/views.py b/views.py\n"
    "index 111..222 100644\n"
    "--- a/views.py\n"
    "+++ b/views.py\n"
    "@@ -1,3 +1,3 @@\n"
    " def foo():\n"
    "-    return 1\n"
    "+    return 2\n"
)
_JS_HUNK = (
    # A pypi project's admin JS — must be KEPT (the regression this fixes).
    "diff --git a/django/contrib/admin/static/admin/js/admin/RelatedObjectLookups.js "
    "b/django/contrib/admin/static/admin/js/admin/RelatedObjectLookups.js\n"
    "index 111..222 100644\n"
    "--- a/django/contrib/admin/static/admin/js/admin/RelatedObjectLookups.js\n"
    "+++ b/django/contrib/admin/static/admin/js/admin/RelatedObjectLookups.js\n"
    "@@ -1,3 +1,3 @@\n"
    "     if (this.value === objId) {\n"
    "-        this.innerHTML = newRepr;\n"
    "+        this.textContent = newRepr;\n"
    "         this.value = newId;\n"
)
_TEST_HUNK = (
    "diff --git a/test_views.py b/test_views.py\n"
    "index 333..444 100644\n"
    "--- a/test_views.py\n"
    "+++ b/test_views.py\n"
    "@@ -1,3 +1,3 @@\n"
    " def test_foo():\n"
    "-    assert foo() == 1\n"
    "+    assert foo() == 2\n"
)
_DOC_HUNK = (
    "diff --git a/docs/releases/1.6.6.txt b/docs/releases/1.6.6.txt\n"
    "index 555..666 100644\n"
    "--- a/docs/releases/1.6.6.txt\n"
    "+++ b/docs/releases/1.6.6.txt\n"
    "@@ -1,3 +1,3 @@\n"
    " Django 1.6.6 release notes\n"
    "-==========================\n"
    "+==========================!\n"
)


class TestFilterExcludedFiles:
    @pytest.mark.unit
    def test_removes_test_file_keeps_source(self):
        diff = _SRC_HUNK + _TEST_HUNK
        filtered = filter_excluded_files(diff, "pypi")
        assert "views.py" in filtered
        assert "test_views.py" not in filtered

    @pytest.mark.unit
    def test_removes_non_source_files(self):
        """Docs/config blocks (.txt/.md/CHANGES) are dropped — universally."""
        diff = _SRC_HUNK + _DOC_HUNK
        filtered = filter_excluded_files(diff, "pypi")
        assert "views.py" in filtered
        assert "docs/releases/1.6.6.txt" not in filtered

    @pytest.mark.unit
    def test_removes_both_test_and_non_source(self):
        diff = _SRC_HUNK + _TEST_HUNK + _DOC_HUNK
        filtered = filter_excluded_files(diff, "pypi")
        assert "views.py" in filtered
        assert "test_views.py" not in filtered
        assert "docs/releases/1.6.6.txt" not in filtered

    @pytest.mark.unit
    def test_keeps_all_when_only_source_files(self):
        diff = _SRC_HUNK
        filtered = filter_excluded_files(diff, "pypi")
        assert filtered == diff

    @pytest.mark.unit
    def test_keeps_cross_language_source_for_pypi(self):
        """Regression: a pypi project's admin JS source is KEPT — the docs/
        config blacklist does not treat .js as non-source. Previously a
        per-ecosystem source-extension whitelist (pypi={.py}) dropped it."""
        diff = _SRC_HUNK + _JS_HUNK + _DOC_HUNK
        filtered = filter_excluded_files(diff, "pypi")
        assert "views.py" in filtered
        assert "RelatedObjectLookups.js" in filtered
        assert "docs/releases/1.6.6.txt" not in filtered

    @pytest.mark.unit
    def test_drops_docs_for_unknown_ecosystem(self):
        """The docs/config blacklist is ecosystem-agnostic: even for an
        ecosystem without configured test rules, docs are still dropped."""
        diff = _SRC_HUNK + _DOC_HUNK
        filtered = filter_excluded_files(diff, "rust")
        assert "views.py" in filtered
        assert "docs/releases/1.6.6.txt" not in filtered

    @pytest.mark.unit
    def test_block_without_path_header_is_kept(self):
        """Malformed block (no +++ b/ header) is kept rather than dropped."""
        diff = _SRC_HUNK + "diff --git a/odd b/odd\nindex 1..2\nno plus header here\n"
        filtered = filter_excluded_files(diff, "pypi")
        assert "odd" in filtered

    @pytest.mark.unit
    def test_drops_binary_non_source_without_plus_header(self):
        binary_jks = (
            "diff --git a/server.jks b/server.jks\n"
            "new file mode 100644\n"
            "index 0000000..1111111\n"
            "GIT binary patch\n"
            "literal 0\n"
        )
        filtered = filter_excluded_files(_SRC_HUNK + binary_jks, "maven")
        assert "views.py" in filtered
        assert "server.jks" not in filtered

    @pytest.mark.unit
    def test_filters_combined_diff_blocks_preserving_header(self):
        src_cc = (
            "diff --cc pkg/core.py\n"
            "index 1111111,2222222..3333333\n"
            "--- a/pkg/core.py\n"
            "+++ b/pkg/core.py\n"
            "@@@ -1,1 -1,1 +1,1 @@@\n"
            "- a = 1\n"
            "++a = 2\n"
        )
        test_cc = (
            "diff --cc pkg/tests/test_core.py\n"
            "index 1111111,2222222..3333333\n"
            "--- a/pkg/tests/test_core.py\n"
            "+++ b/pkg/tests/test_core.py\n"
            "@@@ -1,1 -1,1 +1,1 @@@\n"
            "- t = 1\n"
            "++t = 2\n"
        )
        combined_doc = (
            "diff --combined docs/notes.md\n"
            "index 1111111,2222222..3333333\n"
            "GIT binary patch\n"
            "literal 0\n"
        )
        filtered = filter_excluded_files(src_cc + test_cc + combined_doc, "pypi")
        assert filtered == src_cc


# ---------------------------------------------------------------------------
# resolve_source_patch — needs a real git repo fixture
# ---------------------------------------------------------------------------


def _init_git_repo(repo_path: Path) -> str:
    """Create a tiny repo with a base commit, return its SHA.

    Sets up: base mod.py -> commit 'base'.
    """
    subprocess.run(["git", "init", "-q"], cwd=repo_path, check=True)
    subprocess.run(["git", "config", "user.email", "t@t.t"], cwd=repo_path, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo_path, check=True)
    (repo_path / "mod.py").write_text("def foo():\n    return 1\n")
    subprocess.run(["git", "add", "-A"], cwd=repo_path, check=True)
    subprocess.run(["git", "commit", "-qm", "base"], cwd=repo_path, check=True)
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo_path, capture_output=True, text=True
    ).stdout.strip()


def _commit_upstream(repo_path: Path) -> str:
    """Add an upstream commit modifying mod.py, return its SHA."""
    (repo_path / "mod.py").write_text("def foo():\n    return 42\n")
    subprocess.run(
        ["git", "commit", "-aqm", "upstream: foo=42"], cwd=repo_path, check=True
    )
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo_path, capture_output=True, text=True
    ).stdout.strip()


class TestResolveSourcePatch:
    @pytest.mark.integration
    def test_prefers_commit_when_reachable(self, tmp_path):
        repo_path = tmp_path / "repo"
        repo_path.mkdir()
        _init_git_repo(repo_path)
        source_commit = _commit_upstream(repo_path)

        patch, label = resolve_source_patch(
            "diff --git a/FAKE b/FAKE\n",
            repo_path,
            source_commit=source_commit,
            ecosystem="pypi",
        )
        assert label == "commit"
        assert "diff --git a/mod.py" in patch
        assert "return 42" in patch
        # The YAML-embedded fake patch must not have been used.
        assert "FAKE" not in patch

    @pytest.mark.integration
    def test_clean_merge_source_resolves_against_its_first_parent(self, tmp_path):
        repo_path = tmp_path / "repo"
        repo_path.mkdir()
        _init_git_repo(repo_path)
        _commit_upstream(repo_path)

        def git(*args: str) -> str:
            return subprocess.run(
                ["git", *args],
                cwd=repo_path,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()

        git("checkout", "-qb", "side", "HEAD~1")
        (repo_path / "other.py").write_text("x = 1\n")
        git("add", "-A")
        git("commit", "-qm", "side: add other.py")
        git("checkout", "-q", "-")
        git("merge", "-q", "--no-ff", "-m", "merge side", "side")
        merge = git("rev-parse", "HEAD")
        # An automatic clean merge shows no plain diff and no --remerge-diff;
        # only the first-parent comparison describes what the merge brought in.
        assert git("show", "--format=", merge) == ""
        assert git("show", "--remerge-diff", "--format=", merge) == ""

        patch, label = resolve_source_patch(
            "diff --git a/FAKE b/FAKE\n",
            repo_path,
            source_commit=merge,
            ecosystem="pypi",
        )

        assert label == "commit"
        assert "diff --git a/other.py" in patch
        assert "diff --cc" not in patch
        assert "FAKE" not in patch

    @pytest.mark.integration
    def test_conflicted_merge_keeps_combined_diff_without_first_parent(self, tmp_path):
        """A merge with conflict resolution/manual edits must not silently
        expand into --first-parent (the whole merged branch)."""
        repo_path = tmp_path / "repo"
        repo_path.mkdir()
        _init_git_repo(repo_path)

        def git(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                ["git", *args],
                cwd=repo_path,
                check=check,
                capture_output=True,
                text=True,
            )

        git("checkout", "-qb", "side")
        (repo_path / "mod.py").write_text("def foo():\n    return 2\n")
        (repo_path / "side_only.py").write_text("x = 1\n")
        git("add", "-A")
        git("commit", "-qm", "side: edit mod.py and add side_only.py")

        git("checkout", "-q", "-")
        (repo_path / "mod.py").write_text("def foo():\n    return 3\n")
        git("commit", "-aqm", "main: edit mod.py")

        res = git("merge", "--no-ff", "side", check=False)
        assert res.returncode != 0
        (repo_path / "mod.py").write_text("def foo():\n    return 99\n")
        git("add", "mod.py")
        git("commit", "-qm", "merge side with conflict resolution")
        merge = git("rev-parse", "HEAD").stdout.strip()

        patch, label = resolve_source_patch(
            "diff --git a/FAKE b/FAKE\n",
            repo_path,
            source_commit=merge,
            ecosystem="pypi",
        )

        assert label == "commit"
        assert "diff --cc mod.py" in patch
        assert "side_only.py" not in patch
        assert "FAKE" not in patch

    @pytest.mark.integration
    def test_ours_resolved_conflict_merge_does_not_expand_first_parent(self, tmp_path):
        """A conflicted merge resolved via --ours has empty plain ``git show``
        but non-empty ``--remerge-diff``; it must not silently expand --first-parent."""
        repo_path = tmp_path / "repo"
        repo_path.mkdir()
        _init_git_repo(repo_path)

        def git(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                ["git", *args],
                cwd=repo_path,
                check=check,
                capture_output=True,
                text=True,
            )

        git("checkout", "-qb", "side")
        (repo_path / "mod.py").write_text("def foo():\n    return 2\n")
        (repo_path / "side_only.py").write_text("x = 1\n")
        git("add", "-A")
        git("commit", "-qm", "side: conflict + side_only.py")

        git("checkout", "-q", "-")
        (repo_path / "mod.py").write_text("def foo():\n    return 3\n")
        git("commit", "-aqm", "main: conflict")

        res = git("merge", "--no-ff", "side", check=False)
        assert res.returncode != 0
        git("checkout", "--ours", "mod.py")
        git("add", "mod.py")
        git("commit", "-qm", "merge side choosing ours")
        merge = git("rev-parse", "HEAD").stdout.strip()

        patch, label = resolve_source_patch(
            "diff --git a/FAKE b/FAKE\n",
            repo_path,
            source_commit=merge,
            ecosystem="pypi",
        )

        assert "side_only.py" not in patch
        assert label == "yaml"

    @pytest.mark.integration
    def test_excluded_only_combined_diff_does_not_fall_back_to_yaml(self, tmp_path):
        """If a merge commit's combined diff only touched excluded files,
        never fall back to a stale YAML patch."""
        repo_path = tmp_path / "repo"
        repo_path.mkdir()
        _init_git_repo(repo_path)

        def git(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                ["git", *args],
                cwd=repo_path,
                check=check,
                capture_output=True,
                text=True,
            )

        (repo_path / "README.md").write_text("base\n")
        git("add", "README.md")
        git("commit", "-qm", "add readme")

        git("checkout", "-qb", "side")
        (repo_path / "README.md").write_text("side\n")
        git("commit", "-aqm", "side readme")

        git("checkout", "-q", "-")
        (repo_path / "README.md").write_text("main\n")
        git("commit", "-aqm", "main readme")

        res = git("merge", "--no-ff", "side", check=False)
        assert res.returncode != 0
        (repo_path / "README.md").write_text("resolved\n")
        git("add", "README.md")
        git("commit", "-qm", "merge readme")
        merge = git("rev-parse", "HEAD").stdout.strip()

        patch, label = resolve_source_patch(
            "diff --git a/FAKE b/FAKE\n",
            repo_path,
            source_commit=merge,
            ecosystem="pypi",
        )

        assert label == "commit"
        assert patch == ""

    @pytest.mark.integration
    def test_falls_back_to_yaml_when_commit_missing(self, tmp_path):
        repo_path = tmp_path / "repo"
        repo_path.mkdir()
        _init_git_repo(repo_path)

        embedded = (
            "diff --git a/mod.py b/mod.py\n--- a/mod.py\n+++ b/mod.py\n"
            "@@ -1,3 +1,3 @@\n def foo():\n-    return 1\n+    return 2\n"
        )
        patch, label = resolve_source_patch(
            embedded,
            repo_path,
            source_commit="0" * 40,
            ecosystem="pypi",
        )
        assert label == "yaml"
        assert "return 2" in patch

    @pytest.mark.integration
    def test_falls_back_when_source_commit_empty(self, tmp_path):
        repo_path = tmp_path / "repo"
        repo_path.mkdir()
        _init_git_repo(repo_path)

        embedded = "diff --git a/mod.py b/mod.py\n"
        patch, label = resolve_source_patch(
            embedded,
            repo_path,
            source_commit="",
            ecosystem="pypi",
        )
        assert label == "yaml"
        assert "diff --git a/mod.py" in patch

    @pytest.mark.integration
    def test_drops_test_files_from_commit_diff(self, tmp_path):
        """A commit touching both source and test files yields a patch
        containing only the source file."""
        repo_path = tmp_path / "repo"
        repo_path.mkdir()
        _init_git_repo(repo_path)
        # Upstream commit touches mod.py (source) + test_mod.py (test).
        (repo_path / "mod.py").write_text("def foo():\n    return 42\n")
        (repo_path / "test_mod.py").write_text("def test_foo():\n    assert True\n")
        subprocess.run(["git", "add", "-A"], cwd=repo_path, check=True)
        subprocess.run(
            ["git", "commit", "-qm", "upstream: src + test"], cwd=repo_path, check=True
        )
        source_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_path,
            capture_output=True,
            text=True,
        ).stdout.strip()

        patch, label = resolve_source_patch(
            "",
            repo_path,
            source_commit=source_commit,
            ecosystem="pypi",
        )
        assert label == "commit"
        assert "mod.py" in patch
        assert "test_mod.py" not in patch

    @pytest.mark.integration
    def test_falls_back_when_project_path_none(self):
        """No project_path -> cannot run git -> YAML fallback."""
        embedded = "diff --git a/mod.py b/mod.py\n"
        patch, label = resolve_source_patch(
            embedded,
            None,
            source_commit="abc123",
            ecosystem="pypi",
        )
        assert label == "yaml"
        assert "diff --git a/mod.py" in patch

    @pytest.mark.integration
    def test_keeps_test_files_when_ecosystem_empty(self, tmp_path):
        """Without a declared ecosystem, basename heuristics are not applied
        (a root-level ``test_mod.py`` is kept; test-directory files are still
        dropped by the shared segment rule)."""
        repo_path = tmp_path / "repo"
        repo_path.mkdir()
        _init_git_repo(repo_path)
        (repo_path / "mod.py").write_text("def foo():\n    return 42\n")
        (repo_path / "test_mod.py").write_text("def test_foo():\n    assert True\n")
        subprocess.run(["git", "add", "-A"], cwd=repo_path, check=True)
        subprocess.run(
            ["git", "commit", "-qm", "upstream: src + test"], cwd=repo_path, check=True
        )
        source_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_path,
            capture_output=True,
            text=True,
        ).stdout.strip()

        patch, label = resolve_source_patch(
            "",
            repo_path,
            source_commit=source_commit,
        )
        assert label == "commit"
        assert "mod.py" in patch
        assert "test_mod.py" in patch

    def test_context_lines_expands_git_show_context(self, tmp_path):
        repo_path = tmp_path / "repo"
        repo_path.mkdir()
        _init_git_repo(repo_path)
        before = [f"line_{i} = {i}" for i in range(25)]
        after = ["line_12 = 999" if ln == "line_12 = 12" else ln for ln in before]
        (repo_path / "mod.py").write_text("\n".join(before) + "\n")
        subprocess.run(["git", "add", "-A"], cwd=repo_path, check=True)
        subprocess.run(["git", "commit", "-qm", "base2"], cwd=repo_path, check=True)
        (repo_path / "mod.py").write_text("\n".join(after) + "\n")
        subprocess.run(["git", "commit", "-aqm", "edit"], cwd=repo_path, check=True)
        source_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_path,
            capture_output=True,
            text=True,
        ).stdout.strip()

        patch_default, _ = resolve_source_patch(
            "", repo_path, source_commit=source_commit, ecosystem="pypi"
        )
        patch_u8, label = resolve_source_patch(
            "",
            repo_path,
            source_commit=source_commit,
            ecosystem="pypi",
            context_lines=8,
        )
        assert label == "commit"
        assert "\n line_4 = 4\n" not in patch_default
        assert "\n line_4 = 4\n" in patch_u8
        assert "\n line_20 = 20\n" in patch_u8
        assert "\n line_3 = 3\n" not in patch_u8
        assert "\n line_21 = 21\n" not in patch_u8

    def test_negative_context_lines_rejected(self):
        with pytest.raises(ValueError, match="non-negative"):
            resolve_source_patch("", None, context_lines=-1)
