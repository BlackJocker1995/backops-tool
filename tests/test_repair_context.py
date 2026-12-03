"""Current-candidate submission and structured repair context."""

from __future__ import annotations

import subprocess
from pathlib import Path

from backops.core.operator_adapter.context_builder import (
    build_failure_context,
    classify_reason,
    extract_identifiers,
    supporting_diffs,
    symbol_locations,
)
from backops.core.operator_adapter.prompts import build_group_repair_user_prompt
from backops.core.operator_adapter.toolkit import OperatorAdapterToolkit
from backops.core.execution.existence.classify import EXISTENCE_CATEGORIES
from backops.core.execution.executor import Executor
from backops.core.models import FailureReason, TextLevel, make_operator

BASE = "import os\n\n\ndef a():\n    value = 1\n    return value\n"


def op(**overrides):
    payload = dict(
        op_type="replace",
        file_path="mod.py",
        text=TextLevel(
            old_code="    value = 1",
            new_code="    helper = 2",
            pre_context="def gone():",
            post_context="    return value",
        ),
    )
    payload.update(overrides)
    return make_operator(payload.pop("op_type"), **payload)


def _toolkit(tmp_path, operator):
    executor = Executor(project_path=tmp_path)
    return OperatorAdapterToolkit(
        operators=[operator],
        file_content=BASE,
        file_path="mod.py",
        executor=executor,
    )


class TestCurrentCandidate:
    def test_valid_edit_followed_by_bad_edit_has_no_historical_candidate(
        self, tmp_path
    ):
        toolkit = _toolkit(tmp_path, op())
        assert not toolkit.has_changes
        assert toolkit.submitted_operators is None
        assert toolkit.edit_operator(0, {"pre_context": "def a():"}).startswith("OK")
        assert "merged result parses" in toolkit.edit_operator(
            0, {"new_code": "helper = 3"}
        )
        assert toolkit.submitted_operators is None
        assert toolkit.edit_operator(0, {"old_code": "    value = 999"}).startswith(
            "OK"
        )
        assert toolkit.finish_task().startswith("APPLY FAILED")
        assert toolkit.submitted_operators is None
        assert toolkit.get_updated_operators()[0].text.old_code == "    value = 999"

    def test_unsubmitted_edits_are_only_current_diagnostic_context(self, tmp_path):
        toolkit = _toolkit(tmp_path, op())
        toolkit.edit_operator(0, {"pre_context": "def a():"})
        assert toolkit.has_changes
        assert toolkit.submitted_operators is None
        assert toolkit.get_updated_operators()[0].text.pre_context == "def a():"

    def test_submitted_candidate_cannot_be_changed_through_accessors(self, tmp_path):
        toolkit = _toolkit(tmp_path, op())
        toolkit.edit_operator(0, {"pre_context": "def a():"})
        assert toolkit.finish_task().startswith("GROUP OK")
        returned = toolkit.submitted_operators
        returned[0].text.old_code = "corrupt"
        assert toolkit.submitted_operators[0].text.old_code == "    value = 1"
        assert toolkit.edit_operator(0, {"new_code": "helper = 5"}).startswith("ERROR")


def _reason(reason_type, detail="", items=()):
    return FailureReason(reason_type=reason_type, detail=detail, items=list(items))


class TestClassification:
    def test_missing_module_category_maps_to_include(self):
        reason = _reason(
            "existence_violation",
            items=[{"kind": "missing_module", "line": 1, "text": "no module"}],
        )
        assert classify_reason(reason) == "MissingInclude"

    def test_call_mismatch_category_maps_to_type(self):
        reason = _reason(
            "existence_violation",
            items=[{"kind": "call_mismatch", "line": 3, "text": "arity"}],
        )
        assert classify_reason(reason) == "IncompatibleType"

    def test_plain_missing_name_maps_to_symbol(self):
        reason = _reason(
            "existence_violation",
            items=[{"kind": "no_member", "line": 2, "text": "attr"}],
        )
        assert classify_reason(reason) == "MissingSymbol"

    def test_context_reason_is_other(self):
        assert classify_reason(_reason("context_not_found", "nope")) == "Other"

    def test_every_check_category_lands_in_a_repair_bucket(self):
        # "kind" in a violation item is always a category() label, so the
        # mapping must cover the check's whole vocabulary.
        for kind in EXISTENCE_CATEGORIES:
            reason = _reason(
                "existence_violation",
                items=[{"kind": kind, "line": 1, "text": str(kind)}],
            )
            assert classify_reason(reason) in (
                "MissingSymbol",
                "MissingInclude",
                "IncompatibleType",
                "UnusedBinding",
            ), kind

    def test_identifier_extraction_skips_noise(self):
        reasons = [
            _reason(
                "existence_violation",
                "Cannot access attribute 'fresh' for class",
                items=[],
            )
        ]
        assert "fresh" in extract_identifiers(reasons)
        assert "access" not in extract_identifiers(reasons)


class TestSupportingDiffs:
    def _repo(self, tmp_path: Path) -> Path:
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "pkg").mkdir()
        (repo / "pkg" / "mod.py").write_text("def old_api():\n    return 1\n")
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        subprocess.run(
            [
                "git",
                "-c",
                "user.email=t@t",
                "-c",
                "user.name=t",
                "commit",
                "-qm",
                "init",
            ],
            cwd=repo,
            check=True,
        )
        # An adaptation commit renaming the API.
        (repo / "pkg" / "mod.py").write_text("def new_api():\n    return 1\n")
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        subprocess.run(
            [
                "git",
                "-c",
                "user.email=t@t",
                "-c",
                "user.name=t",
                "commit",
                "-qm",
                "rename api",
            ],
            cwd=repo,
            check=True,
        )
        return repo

    def test_git_log_s_finds_adaptation_commit(self, tmp_path):
        repo = self._repo(tmp_path)
        diffs, _ = supporting_diffs(["new_api"], repo, "pkg/mod.py")
        assert "rename api" in diffs
        assert "+def new_api():" in diffs

    def test_no_match_returns_empty(self, tmp_path):
        repo = self._repo(tmp_path)
        assert supporting_diffs(["unrelated_symbol"], repo, "pkg/mod.py") == ("", set())

    def test_missing_project_path_returns_empty(self):
        assert supporting_diffs(["x"], None, "pkg/mod.py") == ("", set())


class TestSymbolLocations:
    def _repo(self, tmp_path: Path) -> Path:
        repo = tmp_path / "repo2"
        repo.mkdir()
        (repo / "pkg").mkdir()
        (repo / "other").mkdir()
        # The file under repair only *uses* the symbol.
        (repo / "pkg" / "mod.py").write_text(
            "from other.deep import load_backend\n\n"
            "def run():\n    return load_backend('x')\n"
        )
        # The definition lives in another directory.
        (repo / "other" / "deep.py").write_text(
            "def load_backend(path):\n    return _get(path)\n\nload_backend('module')\n"
        )
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        subprocess.run(
            [
                "git",
                "-c",
                "user.email=t@t",
                "-c",
                "user.name=t",
                "commit",
                "-qm",
                "init",
            ],
            cwd=repo,
            check=True,
        )
        return repo

    def test_definition_ranked_first_and_own_file_excluded(self, tmp_path):
        repo = self._repo(tmp_path)
        text = symbol_locations(["load_backend"], repo, "pkg/mod.py")
        assert "``load_backend``" in text
        first_hit = next(
            line for line in text.splitlines() if line.startswith("other/")
        )
        assert "def load_backend" in first_hit
        # The file under repair never appears — the agent already has it.
        assert "pkg/mod.py:" not in text

    def test_untracked_created_file_is_visible(self, tmp_path):
        repo = self._repo(tmp_path)
        (repo / "newdir").mkdir()
        (repo / "newdir" / "made.py").write_text("def fresh_symbol():\n    pass\n")
        text = symbol_locations(["fresh_symbol"], repo, "pkg/mod.py")
        assert "newdir/made.py:1" in text
        assert "def fresh_symbol" in text

    def test_unknown_identifier_omitted(self, tmp_path):
        repo = self._repo(tmp_path)
        assert symbol_locations(["unrelated_symbol"], repo, "pkg/mod.py") == ""

    def test_common_word_dropped(self, tmp_path):
        repo = self._repo(tmp_path)
        # Flood the tree with a common word past _GREP_MAX_RAW_LINES.
        for i in range(120):
            (repo / "other" / f"flood_{i}.py").write_text(
                f"def flood{i}():\n    value = replace({i})\n"
            )
        assert symbol_locations(["replace"], repo, "pkg/mod.py") == ""

    def test_missing_project_path_returns_empty(self):
        assert symbol_locations(["x"], None, "pkg/mod.py") == ""


class TestContextWithLocations:
    def _repo(self, tmp_path: Path) -> Path:
        repo = tmp_path / "repo3"
        repo.mkdir()
        (repo / "pkg").mkdir()
        (repo / "svc").mkdir()
        (repo / "pkg" / "mod.py").write_text("def a():\n    return 1\n")
        (repo / "svc" / "impl.py").write_text("def orphan_api():\n    return 2\n")
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        subprocess.run(
            [
                "git",
                "-c",
                "user.email=t@t",
                "-c",
                "user.name=t",
                "commit",
                "-qm",
                "init",
            ],
            cwd=repo,
            check=True,
        )
        # An in-directory adaptation commit: covers `renamed_api` for pkg/mod.py.
        (repo / "pkg" / "mod.py").write_text("def renamed_api():\n    return 3\n")
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        subprocess.run(
            [
                "git",
                "-c",
                "user.email=t@t",
                "-c",
                "user.name=t",
                "commit",
                "-qm",
                "rename api",
            ],
            cwd=repo,
            check=True,
        )
        return repo

    def _reasons(self, *names: str):
        return {
            "op-1": [
                _reason(
                    "existence_violation",
                    f"Cannot access '{name}'",
                    items=[
                        {
                            "kind": "reportAttributeAccessIssue",
                            "line": 2,
                            "text": name,
                        }
                    ],
                )
                for name in names
            ]
        }

    def test_uncovered_identifier_gets_grep_hits(self, tmp_path):
        repo = self._repo(tmp_path)
        context = build_failure_context(self._reasons("orphan_api"), repo, "pkg/mod.py")
        # `orphan_api` was never touched under pkg/ -> no supporting diff, but
        # the cross-directory grep surfaces its definition.
        assert "Symbol locations" in context
        assert "svc/impl.py:1: def orphan_api()" in context
        assert (
            "No relevant history excerpt or current search hit was retrieved"
            not in context
        )

    def test_covered_identifier_skips_grep(self, tmp_path):
        repo = self._repo(tmp_path)
        context = build_failure_context(
            self._reasons("renamed_api"), repo, "pkg/mod.py"
        )
        assert "Supporting diffs" in context
        assert "rename api" in context
        assert "Symbol locations" not in context


class TestPromptIntegration:
    def test_prompt_carries_category_and_context_section(self):
        reasons = {
            "op-1": [
                _reason(
                    "existence_violation",
                    "Cannot access 'fresh'",
                    items=[
                        {
                            "kind": "reportAttributeAccessIssue",
                            "line": 2,
                            "text": "fresh",
                        }
                    ],
                )
            ]
        }
        operator = op()
        prompt = build_group_repair_user_prompt(
            [operator],
            BASE,
            reasons,
            failure_context=build_failure_context(reasons, None, "mod.py"),
            reason_category=classify_reason,
        )
        assert "[MissingSymbol | existence_violation]" in prompt
        assert "## Failure Context (classified)" in prompt
        assert "``fresh``" in prompt
        assert (
            "No relevant history excerpt or current search hit was retrieved" in prompt
        )
