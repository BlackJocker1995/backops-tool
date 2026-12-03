"""Tests for the operator repair edit guards.

- coverage regression: an edited operator that becomes a no-op drops a
  file_list hunk and is refused; an unedited no-op stays the legitimate
  ``skipped_noop``.
"""

from __future__ import annotations

from backops.core.operator_adapter._utils import coverage_regressions
from backops.core.operator_adapter.toolkit import OperatorAdapterToolkit
from backops.core.execution.executor import Executor
from backops.core.operator_adapter.session import OperatorEditSession
from backops.core.models import TextLevel, make_operator

BASE = (
    "class Service(object):\n"
    "    def run(self):\n"
    "        return 1\n"
    "\n"
    "    def clean_username(self, username):\n"
    "        return username\n"
)


def op(**overrides):
    payload = dict(
        op_type="replace",
        file_path="mod.py",
        text=TextLevel(
            old_code="        return 1",
            new_code="        return 2",
            pre_context="def run(self):",
            post_context="    def clean_username",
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


class TestCoverageRegression:
    def test_edited_noop_is_regression(self):
        original = [op()]
        current = [
            op(
                text=TextLevel(
                    old_code="        return 1",
                    new_code="        return 1",  # == old: apply changes nothing
                    pre_context="def run(self):",
                    post_context="    def clean_username",
                )
            )
        ]
        assert coverage_regressions(original, current, [0]) != []

    def test_unedited_noop_is_legitimate(self):
        original = [op()]
        assert coverage_regressions(original, list(original), [0]) == []

    def test_submission_reports_regression(self, tmp_path):
        toolkit = _toolkit(tmp_path, op())
        # Edit the op into a vacuous replace (new == old).
        result = toolkit.edit_operator(0, {"new_code": "        return 1"})
        assert result.startswith("OK")
        verdict = toolkit.finish_task()
        assert "CoverageRegression" in verdict
        assert toolkit.has_changes
        assert toolkit.submitted_operators is None
        assert toolkit.terminal_output is None

    def test_healthy_group_unaffected(self, tmp_path):
        toolkit = _toolkit(tmp_path, op())
        assert toolkit.finish_task().startswith("GROUP OK")


class TestOperatorEditSession:
    def test_edit_session_tracks_changes_and_submission(self, tmp_path):
        session = OperatorEditSession(
            operators=[op()],
            file_content=BASE,
            file_path="mod.py",
            executor=Executor(project_path=tmp_path),
        )
        assert not session.has_changes
        assert session.submitted_operators is None

        outcome = session.apply_edit(0, {"new_code": "        return 9"})
        assert outcome.error is None
        assert not outcome.no_change
        assert session.has_changes
        assert session.get_updated_operators()[0].text.new_code == "        return 9"

        noop = session.apply_edit(0, {"new_code": "        return 9"})
        assert noop.no_change

        ordered, res = session.check_current_group()
        assert res.ok
        session.mark_submitted(ordered, res)
        submitted = session.submitted_operators
        assert submitted is not None
        assert submitted[0].text.new_code == "        return 9"
        assert session.accepted_result is res

    def test_edit_session_rejects_invalid_updates(self, tmp_path):
        session = OperatorEditSession(
            operators=[op()],
            file_content=BASE,
            file_path="mod.py",
            executor=Executor(project_path=tmp_path),
        )
        assert session.apply_edit(1, {"new_code": "x"}).error is not None
        assert session.apply_edit(0, {}).error is not None
        assert session.apply_edit(0, {"unknown": "x"}).error is not None
        assert session.apply_edit(0, {"new_code": "   "}).error is not None


class TestExecutionHelpers:
    def test_executor_check_syntax_statuses(self):
        executor = Executor()
        assert executor.check_syntax("mod.py", "x = 1\n", "x = 2\n") == ("ok", [])
        status, errors = executor.check_syntax("mod.py", "x = 1\n", "def broken(:\n")
        assert status == "error" and errors
        assert executor.check_syntax("mod.py", "def broken(:\n", "x = 1\n") == (
            "unparseable_base",
            [],
        )
        assert executor.check_syntax("README.txt", "a\n", "b\n") == ("unsupported", [])
