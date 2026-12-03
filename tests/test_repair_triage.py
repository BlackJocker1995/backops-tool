"""Tests for deterministic locate-failure guidance and the insert dead-end guard.

- triage: ``context_repoint`` when the payload is positionable in the target,
  ``payload_rewrite`` when it is absent; candidate regions are never empty
  (file boundaries fill in); the prompt section only appears for
  location-class failures.
- edit guard: an insert left with no context on either side is refused at edit
  time — it can never resolve.
"""

from __future__ import annotations

from backops.core.execution.executor import Executor
from backops.core.models import (
    FailureReason,
    TextLevel,
    make_operator,
)
from backops.core.operator_adapter.prompts import build_group_repair_user_prompt
from backops.core.operator_adapter.session import OperatorEditSession
from backops.core.operator_adapter.triage import (
    candidate_regions,
    classify_locate_failure,
    render_locate_guidance,
)

TARGET = (
    "class Service(object):\n"
    "    def run(self):\n"
    "        return 1\n"
    "\n"
    "    def clean_username(self, username):\n"
    "        return username\n"
)


def _replace(old: str, new: str):
    return make_operator(
        "replace",
        file_path="mod.py",
        text=TextLevel(old_code=old, new_code=new),
    )


def _insert(new: str, pre: str = "", post: str = "", anchor=None):
    return make_operator(
        "insert",
        file_path="mod.py",
        text=TextLevel(new_code=new, pre_context=pre, post_context=post),
        anchor=anchor,
    )


class TestClassify:
    def test_present_payload_is_context_repoint(self):
        op = _replace("        return 1", "        return 2")
        assert classify_locate_failure(op, TARGET) == "context_repoint"

    def test_absent_payload_is_payload_rewrite(self):
        op = _replace("        return 99", "        return 2")
        assert classify_locate_failure(op, TARGET) == "payload_rewrite"

    def test_insert_with_matching_side_is_context_repoint(self):
        op = _insert("        pass", pre="    def run(self):")
        assert classify_locate_failure(op, TARGET) == "context_repoint"

    def test_insert_without_any_region_is_payload_rewrite(self):
        op = _insert("        pass", pre="    def gone(self):")
        assert classify_locate_failure(op, TARGET) == "payload_rewrite"

    def test_lifecycle_operator_is_not_classified(self):
        created = make_operator(
            "create_file", file_path="mod.py", text=TextLevel(new_code="x = 1")
        )
        assert classify_locate_failure(created, TARGET) is None


class TestCandidateRegions:
    def test_regions_show_payload_occurrences(self):
        op = _replace("        return 1", "        return 2")
        regions = candidate_regions(op, TARGET)
        assert len(regions) == 1
        assert "return 1" in regions[0]
        assert "clean_username" in regions[0]  # surrounding window included

    def test_regions_are_never_empty_structural_fallback(self):
        op = _replace("        return 99", "        return 2")
        regions = candidate_regions(op, TARGET)
        assert any("FILE_EOF" in region for region in regions)
        assert any("FILE_TOP" in region for region in regions)

    def test_insert_regions_use_context_sides(self):
        op = _insert("        pass", post="    def clean_username(self, username):")
        regions = candidate_regions(op, TARGET)
        assert regions and "clean_username" in regions[0]


def _reason(kind: str) -> FailureReason:
    return FailureReason(reason_type=kind, detail="detail")


class TestGuidanceSection:
    def test_section_for_location_failure(self):
        op = _replace("        return 1", "        return 2")
        section = render_locate_guidance(
            [op], {str(op.stable_id): [_reason("context_not_found")]}, TARGET
        )
        assert "Locate Guidance" in section
        assert "context_repoint" in section
        assert "return 1" in section

    def test_no_section_without_location_reasons(self):
        op = _replace("        return 1", "        return 2")
        assert (
            render_locate_guidance(
                [op], {str(op.stable_id): [_reason("existence_violation")]}, TARGET
            )
            == ""
        )

    def test_prompt_includes_guidance(self):
        op = _replace("        return 1", "        return 2")
        prompt = build_group_repair_user_prompt(
            [op],
            TARGET,
            {str(op.stable_id): [_reason("context_not_found")]},
        )
        assert "## Locate Guidance" in prompt
        assert "context_repoint" in prompt

    def test_no_guidance_when_file_missing(self):
        op = _replace("        return 1", "        return 2")
        assert (
            render_locate_guidance(
                [op], {str(op.stable_id): [_reason("context_not_found")]}, None
            )
            == ""
        )


class TestInsertDeadEndGuard:
    def _session(self, operator, tmp_path):
        return OperatorEditSession(
            operators=[operator],
            file_content=TARGET,
            file_path="mod.py",
            executor=Executor(project_path=tmp_path),
        )

    def test_insert_with_no_side_and_no_anchor_refused(self, tmp_path):
        session = self._session(_insert("        pass"), tmp_path)
        outcome = session.apply_edit(0, {"new_code": "        other"})
        assert outcome.error is not None
        assert "can never resolve" in outcome.error
        assert not session.has_changes

    def test_insert_with_context_side_editable(self, tmp_path):
        session = self._session(
            _insert("        pass", post="    def clean_username(self, username):"),
            tmp_path,
        )
        assert session.apply_edit(0, {"new_code": "        other"}).error is None
