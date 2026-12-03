"""Strict context-match locate behaviour: single-sided contexts and ambiguous regions abstain."""

from __future__ import annotations

from backops.core.execution.executor import Executor
from backops.core.models import TextLevel, make_operator


def op(op_type, *, old="", new="", pre="", post=""):
    return make_operator(
        op_type,
        file_path="mod.py",
        text=TextLevel(old_code=old, new_code=new, pre_context=pre, post_context=post),
    )


def check(content: str, operator):
    return Executor(project_path=None).check_operator(content, operator)


def locates(content: str, operator) -> bool:
    return not check(content, operator).failures


class TestSingleSidedContext:
    PRE_ONLY = "def f():\n    a = 1\n    b = 2\n    return a\n"

    def test_pre_only_replace_abstains(self):
        replace = op("replace", old="    return a", new="    return b", pre="    b = 2")
        assert not locates(self.PRE_ONLY, replace)

    def test_single_sided_insert_abstains(self):
        content = "import os\n\n\ndef f():\n    pass\n"
        insert = op("insert", new="import sys", pre="import os")
        assert not locates(content, insert)

    def test_two_sided_resolves(self):
        content = "pre\nold_line\npost\n"
        replace = op("replace", old="old_line", new="new_line", pre="pre", post="post")
        assert check(content, replace).final_content == "pre\nnew_line\npost\n"


class TestSeveralCandidates:
    REPEATED = "X\n    return 1\nY\n\nX\n    return 1\nY\n"
    REPLACE = op("replace", old="    return 1", new="    return 2", pre="X", post="Y")

    def test_two_regions_abstain(self):
        assert not locates(self.REPEATED, self.REPLACE)


class TestOneRegionStart:
    """``pre`` is unique and ``post`` repeats after it: two nested candidates."""

    CONTENT = "def f():\n    step()\n    return 1\n\n\ndef g():\n    return 1\n"
    INSERT = op("insert", new="    log()", pre="def f():", post="    return 1")
    REPLACE = op(
        "replace",
        old="    step()",
        new="    step(1)",
        pre="def f():",
        post="    return 1",
    )

    def test_one_pair_required(self):
        assert not locates(self.CONTENT, self.INSERT)
        assert not locates(self.CONTENT, self.REPLACE)


class TestCollapsedOldCode:
    CONTENT = "pre\n    result = compute(\n        value)\npost\n"
    REPLACE = op(
        "replace",
        old="    result = compute(value)",
        new="    result = compute(other)",
        pre="pre",
        post="post",
    )

    def test_rewrapped_old_code_resolves(self):
        assert locates(self.CONTENT, self.REPLACE)
