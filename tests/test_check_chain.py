"""Check chain ordering and differential syntax gating."""

from __future__ import annotations


from backops.core.execution.executor import Executor
from backops.core.execution.checks import (
    ExistenceCheckLayer,
    CheckChain,
    CheckContext,
    SyntaxCheck,
    build_check_chain,
)
from backops.core.execution.existence import ExistenceCheck
from backops.core.execution.existence import check as existence_check_module
from backops.core.models import TextLevel, make_operator

BASE = "import os\n\n\ndef a():\n    value = 1\n    return value\n\n\ndef b():\n    return 2\n"

BROKEN = "def a(:\n    pass\n"


def op(op_type="replace", *, old="", new="", pre="", post="", path="mod.py"):
    return make_operator(
        op_type,
        file_path=path,
        text=TextLevel(old_code=old, new_code=new, pre_context=pre, post_context=post),
    )


def ctx(base=BASE, updated=BASE, path="mod.py", **kwargs):
    return CheckContext(
        file_path=path, base_content=base, updated_content=updated, **kwargs
    )


class _Probe:
    """Check stub that records whether it ran."""

    name = "probe"

    def __init__(self, violations=None):
        self.ran = False
        self._violations = violations or []

    def supports(self, file_path):
        return True

    def violations(self, context):
        self.ran = True
        return list(self._violations)


class TestSyntaxGate:
    def test_kernel_tree_c_defers_to_clang_syntax_verdict(self, kernel_tree, tmp_path):
        plain = tmp_path / "plain"
        plain.mkdir()
        assert SyntaxCheck(root=kernel_tree).supports("net/sched/act_gate.c") is False
        assert SyntaxCheck(root=kernel_tree).supports("include/tc_gate.h") is False
        assert SyntaxCheck(root=plain).supports("net/sched/act_gate.c") is True
        assert SyntaxCheck().supports("net/sched/act_gate.c") is True
        assert SyntaxCheck(root=kernel_tree).supports("mod.py") is True

    def test_chain_passes_kernel_macro_content_through_clang_channel(
        self, kernel_tree, monkeypatch
    ):
        monkeypatch.setattr(existence_check_module, "run_backend", lambda *a: [])
        check = ExistenceCheck(kernel_tree)
        chain = build_check_chain(check)
        base = "struct params { int a; };\n"
        updated = "struct params { int a; };\nstruct params __rcu *param;\n"
        ctx = CheckContext(
            file_path="include/net/tc_act/tc_gate.h",
            base_content=base,
            updated_content=updated,
        )
        assert chain.violations(ctx) == []
        bare = CheckChain([SyntaxCheck()])
        assert bare.violations(ctx) != []

    def test_broken_update_on_valid_base_is_reported(self):
        violations = CheckChain([SyntaxCheck()]).violations(ctx(updated=BROKEN))
        assert violations and violations[0][0] == "syntax_error"

    def test_broken_base_preserves_error_mapping_and_catches_new_error(self):
        base = "def broken(:\n    pass\n"
        # Updated shifts pre-existing error to line 3, and adds a new broken function on line 5
        updated = "x = 1\ny = 2\ndef broken(:\n    pass\ndef new_broken(:\n    pass\n"
        violations = CheckChain([SyntaxCheck()]).violations(
            ctx(base=base, updated=updated)
        )
        assert len(violations) == 1
        assert violations[0][0] == "syntax_error"
        assert violations[0][1] == 5

    def test_try_without_handler_is_reported(self):
        code = "try:\n    pass\n"
        violations = CheckChain([SyntaxCheck()]).violations(ctx(updated=code))
        assert len(violations) == 1
        assert violations[0][0] == "syntax_error"
        assert "try statement has no except" in violations[0][2]

    def test_empty_python_block_is_reported(self):
        code = "def f():\n    # only comments\n"
        violations = CheckChain([SyntaxCheck()]).violations(ctx(updated=code))
        assert len(violations) == 1
        assert violations[0][0] == "syntax_error"
        assert "empty block has no executable statements" in violations[0][2]

    def test_unchanged_content_short_circuits_whole_chain(self):
        probe = _Probe([("x", 1, "should never run")])
        chain = CheckChain([probe])
        assert chain.violations(ctx()) == []
        assert probe.ran is False


class TestChainSemantics:
    def test_first_failing_check_hides_later_ones(self):
        probe = _Probe()
        chain = CheckChain([SyntaxCheck(), probe])
        violations = chain.violations(ctx(updated=BROKEN))
        assert violations[0][0] == "syntax_error"
        assert probe.ran is False

    def test_later_check_runs_when_earlier_passes(self):
        probe = _Probe([("missing_module", 3, "no such module")])
        chain = CheckChain([SyntaxCheck(), probe])
        violations = chain.violations(ctx(updated=BASE + "x = 2\n"))
        assert violations == [("missing_module", 3, "no such module")]
        assert probe.ran

    def test_supports_aggregates(self):
        probe = _Probe()
        probe.supports = lambda file_path: file_path.endswith(".py")
        chain = CheckChain([SyntaxCheck(), probe])
        assert chain.supports("mod.py") and not chain.supports("data.txt")


class TestExistenceLayer:
    def test_none_check_contributes_nothing(self):
        layer = ExistenceCheckLayer(None)
        assert not layer.supports("mod.py")
        assert layer.violations(ctx()) == []


class TestExecutorChainIntegration:
    def test_group_check_via_shared_chain(self):
        # value -> helper rename lands cleanly through the shared chain.
        operator = op(
            "replace",
            old="    value = 1",
            new="    helper = 2",
            pre="def a():",
            post="    return value",
        )
        executor = Executor(project_path=None, check_chain=build_check_chain(None))
        result = executor.check_operator_group(BASE, [operator])
        assert result.ok
        assert "helper = 2" in result.final_content
