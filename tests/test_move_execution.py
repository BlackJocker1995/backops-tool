"""Move execution: both regions resolve on the base content, block lands at the destination indent."""

from __future__ import annotations

from backops.core.execution.span_matching import (
    resolve_exact_bounded_delete_span,
    resolve_exact_bounded_replace_span,
)
from backops.core.execution.executor import Executor
from backops.core.execution.match_normalization import destination_indent, indent_unit
from backops.core.models import TextLevel, make_operator


def move(path, block, *, pre, post, dest_pre, dest_post):
    return make_operator(
        "move",
        file_path=path,
        text=TextLevel(
            old_code=block, new_code=block, pre_context=pre, post_context=post
        ),
        dest_pre_context=dest_pre,
        dest_post_context=dest_post,
    )


def insert(path, new, *, pre, post=""):
    return make_operator(
        "insert",
        file_path=path,
        text=TextLevel(new_code=new, pre_context=pre, post_context=post),
    )


class FakeCheck:
    root = None

    def __init__(self, fn):
        self.fn = fn

    def supports(self, path):
        return True

    def violations(self, path, base, updated):
        return self.fn(updated)


PY_HANDLER = (
    "def handle(event):\n"
    "    if event.ready:\n"
    "        prepare(event)\n"
    "        audit(event)\n"
    "    dispatch(event)\n"
    "    return event\n"
)

PY_LISTS = 'BASE = [\n    "alpha",\n    "beta",\n]\n\nEXTRA = [\n]\n'

JAVA_SERVICE = (
    "class Service {\n"
    "    void start() {\n"
    "        init();\n"
    "        connect();\n"
    "    }\n"
    "\n"
    "    void stop() {\n"
    "        disconnect();\n"
    "    }\n"
    "}\n"
)

JAVA_POOL = (
    "class Pool {\n"
    "\tvoid close() {\n"
    "\t\tlock();\n"
    "\n"
    "\t\t// release every worker\n"
    "\t\tfor (Worker w : workers) {\n"
    "\t\t\tw.stop();\n"
    "\t\t}\n"
    "\n"
    "\t\tflush();\n"
    "\t\tunlock();\n"
    "\t}\n"
    "}\n"
)

POOL_LOOP = "\t\t// release every worker\n\t\tfor (Worker w : workers) {\n\t\t\tw.stop();\n\t\t}\n"

JS_ROUTES = (
    "app.use((req, res, next) => {\n"
    "});\n"
    "\n"
    'app.get("/", (req, res) => {\n'
    "  audit(req);\n"
    '  res.send("ok");\n'
    "});\n"
)


def connect_to_stop():
    return move(
        "Service.java",
        "        connect();",
        pre="init();",
        post="    }\n\n    void stop()",
        dest_pre="disconnect();",
        dest_post="    }\n}",
    )


class TestMoveApply:
    def test_python_block_follows_next_statement_indent(self):
        op = move(
            "handler.py",
            "        audit(event)",
            pre="prepare(event)",
            post="dispatch(event)",
            dest_pre="dispatch(event)",
            dest_post="return event",
        )

        result = Executor().check_operator(PY_HANDLER, op)

        assert result.ok, result.failures
        assert result.final_content == (
            "def handle(event):\n"
            "    if event.ready:\n"
            "        prepare(event)\n"
            "    dispatch(event)\n"
            "    audit(event)\n"
            "    return event\n"
        )
        assert result.added_ranges == [[(5, 5)]]

    def test_python_bracket_block_before_closing_line_opens_one_level(self):
        op = move(
            "lists.py",
            '    "beta",',
            pre='"alpha",',
            post="]\n\nEXTRA = [",
            dest_pre="EXTRA = [",
            dest_post="]",
        )

        result = Executor().check_operator(PY_LISTS, op)

        assert result.ok, result.failures
        assert (
            result.final_content
            == 'BASE = [\n    "alpha",\n]\n\nEXTRA = [\n    "beta",\n]\n'
        )

    def test_java_dest_after_origin_before_closing_brace_takes_previous_statement_indent(
        self,
    ):
        result = Executor().check_operator(JAVA_SERVICE, connect_to_stop())

        assert result.ok, result.failures
        assert result.final_content == (
            "class Service {\n"
            "    void start() {\n"
            "        init();\n"
            "    }\n"
            "\n"
            "    void stop() {\n"
            "        disconnect();\n"
            "        connect();\n"
            "    }\n"
            "}\n"
        )
        assert result.added_ranges == [[(8, 8)]]

    def test_java_empty_body_gets_one_level_below_its_opener(self):
        content = JAVA_SERVICE.replace("        disconnect();\n", "").replace(
            "stop()", "reset()"
        )
        op = move(
            "Service.java",
            "        connect();",
            pre="init();",
            post="    }\n\n    void reset()",
            dest_pre="void reset() {",
            dest_post="    }\n}",
        )

        result = Executor().check_operator(content, op)

        assert result.ok, result.failures
        assert "    void reset() {\n        connect();\n    }\n" in result.final_content
        assert "connect" not in result.final_content.split("void reset")[0]

    def test_js_dest_before_origin_inside_empty_callback(self):
        op = move(
            "routes.js",
            "  audit(req);",
            pre='app.get("/", (req, res) => {',
            post='res.send("ok");',
            dest_pre="app.use((req, res, next) => {",
            dest_post="});\n\napp.get",
        )

        result = Executor().check_operator(JS_ROUTES, op)

        assert result.ok, result.failures
        assert result.final_content == (
            "app.use((req, res, next) => {\n"
            "  audit(req);\n"
            "});\n"
            "\n"
            'app.get("/", (req, res) => {\n'
            '  res.send("ok");\n'
            "});\n"
        )
        assert result.added_ranges == [[(2, 2)]]

    def test_block_comment_travels_but_unmoved_blank_line_stays(self):
        op = move(
            "Pool.java",
            POOL_LOOP,
            pre="lock();",
            post="flush();",
            dest_pre="flush();",
            dest_post="unlock();",
        )

        result = Executor().check_operator(JAVA_POOL, op)

        assert result.ok, result.failures
        assert result.final_content == (
            "class Pool {\n"
            "\tvoid close() {\n"
            "\t\tlock();\n"
            "\n"
            "\n"
            "\t\tflush();\n"
            "\t\t// release every worker\n"
            "\t\tfor (Worker w : workers) {\n"
            "\t\t\tw.stop();\n"
            "\t\t}\n"
            "\t\tunlock();\n"
            "\t}\n"
            "}\n"
        )
        assert result.final_content.count("// release every worker") == 1
        assert result.added_ranges == [[(7, 10)]]

    def test_blank_line_moved_by_the_diff_travels_with_the_block(self):
        content = "def f():\n    a()\n    b()\n\n    c()\n    d()\n"
        op = move(
            "f.py",
            "    b()\n\n",
            pre="a()",
            post="c()",
            dest_pre="c()",
            dest_post="d()",
        )

        result = Executor().check_operator(content, op)

        assert result.ok, result.failures
        assert (
            result.final_content == "def f():\n    a()\n    c()\n    b()\n\n    d()\n"
        )

    def test_move_back_to_its_own_place_is_a_noop(self):
        op = move(
            "Service.java",
            "        connect();",
            pre="init();",
            post="    }\n\n    void stop()",
            dest_pre="connect();",
            dest_post="    }\n\n    void stop()",
        )

        result = Executor().check_operator(JAVA_SERVICE, op)

        assert result.ok
        assert result.noop_indices == [0]
        assert result.final_content == JAVA_SERVICE


class TestMoveFailures:
    def test_dest_inside_origin_is_rejected(self):
        op = move(
            "Pool.java",
            POOL_LOOP,
            pre="lock();",
            post="flush();",
            dest_pre="for (Worker w : workers) {",
            dest_post="w.stop();",
        )

        result = Executor().check_operator(JAVA_POOL, op)

        assert not result.ok
        reason = result.failures[0][0]
        assert reason.reason_type == "dest_inside_origin"
        assert "line 7" in reason.detail and "lines 5-8" in reason.detail
        assert "w.stop();" in reason.region_content

    def test_missing_dest_context_reports_dest_reason(self):
        op = move(
            "Pool.java",
            POOL_LOOP,
            pre="lock();",
            post="flush();",
            dest_pre="flushAll(pool);",
            dest_post="unlock();",
        )

        result = Executor().check_operator(JAVA_POOL, op)

        [reason] = result.failures[0]
        assert reason.reason_type == "dest_context_not_found"
        assert "missing=dest_pre" in reason.detail

    def test_unordered_dest_context_report_no_valid_pair(self):
        op = move(
            "Pool.java",
            POOL_LOOP,
            pre="lock();",
            post="flush();",
            dest_pre="unlock();",
            dest_post="flush();",
        )

        [reason] = Executor().check_operator(JAVA_POOL, op).failures[0]

        assert reason.reason_type == "dest_context_not_found"
        assert "no valid pair" in reason.detail

    def test_origin_failure_keeps_context_reasons(self):
        op = move(
            "Pool.java",
            POOL_LOOP,
            pre="acquire();",
            post="flush();",
            dest_pre="flush();",
            dest_post="unlock();",
        )

        reasons = Executor().check_operator(JAVA_POOL, op).failures[0]

        assert reasons[0].reason_type in {"context_not_found", "context_mismatch"}
        assert "missing=pre" in reasons[0].detail
        assert not any(r.reason_type.startswith("dest_") for r in reasons)

    def test_origin_block_drift_reports_old_code_reason(self):
        op = move(
            "Service.java",
            "        reconnect();",
            pre="init();",
            post="void stop() {",
            dest_pre="disconnect();",
            dest_post="}",
        )

        reasons = Executor().check_operator(JAVA_SERVICE, op).failures[0]

        assert reasons[0].reason_type in {"old_code_mismatch", "old_code_ast_mismatch"}

    def test_move_without_origin_post_context_fails(self):
        op = move(
            "Service.java",
            "        connect();",
            pre="init();",
            post="",
            dest_pre="disconnect();",
            dest_post="}",
        )

        result = Executor().check_operator(JAVA_SERVICE, op)

        [reason] = result.failures[0]
        assert reason.reason_type == "context_not_found"
        assert "post_context" in reason.detail


class TestMoveInGroups:
    def test_move_ranges_sit_at_destination_and_shift_with_later_ops(self):
        log_call = insert(
            "Service.java", "        log();", pre="void start() {", post="init();"
        )

        executor = Executor()
        before = executor.check_operator_group(
            JAVA_SERVICE, [log_call, connect_to_stop()]
        )
        after = executor.check_operator_group(
            JAVA_SERVICE, [connect_to_stop(), log_call]
        )

        assert before.final_content == after.final_content
        lines = before.final_content.splitlines()
        assert lines[2] == "        log();" and lines[8] == "        connect();"
        assert before.added_ranges == [[(3, 3)], [(9, 9)]]
        assert after.added_ranges == [[(9, 9)], [(3, 3)]]

    def test_violation_at_destination_is_attributed_to_the_move(self):
        def fn(updated):
            line = updated.splitlines().index("        connect();") + 1
            return [("undefined_name", line, '"connect" is not defined')]

        log_call = insert(
            "Service.java", "        log();", pre="void start() {", post="init();"
        )
        result = Executor(existence_check=FakeCheck(fn)).check_operator_group(
            JAVA_SERVICE, [log_call, connect_to_stop()]
        )

        assert not result.ok
        assert list(result.per_op_violations) == [1]


class TestDestinationIndent:
    def test_python_colon_opener_with_nothing_after(self):
        content = "class Config:\n"
        assert destination_indent(content, len(content), "config.py") == "    "

    def test_colon_is_not_an_opener_outside_python(self):
        content = "  label:\n"
        assert destination_indent(content, len(content), "a.js") == "  "

    def test_tab_indented_brace_block(self):
        content = "int f(void)\n{\n\tif (x) {\n\t}\n}\n"
        line_start = content.index("\t}")
        assert destination_indent(content, line_start, "f.java") == "\t\t"

    def test_closing_line_with_trailing_punctuation(self):
        content = "run(() => {\n  first();\n});\n"
        assert destination_indent(content, content.index("});"), "a.ts") == "  "

    def test_indent_unit_detection(self):
        assert indent_unit("a {\n  b {\n    c;\n  }\n}\n") == "  "
        assert indent_unit("a {\n\tb;\n}\n") == "\t"
        assert indent_unit("flat\n") == "    "


class TestBoundaryComments:
    CONTENT = (
        "function f() {\n  // edge comment\n  oldStmt();\n  keepMe();\n  return 0;\n}\n"
    )

    def _region(self):
        return self.CONTENT.index("\n") + 1, self.CONTENT.index("  keepMe();")

    def test_delete_span_absorbs_boundary_comment_that_old_code_contains(self):
        start, end = self._region()
        span = resolve_exact_bounded_delete_span(
            self.CONTENT,
            region_start=start,
            region_end=end,
            old_code="  // edge comment\n  oldStmt();\n",
            file_path="f.js",
        )

        assert span is not None
        assert self.CONTENT[span[0] : span[1]] == "  // edge comment\n  oldStmt();\n"

    def test_delete_span_keeps_a_comment_old_code_does_not_contain(self):
        start, end = self._region()
        span = resolve_exact_bounded_delete_span(
            self.CONTENT,
            region_start=start,
            region_end=end,
            old_code="  oldStmt();\n",
            file_path="f.js",
        )

        assert span is not None
        assert self.CONTENT[span[0] : span[1]] == "  oldStmt();\n"

    def test_python_delete_span_absorbs_boundary_comment_that_old_code_contains(self):
        content = "def f():\n    # edge comment\n    old_stmt()\n    keep_me()\n"
        start = content.index("\n") + 1
        span = resolve_exact_bounded_delete_span(
            content,
            region_start=start,
            region_end=content.index("    keep_me()"),
            old_code="    # edge comment\n    old_stmt()\n",
            file_path="f.py",
        )

        assert span is not None
        assert content[span[0] : span[1]] == "    # edge comment\n    old_stmt()\n"

    def test_replace_span_does_not_absorb_boundary_comment(self):
        start, end = self._region()
        span = resolve_exact_bounded_replace_span(
            self.CONTENT,
            region_start=start,
            region_end=end,
            old_code="  oldStmt();\n",
            file_path="f.js",
        )

        assert span is not None
        assert "edge comment" not in self.CONTENT[span[0] : span[1]]

    def test_move_already_satisfied_at_destination_is_deduplicated(self):
        from backops.core.execution.context_resolver import ContextResolver
        from backops.core.execution.applier import Applier
        from backops.core.models import TextLevel, make_operator

        content = "header\nmoved_stmt()\ndest_post\nmiddle\norigin_pre\norigin_post\n"
        op = make_operator(
            "move",
            file_path="test.py",
            text=TextLevel(
                pre_context="origin_pre\n",
                post_context="origin_post\n",
                old_code="moved_stmt()\n",
                new_code="moved_stmt()\n",
            ),
            dest_pre_context="header\n",
            dest_post_context="dest_post\n",
        )
        resolver = ContextResolver()
        applier = Applier(resolver)
        res = applier.resolve_move(content, op)
        assert res.deduplicated is True
        assert res.failure is None

    def test_move_preserves_shallower_lines_relative_to_first_line(self):
        content = (
            "def f():\n"
            "    if outer:\n"
            "        if inner:\n"
            "            keep_inner()\n"
            "            step_a()\n"
            "        else:\n"
            "            step_b()\n"
            "    if target:\n"
            "        marker()\n"
            "        keep_target()\n"
            "    return 0\n"
        )
        op = move(
            "mod.py",
            "            step_a()\n        else:\n            step_b()\n",
            pre="            keep_inner()",
            post="    if target:",
            dest_pre="        marker()",
            dest_post="        keep_target()",
        )

        result = Executor().check_operator(content, op)

        assert result.ok, result.failures
        assert result.final_content == (
            "def f():\n"
            "    if outer:\n"
            "        if inner:\n"
            "            keep_inner()\n"
            "    if target:\n"
            "        marker()\n"
            "        step_a()\n"
            "    else:\n"
            "        step_b()\n"
            "        keep_target()\n"
            "    return 0\n"
        )
