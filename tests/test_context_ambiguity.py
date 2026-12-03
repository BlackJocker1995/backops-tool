"""Context uniqueness and cross-operator overlap in group chain-apply.

Decision table pinned here:

- old_code containment disambiguates when only one two-sided candidate
  contains old_code;
- identical two-sided blocks abstain;
- single-sided contexts abstain in exact context matching;
- context lines themselves are never consumed, so adjacent operators may
  share a boundary line and one operator's region may bracket another's edit;
- insert dedup is a strict idempotent-replay guard: the payload must occur
  as a contiguous block AT the insertion point; two legitimate inserts of
  the same line at nearby context both land.
"""

from __future__ import annotations

from backops.core.execution.executor import Executor
from backops.core.models import TextLevel, make_operator


def op(op_type, *, old="", new="", pre="", post=""):
    return make_operator(
        op_type,
        file_path="mod.py",
        text=TextLevel(old_code=old, new_code=new, pre_context=pre, post_context=post),
    )


def test_ambiguous_two_sided_candidates_abstain_even_with_old_code():
    base = "def a():\n    x = 1\n    return 0\n    pass\n\ndef b():\n    x = 1\n    return 9\n    pass\n"
    result = Executor().check_operator(
        base,
        op(
            "replace",
            old="    return 9",
            new="    return 99",
            pre="    x = 1",
            post="    pass",
        ),
    )
    assert not result.ok
    assert "context_ambiguous" in [
        r.reason_type for rs in result.failures.values() for r in rs
    ]


def test_identical_blocks_abstain():
    base = "def a():\n    x = 1\n    return 1\n    pass\n\ndef b():\n    x = 1\n    return 1\n    pass\n"
    result = Executor().check_operator(
        base,
        op(
            "replace",
            old="    return 1",
            new="    return 111",
            pre="    x = 1",
            post="    pass",
        ),
    )
    assert not result.ok
    assert "context_ambiguous" in [
        r.reason_type for rs in result.failures.values() for r in rs
    ]


def test_single_sided_context_rejected():
    base = "def a():\n    return 1\n\n\ndef b():\n    return 2\n"
    result = Executor().check_operator(
        base, op("insert", new="    z = 1", pre="    return 1")
    )
    assert not result.ok
    assert "context_not_found" in [
        r.reason_type for rs in result.failures.values() for r in rs
    ]


def test_shared_boundary_line_not_consumed():
    base = "def a():\n    return 1\n\n\ndef b():\n    return 2\n"
    first = op(
        "replace",
        old="    return 1",
        new="    return 10",
        pre="def a():",
        post="def b():",
    )
    second = op("insert", new="    extra = 0", pre="def b():", post="    return 2")
    result = Executor().check_operator_group(base, [first, second])
    assert result.ok
    assert result.final_content.count("def b():") == 1
    assert "    return 10" in result.final_content
    assert "    extra = 0" in result.final_content


def test_region_bracketing_earlier_edit_still_resolves():
    base = "head\nMARK_A\nfoo()\nMARK_B\ntail\n"
    inner = op("replace", old="foo()", new="bar()", pre="MARK_A", post="MARK_B")
    outer = op(
        "replace",
        old="MARK_A\nbar()\nMARK_B",
        new="MARK_A\nbar()\nbaz()\nMARK_B",
        pre="head",
        post="tail",
    )
    result = Executor().check_operator_group(base, [inner, outer])
    assert result.ok
    assert result.final_content == "head\nMARK_A\nbar()\nbaz()\nMARK_B\ntail\n"


def test_duplicate_inserts_at_nearby_context_both_land():
    base = "def a():\n    pass\n    return 1\n\ndef b():\n    pass\n    return 2\n"
    first = op("insert", new="    check()", pre="def a():", post="    return 1")
    second = op("insert", new="    check()", pre="def b():", post="    return 2")
    result = Executor().check_operator_group(base, [first, second])
    assert result.ok
    assert result.noop_indices == []
    assert result.final_content.count("    check()") == 2


def test_replayed_insert_at_point_deduplicated():
    content = "import os\nimport sys\n\n\ndef f():\n    pass\n"
    result = Executor().check_operator(
        content, op("insert", new="import sys", pre="import os", post="def f():")
    )
    assert result.ok
    assert result.noop_indices == [0]
    assert result.final_content.count("import sys") == 1


def test_replayed_multiline_insert_with_internal_blanks_deduplicated():
    from backops.core.execution.executor import _payload_lines_present

    existing = (
        "class UaaUrlUtils {\n"
        "    public static String getRequestPath() {\n"
        '        return "";\n'
        "    }\n"
        "\n"
        "    public static boolean uriHasMatchingHost(String uri, String hostname) {\n"
        "        if (uri == null) {\n"
        "            return false;\n"
        "        }\n"
        "\n"
        "        try {\n"
        "            return hostname != null;\n"
        "        } catch (Exception e) {\n"
        "            return false;\n"
        "        }\n"
        "    }\n"
        "} // end UaaUrlUtils\n"
    )
    payload_no_blanks = (
        "    public static boolean uriHasMatchingHost(String uri, String hostname) {\n"
        "        if (uri == null) {\n"
        "            return false;\n"
        "        }\n"
        "        try {\n"
        "            return hostname != null;\n"
        "        } catch (Exception e) {\n"
        "            return false;\n"
        "        }\n"
        "    }"
    )

    # L1 replay: multi-line (>3 lines) with blank lines between pre and post.
    l1_result = Executor().check_operator(
        existing,
        make_operator(
            "insert",
            file_path="UaaUrlUtils.java",
            text=TextLevel(
                new_code=payload_no_blanks,
                pre_context='        return "";\n    }',
                post_context="} // end UaaUrlUtils",
            ),
        ),
    )
    assert l1_result.ok
    assert l1_result.noop_indices == [0]
    assert l1_result.final_content.count("uriHasMatchingHost") == 1

    # L3 anchor dedup: both when anchor sits before the existing method and right after it.
    before_method = existing.index("\n    public static boolean uriHasMatchingHost") + 1
    after_method = existing.rindex("} // end UaaUrlUtils")
    assert _payload_lines_present(existing, before_method, payload_no_blanks)
    assert _payload_lines_present(existing, after_method, payload_no_blanks)

    # Legitimate insert at a different site separated by a header still lands.
    other_site = "if (a) {\n    check();\n}\nif (b) {\n}\n"
    at_b_body = other_site.index("}\n", other_site.index("if (b)"))
    assert not _payload_lines_present(other_site, at_b_body, "    check();")
