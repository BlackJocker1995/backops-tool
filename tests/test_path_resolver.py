"""Filename matching, TS-to-JS matching, and shared-definition retrieval."""

import subprocess

import pytest

from backops.core.locator.path_resolver import (
    named_definitions,
    resolve_target_path,
    retrieve_candidates,
)
from backops.core.models import TextLevel, make_operator


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "r"
    r.mkdir()

    def git(*args):
        subprocess.run(["git", "-C", str(r), *args], check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "t@t")
    git("config", "user.name", "t")
    # Target commit: same-name file in another directory with different
    # definitions, plus a shared-definition file.
    (r / "store").mkdir()
    (r / "store" / "location.py").write_text("class Gamma:\n    pass\n")
    (r / "other").mkdir()
    (r / "other" / "helper.py").write_text("class Shared:\n    pass\n")
    git("add", ".")
    git("commit", "-qm", "target")
    target = subprocess.run(
        ["git", "-C", str(r), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    # Source commit (child): same-name files at different paths.
    (r / "src").mkdir()
    (r / "src" / "location.py").write_text("class Alpha:\n    pass\n")
    (r / "src" / "helper.py").write_text("class Shared:\n    pass\n")
    git("add", ".")
    git("commit", "-qm", "source")
    source = subprocess.run(
        ["git", "-C", str(r), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    return r, target, source


def test_same_name_without_shared_definitions_is_not_a_correspondence(repo):
    r, target, source = repo
    assert resolve_target_path(r, target, "src/helper.py", source_commit=source) == (
        "other/helper.py"
    )
    assert (
        resolve_target_path(r, target, "src/location.py", source_commit=source) is None
    )


def test_without_source_commit_the_exact_name_match_stands(repo):
    r, target, _source = repo
    assert resolve_target_path(r, target, "src/location.py") == "store/location.py"


@pytest.fixture
def moved_repo(tmp_path):
    r = tmp_path / "m"
    r.mkdir()

    def git(*args):
        subprocess.run(["git", "-C", str(r), *args], check=True, capture_output=True)

    def commit(message):
        git("add", ".")
        git("commit", "-qm", message)
        return subprocess.run(
            ["git", "-C", str(r), "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()

    git("init", "-q")
    git("config", "user.email", "t@t")
    git("config", "user.name", "t")
    return r, commit


def test_retrieval_includes_both_shared_definition_candidates(moved_repo):
    r, commit = moved_repo
    for name in ("one", "two"):
        (r / name).mkdir()
        (r / name / "mod.py").write_text("def alpha():\n    pass\n")
    target = commit("target")
    (r / "src").mkdir()
    (r / "src" / "old_mod.py").write_text("def alpha():\n    pass\n")
    source = commit("source")
    result = retrieve_candidates(r, target, "src/old_mod.py", source_ref=source)
    assert {candidate.path for candidate in result.candidates} == {
        "one/mod.py",
        "two/mod.py",
    }


def test_retrieval_excludes_import_only_text_hits(moved_repo):
    r, commit = moved_repo
    (r / "reexport.py").write_text("from elsewhere import alpha\n")
    target = commit("target")
    (r / "src").mkdir()
    (r / "src" / "old_mod.py").write_text("def alpha():\n    pass\n")
    source = commit("source")
    result = retrieve_candidates(r, target, "src/old_mod.py", source_ref=source)
    assert not result.candidates


def test_text_retrieval_counts_each_overlapping_context_line_per_file(moved_repo):
    r, commit = moved_repo
    # "xabcdefghij" holds both context lines at once; each line's file count
    # is the number of files containing it.
    (r / "one.cfg").write_text("xabcdefghij\n")
    (r / "two.cfg").write_text("bcdefghij\n")
    target = commit("target")
    (r / "src").mkdir()
    (r / "src" / "old.cfg").write_text("xabcdefgh\nbcdefghij\n")
    source = commit("source")
    result = retrieve_candidates(r, target, "src/old.cfg", source_ref=source)
    assert [candidate.path for candidate in result.candidates] == [
        "one.cfg",
        "two.cfg",
    ]
    # one.cfg: xabcdefgh (1 file) + bcdefghij (2 files); two.cfg: bcdefghij only.
    assert result.candidates[0].score == 1.5
    assert result.candidates[1].score == 0.5
    assert result.complete


def test_ts_to_js_path_invariance_and_relocation(moved_repo):
    r, commit = moved_repo
    # Target has same-path js for utils, and root index.js for relocated lib/index.ts
    (r / "src").mkdir()
    (r / "src" / "utils.js").write_text("function format() {}\n")
    (r / "index.js").write_text("function parse() {}\n")
    target = commit("target")

    # Source has TS versions
    (r / "src" / "utils.ts").write_text("export function format(): void {}\n")
    (r / "lib").mkdir()
    (r / "lib" / "index.ts").write_text("export function parse(): void {}\n")
    source = commit("source")

    assert resolve_target_path(r, target, "src/utils.ts", source_commit=source) == (
        "src/utils.js"
    )
    assert resolve_target_path(r, target, "lib/index.ts", source_commit=source) == (
        "index.js"
    )


def test_ts_to_js_relocated_without_shared_definitions_is_rejected(moved_repo):
    r, commit = moved_repo
    (r / "index.js").write_text("function unrelated() {}\n")
    target = commit("target")

    (r / "lib").mkdir()
    (r / "lib" / "index.ts").write_text("export function parse(): void {}\n")
    source = commit("source")

    assert resolve_target_path(r, target, "lib/index.ts", source_commit=source) is None


def test_resolve_target_path_direct_exact_match(repo):
    r, target, _ = repo
    assert resolve_target_path(r, target, "store/location.py") == "store/location.py"
    assert resolve_target_path(r, target, "nonexistent.py") is None


@pytest.mark.parametrize(
    "path,code,names",
    [
        (
            "Manager.java",
            "class Manager { String value; Logger log; void run() { helper(); } }",
            {"Manager", "run"},
        ),
        (
            "m.py",
            "from other import Thing\nclass Manager:\n    def run(self):\n        helper()\n",
            {"Manager", "run"},
        ),
        (
            "m.js",
            "import {Thing} from './other'; class Manager { run() { helper(); } }",
            {"Manager", "run"},
        ),
        (
            "m.ts",
            "interface Config { run(): void; }\nfunction execute(): void { helper(); }\n",
            {"Config", "run", "execute"},
        ),
        ("m.c", "int execute(void) { helper(); return 0; }\n", {"execute"}),
        (
            "types.c",
            "struct Item *item;\nint execute(void) { return 0; }\n",
            {"item", "execute"},
        ),
    ],
)
def test_locator_uses_actual_named_declarations_across_profiles(path, code, names):
    definitions, complete = named_definitions(code, path)
    assert complete
    assert {item.name for item in definitions} == names
    assert all(
        item.start_line >= 1 and item.end_line >= item.start_line
        for item in definitions
    )


def test_rank_before_ast_verification_handles_large_union_and_excludes_references(
    moved_repo,
):
    r, commit = moved_repo
    for index in range(30):
        (r / f"Noise{index}.java").write_text(
            f"class Noise{index} {{ String value; Logger logger; void common() {{ }} }}\n"
        )
    (r / "Legacy.java").write_text(
        "class Legacy {\n"
        "  Logger logger;\n"
        '  String getVelocityEngineMacrosTemplate() { createVelocityEngine(); return "old"; }\n'
        "}\n"
    )
    (r / "ReferenceOnly.java").write_text(
        "class ReferenceOnly { void caller() { getVelocityEngineMacrosTemplate(); } }\n"
    )
    target = commit("target")
    (r / "Modern.java").write_text(
        "class Modern {\n"
        "  String value; Logger logger;\n"
        '  String getVelocityEngineMacrosTemplate() { return "old"; }\n'
        "  void createVelocityEngine() { }\n"
        "  void common() { }\n"
        "}\n"
    )
    source = commit("source")
    op = make_operator(
        "replace",
        file_path="Modern.java",
        text=TextLevel(old_code='return "old";', new_code='return "new";'),
    )
    result = retrieve_candidates(
        r,
        target,
        "Modern.java",
        source_ref=source,
        operators=[op],
    )
    assert result.raw_candidate_count == 32
    assert result.shortlisted_count == 20
    assert result.status == "retrieval_incomplete"
    assert "candidate_parse_limit" in result.incomplete_reasons
    assert result.symbol_count == 4  # Modern and three methods, never String or Logger.
    winner = result.candidates[0]
    assert winner.path == "Legacy.java"
    assert {item.name for item in winner.matches} == {"getVelocityEngineMacrosTemplate"}
    assert any("return" in item.code for item in winner.evidence)
    assert all(item.path != "ReferenceOnly.java" for item in result.candidates)
    assert winner.score > result.candidates[1].score
    assert result.retrieval_seconds >= result.ast_seconds >= 0


def test_modified_definition_weight_prioritizes_patch_behavior(moved_repo):
    r, commit = moved_repo
    (r / "a_unmodified.py").write_text("def unrelated():\n    return 1\n")
    (r / "z_modified.py").write_text("def changed():\n    return 2\n")
    target = commit("target")
    (r / "source.py").write_text(
        "def unrelated():\n    return 1\n\ndef changed():\n    return 2\n"
    )
    source = commit("source")
    op = make_operator(
        "replace",
        file_path="source.py",
        text=TextLevel(old_code="    return 2", new_code="    return 3"),
    )
    result = retrieve_candidates(
        r,
        target,
        "source.py",
        source_ref=source,
        operators=[op],
    )
    assert result.complete
    assert [item.path for item in result.candidates] == [
        "z_modified.py",
        "a_unmodified.py",
    ]
    assert result.candidates[0].score == 2 * result.candidates[1].score
    assert result.source_evidence[0].start_line == 4


def test_symbol_limit_is_explicit_and_modified_definition_is_searched_first(moved_repo):
    r, commit = moved_repo
    (r / "target.py").write_text("def z_modified():\n    return 999\n")
    target = commit("target")
    (r / "source.py").write_text(
        "".join(f"def method_{index}():\n    return {index}\n" for index in range(30))
        + "def z_modified():\n    return 999\n"
    )
    source = commit("source")
    op = make_operator(
        "replace",
        file_path="source.py",
        text=TextLevel(old_code="    return 999", new_code="    return 1000"),
    )
    result = retrieve_candidates(
        r, target, "source.py", source_ref=source, operators=[op]
    )
    assert result.symbol_count == 31 and result.searched_symbol_count == 25
    assert "symbol_limit" in result.incomplete_reasons
    assert result.candidates[0].path == "target.py"


def test_parse_errors_are_unknown_not_complete_absence(moved_repo):
    r, commit = moved_repo
    (r / "target.py").write_text("def alpha():\n    return 1\n")
    target = commit("target")
    (r / "source.py").write_text("def alpha():\n    return 1\nif (\n")
    source = commit("source")
    result = retrieve_candidates(r, target, "source.py", source_ref=source)
    assert "source_parse_incomplete" in result.incomplete_reasons
    assert result.candidates[0].path == "target.py"


def test_evidence_includes_changed_behavior_inside_renamed_long_method(moved_repo):
    r, commit = moved_repo
    operation = "    renderer.render(template.getContent());"
    target_content = (
        "class Legacy {\n"
        "  // renderer.render(template.getContent()); documentation only\n"
        "  void initialize() {\n"
        "    new Listener() {\n"
        "      void onEvent() { cache.clear(); }\n"
        '      String getName() { return "legacy"; }\n'
        "    };\n"
        "  }\n"
        + "  // unrelated startup context\n" * 40
        + "  void getEngine() {\n"
        + "    cache.prepare();\n" * 40
        + operation
        + "\n  }\n}\n"
    )
    (r / "Legacy.java").write_text(target_content)
    target = commit("target with inlined behavior")
    (r / "Modern.java").write_text(
        "class Modern {\n"
        "  void initialize() { cache.clear(); }\n"
        "  void injectContent() {\n" + operation + "\n  }\n}\n"
    )
    source = commit("source with extracted behavior")
    op = make_operator(
        "replace",
        file_path="Modern.java",
        text=TextLevel(
            old_code=operation, new_code="    guard.validate();\n" + operation
        ),
    )
    result = retrieve_candidates(
        r, target, "Modern.java", source_ref=source, operators=[op]
    )
    candidate = next(item for item in result.candidates if item.path == "Legacy.java")
    operation_line = target_content.splitlines().index(operation) + 1
    assert any(
        block.start_line <= operation_line <= block.end_line
        for block in candidate.evidence
    )
    assert any(operation in block.code for block in result.source_evidence)
    # Nested declaration headers must not consume duplicate excerpt space.
    viewed = set()
    for block in candidate.evidence:
        covered = set(range(block.start_line, block.end_line + 1))
        assert not viewed & covered
        viewed.update(covered)
        assert block.code == "\n".join(
            target_content.splitlines()[block.start_line - 1 : block.end_line]
        )
    # Code added by the fix must not change which old implementation is shown.
    op.text.new_code = "    differentNewApi();"
    other = retrieve_candidates(
        r, target, "Modern.java", source_ref=source, operators=[op]
    )
    assert other.candidates[0].evidence == candidate.evidence


@pytest.mark.parametrize(
    "directory", ["tests", "test", "testing", "docs", "doc", "bench", "benchmark"]
)
def test_production_retrieval_excludes_nonproduction_carriers(moved_repo, directory):
    r, commit = moved_repo
    (r / directory).mkdir()
    (r / directory / "fixture.py").write_text("def feature():\n    return 1\n")
    target = commit("nonproduction target")
    (r / "source.py").write_text("def feature():\n    return 2\n")
    source = commit("production source")
    result = retrieve_candidates(r, target, "source.py", source_ref=source)
    assert not result.candidates


def test_test_source_retains_test_candidate_eligibility(moved_repo):
    r, commit = moved_repo
    (r / "tests").mkdir()
    (r / "tests/carrier.py").write_text("def verify_feature():\n    return 1\n")
    target = commit("target test")
    (r / "tests/source.py").write_text("def verify_feature():\n    return 2\n")
    source = commit("source test")
    result = retrieve_candidates(r, target, "tests/source.py", source_ref=source)
    assert [candidate.path for candidate in result.candidates] == ["tests/carrier.py"]


@pytest.mark.parametrize(
    "suffix,source_code,target_code,declared",
    [
        (
            ".js",
            "export const parse = x => normalize(x);",
            "export const parse = x => legacy(x);",
            "parse",
        ),
        (
            ".ts",
            "export const parse = (x: string) => normalize(x);",
            "export const parse = (x: string) => legacy(x);",
            "parse",
        ),
        (
            ".py",
            "capacity = configured_limit()\n",
            "capacity = default_limit()\n",
            "capacity",
        ),
        (".c", "int capacity = 64;\n", "int capacity = 32;\n", "capacity"),
    ],
)
def test_renamed_variable_bound_api_remains_retrievable(
    moved_repo,
    suffix,
    source_code,
    target_code,
    declared,
):
    r, commit = moved_repo
    target_path = f"legacy{suffix}"
    source_path = f"modern{suffix}"
    (r / target_path).write_text(target_code)
    target = commit("target declaration")
    (r / source_path).write_text(source_code)
    source = commit("source declaration")
    result = retrieve_candidates(r, target, source_path, source_ref=source)
    assert [candidate.path for candidate in result.candidates] == [target_path]
    assert declared in {match.name for match in result.candidates[0].matches}


@pytest.mark.parametrize(
    "path,code",
    [
        (
            "m.js",
            "import { outside } from './other'; function run() { const local = outside(); }",
        ),
        ("m.py", "from other import outside\ndef run():\n    local = outside()\n"),
        ("m.c", "int run(void) { int local = 1; return local; }\n"),
    ],
)
def test_variable_binding_retrieval_excludes_imports_and_function_locals(path, code):
    definitions, complete = named_definitions(code, path)
    assert complete
    assert {item.name for item in definitions} == {"run"}
