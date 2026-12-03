"""Deterministic path resolution and cross-version file remapping.

Maps upstream patch file paths to their corresponding locations in the target
commit before falling back to the LLM locator session.
"""

from __future__ import annotations

import re
import subprocess
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter

from loguru import logger

from backops.core.execution.definition_extraction import (
    _has_ancestor,
    _iter_nodes,
    _pattern_names,
    _ts_parse,
    ts_extract_definitions,
)
from backops.core.git_blobs import read_blob
from backops.core.languages import profile_for_path
from backops.core.models import SemanticOperator

CODE_EXTENSIONS = frozenset(
    {
        ".py",
        ".js",
        ".ts",
        ".jsx",
        ".tsx",
        ".java",
        ".c",
        ".h",
        ".cpp",
        ".cc",
        ".cs",
        ".go",
        ".rb",
    }
)

_IGNORED_DIRS = frozenset(
    {"test", "tests", "testing", "bench", "benchmark", "docs", "doc"}
)

# Bounds apply after ranking, never to the unranked union of text hits.
_SYMBOL_GREP_LIMIT = 25
# Per-symbol greps name the union's files explicitly; beyond this many the
# pathspec matching (tree entries x paths) costs as much as the full-tree grep
# (Linux v6.6, *.c *.h, default threads: full tree 1.8 s; 5398 paths 0.45 s,
# 8454 paths 0.86 s; 17108 paths 1.5 s; 30000 paths 4.1 s).
_UNION_GREP_FILE_LIMIT = 16384
_CANDIDATE_PARSE_LIMIT = 20
_EVIDENCE_LIMIT = 4
_EVIDENCE_LINES = 16
_EVIDENCE_CHARS = 1800
log = logger.bind(component="Pipeline.Remap")


def _eligible_paths(paths: list[str], source_path: str) -> list[str]:
    """Do not relocate production code into test, benchmark or documentation files."""
    if any(part in {"test", "tests"} for part in source_path.lower().split("/")):
        return paths
    return [
        path
        for path in paths
        if not any(part in _IGNORED_DIRS for part in path.lower().split("/"))
    ]


@dataclass(frozen=True)
class Definition:
    name: str
    start_line: int
    end_line: int


@dataclass(frozen=True)
class Evidence:
    start_line: int
    end_line: int
    code: str


@dataclass
class Candidate:
    candidate_id: str
    path: str
    score: float
    matches: list[Definition]
    evidence: list[Evidence]
    evidence_truncated: bool
    content: str = field(repr=False)

    def summary(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "path": self.path,
            "score": self.score,
            "matching_definitions_or_text": [
                asdict(item) for item in self.matches[:_SYMBOL_GREP_LIMIT]
            ],
            "matching_range_count": len(self.matches),
            "matching_ranges_truncated": len(self.matches) > _SYMBOL_GREP_LIMIT,
            "evidence": [asdict(item) for item in self.evidence],
            "evidence_truncated": self.evidence_truncated,
            "line_count": len(self.content.splitlines()),
        }


@dataclass
class RetrievalResult:
    source_path: str
    source_ref: str | None
    target_commit: str
    source_content: str | None
    mode: str
    candidates: list[Candidate]
    source_evidence: list[Evidence]
    source_evidence_truncated: bool
    raw_candidate_count: int
    shortlisted_count: int
    symbol_count: int
    searched_symbol_count: int
    incomplete_reasons: list[str]
    retrieval_seconds: float
    ast_seconds: float

    @property
    def complete(self) -> bool:
        return not self.incomplete_reasons

    @property
    def status(self) -> str:
        if not self.complete:
            return "retrieval_incomplete"
        return "candidates" if self.candidates else "no_candidates"

    def summary(self) -> dict[str, object]:
        return {
            "source_path": self.source_path,
            "source_ref": self.source_ref,
            "target_commit": self.target_commit,
            "mode": self.mode,
            "status": self.status,
            "complete": self.complete,
            "incomplete_reasons": self.incomplete_reasons,
            "raw_candidate_count": self.raw_candidate_count,
            "shortlisted_count": self.shortlisted_count,
            "verified_candidate_count": len(self.candidates),
            "symbol_count": self.symbol_count,
            "searched_symbol_count": self.searched_symbol_count,
            "limits": {
                "symbols": _SYMBOL_GREP_LIMIT,
                "candidate_parses": _CANDIDATE_PARSE_LIMIT,
                "evidence_blocks": _EVIDENCE_LIMIT,
                "evidence_lines_per_block": _EVIDENCE_LINES,
                "evidence_chars_per_block": _EVIDENCE_CHARS,
            },
            "retrieval_seconds": self.retrieval_seconds,
            "ast_seconds": self.ast_seconds,
            "source_line_count": (
                len(self.source_content.splitlines())
                if self.source_content is not None
                else None
            ),
            "source_evidence": [asdict(item) for item in self.source_evidence],
            "source_evidence_truncated": self.source_evidence_truncated,
            "candidates": [item.summary() for item in self.candidates],
        }


def _top_level_names(src: str, path: str) -> set[str]:
    """Names of definitions directly below the file root."""
    return {name for _, name in ts_extract_definitions(src, path)}


def named_definitions(content: str, path: str) -> tuple[list[Definition], bool]:
    """Extract declared names/ranges, not field types, imports or call sites.

    Uses declaration fields and binding patterns without changing the broader
    shared ``defined_names`` semantics used by dependencies and routing.
    The boolean reports whether the parse is complete.
    """
    tree, profile = _ts_parse(content, path)
    if tree is None or profile is None:
        return [], False
    encoded = content.encode("utf-8")
    definitions = []
    for node in _iter_nodes(tree.root_node, profile.import_nodes):
        name_field = profile.named_defs.get(node.type)
        if name_field is None:
            if _has_ancestor(node, profile.local_scope_nodes):
                continue
            if profile.family == "python" and node.type == "assignment":
                name_field = "left"
            elif (
                profile.family in {"javascript", "typescript"}
                and node.type == "variable_declarator"
            ):
                name_field = "name"
            elif profile.family == "c" and node.type == "declaration":
                name_field = "declarator"
            else:
                continue
        if (
            node.type in {"struct_specifier", "enum_specifier", "union_specifier"}
            and node.child_by_field_name("body") is None
        ):
            # A tagged type use (struct Item *item) does not define Item.
            continue
        for name_node in node.children_by_field_name(name_field):
            for leaf in _pattern_names(name_node):
                definitions.append(
                    Definition(
                        encoded[leaf.start_byte : leaf.end_byte].decode("utf-8"),
                        node.start_point.row + 1,
                        node.end_point.row + (1 if node.end_point.column else 0),
                    )
                )
    return definitions, not tree.root_node.has_error


def _patch_windows(
    lines: list[str],
    operators: list[SemanticOperator],
    path: str,
) -> list[tuple[int, int]]:
    """Find bounded windows sharing old/context identifiers, even in renamed methods.

    These are reading priorities, not correspondence evidence by themselves.
    New-code identifiers are deliberately excluded: the target predates the fix.
    """

    def terms_by_line(text: str) -> list[set[str]]:
        result: list[set[str]] = [set() for _ in text.splitlines()]
        tree, profile = _ts_parse(text, path)
        if tree is None or profile is None:
            return [set(re.findall(r"[^\W\d]\w*", line)) for line in text.splitlines()]
        encoded = text.encode("utf-8")
        for node in _iter_nodes(tree.root_node):
            if node.type in profile.ref_leaf_types and node.start_point.row < len(
                result
            ):
                result[node.start_point.row].add(
                    encoded[node.start_byte : node.end_byte].decode("utf-8"),
                )
        return result

    queries: list[tuple[bool, set[str]]] = []
    for op in operators:
        old_terms = set().union(*terms_by_line(op.text.old_code))
        context_terms = set().union(
            *terms_by_line(
                "\n".join((op.text.pre_context, op.text.post_context)),
            )
        )
        if old_terms or context_terms:
            queries.append((bool(old_terms), old_terms or context_terms))
    if not queries:
        return []
    wanted = set().union(*(terms for _, terms in queries))
    line_terms = [tokens & wanted for tokens in terms_by_line("\n".join(lines))]
    frequencies = Counter(term for tokens in line_terms for term in tokens)
    windows = [
        (
            start,
            min(len(lines), start + _EVIDENCE_LINES),
            set().union(*line_terms[start : start + _EVIDENCE_LINES]),
        )
        for start in range(max(1, len(lines) - _EVIDENCE_LINES + 1))
    ]
    ranked = []
    for is_old_code, query in queries:
        weights = {term: 1.0 / frequencies[term] for term in query if frequencies[term]}
        if not weights:
            continue
        start, end, tokens = max(
            windows,
            key=lambda item: (
                sum(weights.get(term, 0.0) for term in sorted(item[2])),
                -item[0],
            ),
        )
        score = sum(weights.get(term, 0.0) for term in sorted(tokens)) / len(query)
        ranked.append((is_old_code, score, start, end))
    selected: list[tuple[int, int]] = []
    for _, _, start, end in sorted(
        ranked, key=lambda item: (-item[0], -item[1], item[2])
    ):
        if all(end < low or start + 1 > high for low, high in selected):
            selected.append((start + 1, end))
        if len(selected) == _EVIDENCE_LIMIT:
            break
    return selected


def _evidence(
    content: str,
    matches: list[Definition],
    operators: list[SemanticOperator],
    path: str,
) -> tuple[list[Evidence], bool]:
    lines = content.splitlines()
    evidence: list[Evidence] = []
    displayed: set[int] = set()
    windows = _patch_windows(lines, operators, path)
    windows.extend((match.start_line, match.end_line) for match in matches)
    for start, end in windows:
        if len(evidence) == _EVIDENCE_LIMIT:
            break
        # Skip already displayed lines instead of spending another excerpt on a
        # nested declaration or an overlapping parent method.
        while start <= end and start in displayed:
            start += 1
        end = min(end, start + _EVIDENCE_LINES - 1, len(lines))
        selected: list[str] = []
        size = 0
        for number in range(start, end + 1):
            line = lines[number - 1]
            if number in displayed or size + len(line) + 1 > _EVIDENCE_CHARS:
                break
            selected.append(line)
            size += len(line) + 1
        if selected:
            last = start + len(selected) - 1
            evidence.append(Evidence(start, last, "\n".join(selected)))
            displayed.update(range(start, last + 1))
    # Truncation describes the entire relevant range set, not just the four
    # chosen excerpts. Omitted method bodies still require supplementary reads.
    truncated = any(
        number not in displayed
        for start, end in windows
        for number in range(start, end + 1)
    )
    return evidence, truncated


def _modified_definitions(
    content: str, definitions: list[Definition], operators: list[SemanticOperator]
) -> set[str]:
    """Prefer the smallest enclosing declarations of pre-image edit/context hits."""
    preferred: set[str] = set()
    for op in operators:
        for fragment in (op.text.old_code, op.text.pre_context, op.text.post_context):
            if not fragment.strip():
                continue
            offset = 0
            while (index := content.find(fragment, offset)) >= 0:
                start = content.count("\n", 0, index) + 1
                end = start + fragment.rstrip("\n").count("\n")
                enclosing = [
                    item
                    for item in definitions
                    if item.start_line <= start and item.end_line >= end
                ]
                if enclosing:
                    width = min(item.end_line - item.start_line for item in enclosing)
                    preferred.update(
                        item.name
                        for item in enclosing
                        if item.end_line - item.start_line == width
                    )
                offset = index + len(fragment)
    return preferred


def _tree_grep(
    repo: Path,
    target_commit: str,
    symbols: list[str],
    word_boundaries: bool,
    pathspecs: list[str],
) -> tuple[set[str] | None, str | None]:
    """``git grep -l -z -F [-w] -e <symbol>...`` over *pathspecs* at *target_commit*.

    Returns the paths containing any of *symbols*, or the incomplete-retrieval
    reason (``grep_timeout`` / ``grep_failed``) when git grep cannot answer.
    """
    command = [
        "git",
        "-C",
        str(repo),
        "grep",
        "-l",
        "-z",
        "-F",
    ]
    if word_boundaries:
        command.append("-w")
    for symbol in symbols:
        command.extend(["-e", symbol])
    command.append(target_commit)
    command.append("--")
    command.extend(pathspecs)
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return None, "grep_timeout"
    if result.returncode not in (0, 1):
        return None, "grep_failed"
    return {
        entry.partition(":")[2]
        for entry in result.stdout.split("\0")
        if entry.partition(":")[2]
    }, None


def retrieve_candidates(
    repo: Path,
    target_commit: str,
    source_path: str,
    *,
    source_ref: str | None,
    operators: list[SemanticOperator] | None = None,
    all_target_files: list[str] | None = None,
) -> RetrievalResult:
    """Rank text hits then verify at most 20 files against a fixed source pre-image.

    ``source_ref`` is the pre-image revision, NOT the patch commit. Patch-only
    requests use old/context text and explicitly report incomplete source context.
    XML and other unprofiled files use exact nonblank context lines, not AST claims.
    """
    started = perf_counter()
    ast_seconds = 0.0
    target_commit = subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "rev-parse",
            "--verify",
            f"{target_commit}^{{commit}}",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    operators = operators or []
    source_content = None
    reasons: list[str] = []
    if source_ref is not None:
        source_ref = subprocess.run(
            [
                "git",
                "-C",
                str(repo),
                "rev-parse",
                "--verify",
                f"{source_ref}^{{commit}}",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        source_content = subprocess.run(
            ["git", "-C", str(repo), "show", f"{source_ref}:{source_path}"],
            capture_output=True,
            text=True,
            errors="replace",
            check=True,
            timeout=30,
        ).stdout
    else:
        reasons.append("source_preimage_unavailable")
    content = (
        source_content
        if source_content is not None
        else "\n".join(
            "\n".join((op.text.pre_context, op.text.old_code, op.text.post_context))
            for op in operators
        )
    )
    profile = profile_for_path(source_path)
    ast_started = perf_counter()
    definitions, parsed = named_definitions(content, source_path)
    ast_seconds += perf_counter() - ast_started
    mode = (
        "definitions"
        if profile is not None and profile.parser_module
        else "text_context"
    )
    if mode == "definitions" and not parsed:
        reasons.append("source_parse_incomplete")
    preferred = _modified_definitions(content, definitions, operators)
    if mode == "definitions" and definitions:
        symbols = sorted(
            {item.name for item in definitions}, key=lambda s: (s not in preferred, s)
        )
    else:
        # Parser failure or files with no named declarations still get text retrieval,
        # with completeness recorded above rather than silently losing the file.
        mode = "text_context"
        patch_lines = {
            line.strip()
            for op in operators
            for fragment in (
                op.text.old_code,
                op.text.pre_context,
                op.text.post_context,
            )
            for line in fragment.splitlines()
            if line.strip()
        }
        symbols = sorted(
            {
                line.strip()
                for line in content.splitlines()
                if len(line.strip()) >= 8 and any(char.isalnum() for char in line)
            },
            key=lambda s: (s not in patch_lines, -len(s), s),
        )
        preferred = patch_lines
        symbol_set = set(symbols)
        definitions = [
            Definition(line.strip(), number, number)
            for number, line in enumerate(content.splitlines(), 1)
            if line.strip() in symbol_set
        ]
    if len(symbols) > _SYMBOL_GREP_LIMIT:
        reasons.append("symbol_limit")
    wanted = symbols[:_SYMBOL_GREP_LIMIT]
    if not wanted:
        reasons.append("no_retrieval_terms")
    if all_target_files is None:
        all_target_files = subprocess.run(
            ["git", "-C", str(repo), "ls-tree", "-r", "--name-only", target_commit],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
    suffixes = set(profile.extensions) if profile else {Path(source_path).suffix}
    if profile and profile.family in {"javascript", "typescript"}:
        suffixes.update((".js", ".jsx", ".ts", ".tsx"))
    suffix_args = [f"*{suffix}" if suffix else "*" for suffix in sorted(suffixes)]
    pool = {
        path
        for path in _eligible_paths(all_target_files, source_path)
        if Path(path).suffix in suffixes
    }
    scores: dict[str, float] = {}
    frequencies: dict[str, int] = {}
    word_boundaries = mode == "definitions"
    # Every file containing a wanted symbol is in the union of files containing
    # any of them, so each symbol is grepped over that union alone and its hit
    # set is the full-tree one. The suffix pathspec stands in when the union is
    # unknown (git grep did not answer) or too large to pass as arguments.
    pathspecs: list[str] = []
    if wanted:
        found, error = _tree_grep(
            repo, target_commit, wanted, word_boundaries, suffix_args
        )
        if error is not None:
            reasons.append(error)
            pathspecs = suffix_args
        else:
            union = {path for path in found if path in pool}
            if len(union) > _UNION_GREP_FILE_LIMIT:
                pathspecs = suffix_args
            else:
                pathspecs = [f":(literal){path}" for path in sorted(union)]
    for symbol in wanted:
        if not pathspecs:  # no wanted symbol occurs anywhere: nothing to grep
            break
        hits, error = _tree_grep(
            repo, target_commit, [symbol], word_boundaries, pathspecs
        )
        if error is not None:
            reasons.append(error)
            continue
        hits = {path for path in (hits or set()) if path in pool}
        frequencies[symbol] = len(hits)
        for path in hits:
            scores[path] = scores.get(path, 0.0) + (
                2.0 if symbol in preferred else 1.0
            ) / len(hits)
    ranked = sorted(scores, key=lambda path: (-scores[path], path))
    if len(ranked) > _CANDIDATE_PARSE_LIMIT:
        reasons.append("candidate_parse_limit")
    shortlist = ranked[:_CANDIDATE_PARSE_LIMIT]
    candidates = []
    wanted_set = {name for name, count in frequencies.items() if count}
    for path in shortlist:
        blob = read_blob(repo, target_commit, path)
        if blob is None:
            reasons.append("candidate_blob_unavailable")
            continue
        ast_started = perf_counter()
        if mode == "definitions":
            target_definitions, complete = named_definitions(blob, path)
            if not complete:
                reasons.append("candidate_parse_incomplete")
            matches = [item for item in target_definitions if item.name in wanted_set]
        else:
            matches = [
                Definition(symbol, number, number)
                for number, line in enumerate(blob.splitlines(), 1)
                for symbol in wanted
                if symbol in wanted_set and symbol in line
            ]
        if mode == "definitions":
            ast_seconds += perf_counter() - ast_started
        if not matches:
            continue
        matches.sort(
            key=lambda item: (item.name not in preferred, item.start_line, item.name)
        )
        evidence, truncated = _evidence(blob, matches, operators, path)
        score = sum(
            (2.0 if name in preferred else 1.0) / frequencies[name]
            for name in {item.name for item in matches}
        )
        candidates.append(
            Candidate("", path, score, matches, evidence, truncated, blob)
        )
    candidates.sort(key=lambda item: (-item.score, item.path))
    for index, candidate in enumerate(candidates, 1):
        candidate.candidate_id = f"c{index}"
    definitions.sort(
        key=lambda item: (item.name not in preferred, item.start_line, item.name)
    )
    source_evidence, source_truncated = _evidence(
        content, definitions, operators, source_path
    )
    if source_content is None:
        # Fragment line numbers are not source-file line numbers.
        source_evidence = []
        source_truncated = True
    retrieval = RetrievalResult(
        source_path,
        source_ref,
        target_commit,
        source_content,
        mode,
        candidates,
        source_evidence,
        source_truncated,
        len(ranked),
        len(shortlist),
        len(symbols),
        len(wanted),
        sorted(set(reasons)),
        perf_counter() - started,
        ast_seconds,
    )
    log.info(
        "remap retrieval | path={} mode={} status={} raw={} shortlisted={} verified={} "
        "symbols={}/{} incomplete={} elapsed_s={:.6f} ast_s={:.6f}",
        source_path,
        mode,
        retrieval.status,
        len(ranked),
        len(shortlist),
        len(candidates),
        len(wanted),
        len(symbols),
        retrieval.incomplete_reasons,
        retrieval.retrieval_seconds,
        ast_seconds,
    )
    return retrieval


def resolve_target_path(
    repo: Path,
    target_commit: str,
    source_path: str,
    all_target_files: list[str] | None = None,
    source_commit: str | None = None,
) -> str | None:
    """Resolve deterministic paths; ``source_commit`` denotes the source pre-image."""
    if all_target_files is None:
        cmd = ["git", "-C", str(repo), "ls-tree", "-r", "--name-only", target_commit]
        out = subprocess.run(cmd, capture_output=True, text=True, check=True)
        all_target_files = out.stdout.splitlines()

    # Fast path: exact path exists
    if source_path in all_target_files:
        return source_path

    p = Path(source_path)
    stem = p.stem
    name = p.name
    ext = p.suffix

    code_files = _eligible_paths(
        [f for f in all_target_files if Path(f).suffix in CODE_EXTENSIONS],
        source_path,
    )

    # 1. Exact filename match (e.g., InvitationsController.java, location.py)
    exact = [f for f in code_files if Path(f).name == name]
    if len(exact) == 1 and source_commit is not None:
        candidate = exact[0]
        source_blob = read_blob(repo, source_commit, source_path)
        target_blob = read_blob(repo, target_commit, candidate)
        if (
            source_blob is not None
            and target_blob is not None
            and not (
                _top_level_names(source_blob, source_path)
                & _top_level_names(target_blob, candidate)
            )
        ):
            exact = []
    if len(exact) == 1:
        return exact[0]

    # 2. Same stem across TS -> JS (e.g., lib/parser.ts -> lib/parser.js, or relocated lib/index.ts -> index.js)
    if ext in (".ts", ".tsx"):
        target_js_exts = (".js", ".jsx")
        # 2a. Same-path extension replacement (path invariance)
        for js_ext in target_js_exts:
            same_path = str(p.with_suffix(js_ext))
            if same_path in code_files:
                if source_commit is None:
                    return same_path
                source_blob = read_blob(repo, source_commit, source_path)
                target_blob = read_blob(repo, target_commit, same_path)
                if source_blob is not None and target_blob is not None:
                    src_defs = _top_level_names(source_blob, source_path)
                    tgt_defs = _top_level_names(target_blob, same_path)
                    if not src_defs or not tgt_defs or (src_defs & tgt_defs):
                        return same_path

        # 2b. Relocated stem match with AST definition validation
        stem_matches = [
            f
            for f in code_files
            if Path(f).stem == stem and Path(f).suffix in target_js_exts
        ]
        if source_commit is not None and stem_matches:
            source_blob = read_blob(repo, source_commit, source_path)
            if source_blob is not None:
                src_defs = _top_level_names(source_blob, source_path)
                if src_defs:
                    valid = [
                        cand
                        for cand in stem_matches
                        if (
                            (target_blob := read_blob(repo, target_commit, cand))
                            is not None
                            and bool(src_defs & _top_level_names(target_blob, cand))
                        )
                    ]
                    if len(valid) == 1:
                        return valid[0]
        elif len(stem_matches) == 1 and source_commit is None:
            return stem_matches[0]

    return None


__all__ = [
    "resolve_target_path",
    "retrieve_candidates",
]
