"""Build classified repair context from target history and symbol locations."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Sequence

from loguru import logger

from backops.core.execution.existence.classify import (
    INCOMPATIBLE_TYPE_CATEGORIES,
    MISSING_INCLUDE_CATEGORIES,
    UNUSED_BINDING_CATEGORIES,
)
from backops.core.models import FailureReason
from backops.core.agents.git_grep import grep_tree_lines
from backops.core.agents.tools import truncate_line

log = logger.bind(component="OperatorAdapter.Context")

# The check's category labels (existence/classify.py, single source) -> repair
# category. "kind" in a violation item is always one of those labels, never a
# raw checker code.
_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{3,}")
_STOP_WORDS = frozenset(
    """
    line module import imports symbol symbols class classes function functions
    member members cannot could should would target source patch file files
    context code codes operator operators exists exist missing report
    attribute access issue error errors type types call calls argument args
    this that with from your yours undefined unknown name names value values
    defined configured resolved declared imported installed loaded expected
    """.split()
)


def classify_reason(reason: FailureReason) -> str:
    """Classify checker categories for the repair prompt."""
    if reason.reason_type == "existence_violation":
        kinds = {str(item.get("kind", "")) for item in reason.items}
        if kinds & UNUSED_BINDING_CATEGORIES:
            return "UnusedBinding"
        if kinds & MISSING_INCLUDE_CATEGORIES:
            return "MissingInclude"
        if kinds & INCOMPATIBLE_TYPE_CATEGORIES:
            return "IncompatibleType"
        return "MissingSymbol"
    return "Other"


def extract_identifiers(reasons: Sequence[FailureReason]) -> list[str]:
    """Distinct identifiers named by the reasons, first-seen order."""
    seen: dict[str, None] = {}
    for reason in reasons:
        chunks = [reason.detail] + [str(i.get("text", "")) for i in reason.items]
        for chunk in chunks:
            for match in _IDENTIFIER_RE.finditer(chunk):
                token = match.group()
                if token.lower() not in _STOP_WORDS and not token.isupper():
                    seen.setdefault(token, None)
    return list(seen)


_GREP_MAX_IDENTIFIERS = 4
_GREP_MAX_HITS = 6
# A word with more raw hits than this is a common word, not a missing symbol.
_GREP_MAX_RAW_LINES = 100


def _definition_rank(line: str, identifier: str) -> int:
    """0 for definition- or import-shaped lines, 1 otherwise (stable order)."""
    name = re.escape(identifier)
    stripped = line.lstrip()
    if (
        re.match(rf"(?:async\s+)?def\s+{name}\b", stripped)
        or re.match(rf"class\s+{name}\b", stripped)
        or re.match(rf"(?:export\s+)?(?:async\s+)?function\*?\s+{name}\b", stripped)
        or re.match(rf"(?:const|let|var)\s+{name}\b", stripped)
        or re.search(rf"\b{name}\s*\(", stripped)
        and re.match(
            r"(?:public|private|protected|static|final|abstract|synchronized)", stripped
        )
        or re.match(r"(?:import|from|using)\b", stripped)
        and re.search(rf"\b{name}\b", stripped)
    ):
        return 0
    return 1


def symbol_locations(
    identifiers: Sequence[str],
    project_path: Path | None,
    file_path: str,
    *,
    max_identifiers: int = _GREP_MAX_IDENTIFIERS,
    max_hits: int = _GREP_MAX_HITS,
) -> str:
    """Deterministic worktree grep: where each identifier appears in the target tree.

    One fixed-string grep per identifier over the working tree (see
    :func:`backops.core.agents.git_grep.grep_tree_lines` — ``--untracked`` so
    files created by earlier groups in this run are visible, the same view
    ``viewcode(path=...)`` reads).  Hits from the file under repair are
    dropped (the agent already has that file); definition- and import-shaped
    lines rank first.  Unusable git / no matches -> "" — a declared absence,
    never a substitute judgment.
    """
    if project_path is None or not identifiers:
        return ""
    sections: list[str] = []
    for identifier in identifiers[:max_identifiers]:
        raw_lines = grep_tree_lines(project_path, identifier, exclude_path=file_path)
        if not raw_lines:
            continue  # no hits (or git unusable) — declared absence
        if len(raw_lines) > _GREP_MAX_RAW_LINES:
            continue  # a common word, not a missing symbol
        hits: list[tuple[int, str, int, str]] = []  # rank, path, line, content
        for raw in raw_lines:
            path, _, rest = raw.partition(":")
            line_no, _, content = rest.partition(":")
            if not line_no.isdigit():
                continue
            ranked = (
                _definition_rank(content, identifier),
                path,
                int(line_no),
                content,
            )
            hits.append(ranked)
        if not hits:
            continue
        hits.sort(key=lambda h: (h[0], h[1], h[2]))
        body = [
            f"{path}:{line}: {truncate_line(content)}"
            for _, path, line, content in hits[:max_hits]
        ]
        if len(hits) > max_hits:
            body.append(f"... ({len(hits) - max_hits} more matches omitted)")
        sections.append(f"### ``{identifier}``\n" + "\n".join(body))
    return "\n\n".join(sections)


def _symbol_diff_excerpt(diff: str, identifier: str, max_lines: int) -> list[str]:
    """Bounded, explicitly partial evidence from hunks that change this symbol."""
    symbol = re.compile(rf"(?<![A-Za-z0-9_$]){re.escape(identifier)}(?![A-Za-z0-9_$])")
    header: list[str] = []
    hunk: list[str] = []
    hunks: list[tuple[list[str], list[str]]] = []
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            if hunk:
                hunks.append((header, hunk))
            header, hunk = [line], []
        elif line.startswith("@@"):
            if hunk:
                hunks.append((header, hunk))
            hunk = [line]
        elif hunk:
            hunk.append(line)
        elif line.startswith(("--- ", "+++ ")):
            header.append(line)
    if hunk:
        hunks.append((header, hunk))

    excerpt: list[str] = []
    for file_header, lines in hunks:
        hits = [
            i
            for i, line in enumerate(lines)
            if line.startswith(("+", "-")) and symbol.search(line[1:])
        ]
        if not hits:
            continue
        remaining = max_lines - len(excerpt) - len(file_header)
        if remaining < 3:
            break
        excerpt.extend(file_header)
        if len(lines) <= remaining:
            excerpt.extend(lines)
        else:
            # Keep the changed symbol visible even when it occurs late in a hunk.
            width = remaining - 2
            start = max(1, min(hits[0] - width // 2, len(lines) - width))
            excerpt.extend([lines[0], "... (partial hunk excerpt)"])
            excerpt.extend(lines[start : start + width])
    return excerpt


def supporting_diffs(
    identifiers: Sequence[str],
    project_path: Path | None,
    file_path: str,
    *,
    max_commits: int = 3,
    max_lines: int = 40,
) -> tuple[str, set[str]]:
    """``(rendered diffs, identifiers that got a section)``.

    ``git log -S<ident>`` limited to the file's directory; the most recent
    commit per identifier wins.  Unusable git / no matches -> ``("", set())``
    (an empty example section, a declared absence — never a substitute
    judgment).
    """
    if project_path is None or not identifiers:
        return "", set()
    sections: list[str] = []
    covered: set[str] = set()
    try:
        scope = (
            str(Path(file_path).parent) if Path(file_path).parent != Path(".") else ""
        )
        for identifier in identifiers[:4]:
            log_cmd = [
                "git",
                "log",
                f"-S{identifier}",
                "--format=%H%x00%s",
                "-n",
                str(max_commits),
            ]
            if scope:
                log_cmd += ["--", scope]
            log_result = subprocess.run(
                log_cmd,
                cwd=str(project_path),
                capture_output=True,
                text=True,
                timeout=15,
            )
            if log_result.returncode != 0 or not log_result.stdout.strip():
                continue
            newest = log_result.stdout.strip().splitlines()[0]
            sha, _, subject = newest.partition("\x00")
            show_cmd = ["git", "show", "--unified=2", "--no-color", sha]
            if scope:
                show_cmd += ["--", scope]
            show_result = subprocess.run(
                show_cmd,
                cwd=str(project_path),
                capture_output=True,
                text=True,
                timeout=15,
            )
            if show_result.returncode != 0:
                continue
            lines = _symbol_diff_excerpt(show_result.stdout, identifier, max_lines)
            if not lines:
                continue
            sections.append(
                f"### {identifier} — {subject.strip()} ({sha[:8]})\n" + "\n".join(lines)
            )
            covered.add(identifier)
            if len(sections) >= 2:
                break
    except (subprocess.TimeoutExpired, OSError) as exc:
        log.debug("supporting diff retrieval unavailable: {}", exc)
        return "", set()
    return "\n\n".join(sections), covered


def build_failure_context(
    per_op_reasons: dict[str, list[FailureReason]],
    project_path: Path | None,
    file_path: str,
) -> str:
    """Rendered context section: categories, identifiers, supporting diffs.

    Only existence-class reasons (MissingSymbol / MissingInclude /
    IncompatibleType) contribute identifiers: context-failure details narrate in
    English ("multiple context matches for replace ... lines [57]"), and those
    words are noise for symbol lookup — supporting diffs and symbol locations
    chase semantic identifiers, not context narration.
    """
    reasons = [r for rs in per_op_reasons.values() for r in rs]
    if not reasons:
        return ""
    existence_reasons = [
        r
        for r in reasons
        if classify_reason(r) in ("MissingSymbol", "MissingInclude", "IncompatibleType")
    ]
    identifiers = extract_identifiers(existence_reasons)
    if not identifiers:
        return ""
    parts = ["## Failure Context (classified)"]
    if identifiers:
        parts.append("Identifiers: " + ", ".join(f"``{i}``" for i in identifiers[:8]))
    diffs, covered = supporting_diffs(identifiers, project_path, file_path)
    if diffs:
        parts.append(
            "Supporting diffs (historical excerpts; confirm against the current target):"
        )
        parts.append(diffs)
    locations = symbol_locations(
        [i for i in identifiers[:8] if i not in covered], project_path, file_path
    )
    if locations:
        parts.append("Symbol locations (bounded worktree hits; inspect with viewcode):")
        parts.append(locations)
    if not diffs and not locations:
        parts.append(
            "No relevant history excerpt or current search hit was retrieved; "
            "this does not establish absence."
        )
    return "\n".join(parts)


__all__ = [
    "build_failure_context",
    "classify_reason",
    "extract_identifiers",
    "supporting_diffs",
    "symbol_locations",
]
