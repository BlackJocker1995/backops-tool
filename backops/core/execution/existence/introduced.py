"""Names a source patch newly defines, keyed by the defining file.  The
existence check exempts a name only when the patch defines it in a file other
than the one under judgment: a candidate is judged whole, so a reference it
cannot resolve is a measured fact, while another file's definitions are not
yet on disk at group time."""

from __future__ import annotations

import re
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import AbstractSet

from backops.core.execution.definition_extraction import (
    ts_extract_defined_names,
    ts_extract_definitions,
)
from backops.core.languages import profile_for_path

# Added-line definition shapes the tree-sitter pass above cannot recover
# from a diff fragment (top-level assignments, CommonJS exports, Java
# members); dispatch keys on the profile's family.
_PY_DEF = re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_]\w*)")
_PY_ASSIGN = re.compile(r"^([A-Za-z_]\w*)\s*(?::[^=\n]*)?=(?!=)")
_JS_DEF = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?"
    r"(?:function\*?|class|const|let|var|interface|type|enum)\s+([A-Za-z_$][\w$]*)"
)
_JS_EXPORTS_PROP = re.compile(r"^\s*(?:module\.)?exports\.([A-Za-z_$][\w$]*)\s*=")
_JAVA_MEMBER = re.compile(
    r"^\s*(?:(?:public|protected|private|static|final|abstract|synchronized|"
    r"native|default)\s+)*(?:<[^>]+>\s+)?[\w.<>\[\], ?]+\s+([A-Za-z_]\w*)\s*"
    r"(?:\(|=|;)"
)
_JAVA_TYPE = re.compile(
    r"^\s*(?:(?:public|protected|private|static|final|abstract)\s+)*"
    r"(?:class|interface|enum|record|@interface)\s+([A-Za-z_]\w*)"
)
_JAVA_NON_DECL = frozenset({"return", "throw", "new", "else", "case"})

# C added-line definition shapes.  C requires declarations to be visible in
# the TU itself, so the exemption only covers cross-file ordering (a group
# checked before the header carrying its declaration is applied).  Kernel
# declarations and definitions sit at column 0; statement lines are indented,
# which keeps calls out of the function shape.
_C_DEFINE = re.compile(r"^\s*#\s*define\s+([A-Za-z_]\w*)")
_C_AGGREGATE = re.compile(r"^\s*(?:typedef\s+)?(?:struct|union|enum)\s+([A-Za-z_]\w*)")
_C_TYPEDEF = re.compile(r"^\s*typedef\b[^;()]*?([A-Za-z_]\w*)\s*;")
_C_DECL = re.compile(r"^(?:[A-Za-z_][\w\s\*]*\s+)?\b([A-Za-z_]\w*)\s*\(")
_C_DECL_EXCLUDE = frozenset(
    {"if", "for", "while", "switch", "return", "else", "do", "defined", "sizeof"}
)


def _added_blocks(patch_text: str) -> dict[str, list[str]]:
    blocks: dict[str, list[str]] = {}
    current: list[str] | None = None
    for line in patch_text.splitlines():
        if line.startswith("+++ "):
            path = line[4:].split("\t")[0].strip()
            path = path[2:] if path.startswith("b/") else path
            current = None if path == "/dev/null" else blocks.setdefault(path, [])
            continue
        if line.startswith("--- ") or line.startswith("diff --git "):
            continue
        if current is not None and line.startswith("+"):
            current.append(line[1:])
    return blocks


def _regex_names(path: str, lines: list[str]) -> set[str]:
    profile = profile_for_path(path)
    family = profile.family if profile is not None else None
    names: set[str] = set()
    for line in lines:
        if family == "python":
            for rx in (_PY_DEF, _PY_ASSIGN):
                m = rx.match(line)
                if m:
                    names.add(m.group(1))
        elif family in ("javascript", "typescript"):
            for rx in (_JS_DEF, _JS_EXPORTS_PROP):
                m = rx.match(line)
                if m:
                    names.add(m.group(1))
        elif family == "java":
            m = _JAVA_TYPE.match(line)
            if m:
                names.add(m.group(1))
                continue
            m = _JAVA_MEMBER.match(line)
            if m and not line.lstrip().startswith(tuple(_JAVA_NON_DECL)):
                names.add(m.group(1))
        elif family == "c":
            for rx in (_C_DEFINE, _C_AGGREGATE, _C_TYPEDEF):
                m = rx.match(line)
                if m:
                    names.add(m.group(1))
            if not line[:1].isspace():
                m = _C_DECL.match(line)
                if m and m.group(1) not in _C_DECL_EXCLUDE:
                    names.add(m.group(1))
    return names


def patch_defined_symbols_by_file(patch_text: str) -> dict[str, frozenset[str]]:
    """Names the patch's added lines define, keyed by the file that defines them."""
    out: dict[str, frozenset[str]] = {}
    for path, lines in _added_blocks(patch_text).items():
        if not lines:
            continue
        added = "\n".join(lines)
        names = {name for _, name in ts_extract_definitions(added, path)}
        names |= _regex_names(path, lines)
        out[path] = frozenset(names)
    return out


def _patch_file_paths(patch_text: str) -> list[str]:
    """Post-image paths a unified diff touches; deletions (``/dev/null``) excluded."""
    paths: list[str] = []
    for line in patch_text.splitlines():
        if not line.startswith("+++ "):
            continue
        path = line[4:].split("\t")[0].strip()
        if path == "/dev/null":
            continue
        paths.append(path[2:] if path.startswith("b/") else path)
    return paths


def _git_show(project_path: Path, revision: str, file_path: str) -> str | None:
    """File text at ``revision:file_path``, or ``None`` when absent there or git fails."""
    try:
        proc = subprocess.run(
            [
                "git",
                "-C",
                str(project_path),
                "show",
                f"{revision}:{file_path}",
            ],
            capture_output=True,
            text=True,
            errors="surrogateescape",
            check=False,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout if proc.returncode == 0 else None


def post_image_defined_symbols_by_file(
    project_path: Path, source_commit: str, patch_text: str
) -> dict[str, frozenset[str]]:
    """Names the patch's post-image files define beyond their pre-images, per file.

    Pre-image and post-image come from git at ``source_commit^1`` /
    ``source_commit`` and are parsed whole, so struct and union member
    declarations — bitfield members included — are visible the way
    added-line fragments never are.  Returns an empty mapping whenever git
    cannot supply the contents (no repository, unknown commit, timeout);
    :func:`patch_defined_symbols_by_file` remains the fallback channel.
    """
    if not source_commit or not patch_text.strip():
        return {}
    out: dict[str, frozenset[str]] = {}
    for path in _patch_file_paths(patch_text):
        post = _git_show(project_path, source_commit, path)
        if post is None:
            continue  # deleted by the patch: nothing it defines survives
        post_names = set(ts_extract_defined_names(post, path))
        pre = _git_show(project_path, f"{source_commit}^1", path)
        if pre is None:
            names = post_names
        else:
            names = post_names - set(ts_extract_defined_names(pre, path))
        if names:
            out[path] = frozenset(names)
    return out


def patch_defined_by_file(
    project_path: Path, source_commit: str, patch_text: str
) -> dict[str, frozenset[str]]:
    """Both exemption channels merged: file → names the patch defines there."""
    by_file = patch_defined_symbols_by_file(patch_text)
    for path, names in post_image_defined_symbols_by_file(
        project_path, source_commit, patch_text
    ).items():
        by_file[path] = by_file.get(path, frozenset()) | names
    return by_file


def patch_defined_elsewhere(
    by_file: Mapping[str, AbstractSet[str]], file_path: str
) -> frozenset[str]:
    """Names the patch defines in files other than *file_path*.

    These are the only exempt names for *file_path*: its own candidate is
    judged whole, so references its own definitions would satisfy are
    measured facts when they stay unresolved.
    """
    return frozenset().union(
        *(names for path, names in by_file.items() if path != file_path)
    )


__all__ = [
    "patch_defined_by_file",
    "patch_defined_elsewhere",
    "patch_defined_symbols_by_file",
    "post_image_defined_symbols_by_file",
]
