"""Patch parsing and manipulation utilities.

This module provides utilities for parsing and splitting git patches.
"""

from __future__ import annotations

import re
import traceback
from typing import Generator

from loguru import logger

from shared.patch.diff_hunks import scan_hunks


def is_test_path(file_path: str) -> bool:
    """Return whether ``file_path`` lives under a test directory.

    The benchmark verification strips every such file from a predicted
    patch, so every stage that filters patches must classify the same
    paths. A path segment (split on ``/`` or ``\\``) equal to ``test`` or
    ``tests`` marks a test directory; matching is case-insensitive and
    never fires on a basename that merely contains the substring (e.g.
    ``lib/contest.js``).
    """
    if not file_path:
        return False
    segments = re.split(r"[/\\]", file_path)
    return any(seg.lower() in {"test", "tests"} for seg in segments if seg)


# Ecosystem-agnostic blacklist of docs/config/metadata artifacts. A file
# matching these names/extensions is dropped from the backport patch
# (upstream commits touch them but they are irrelevant noise). We do NOT
# whitelist source extensions per ecosystem — real backports span multiple
# languages (e.g. Django admin JS/CSS in a pypi fix, npm .d.ts).
#
# Curated from the three configured ecosystems' upstream diffs:
#   release notes/changelogs, packaging metadata (not setup.py — that's source),
#   keystores, playground/fixture blobs. XML is NOT listed: BackportBench
#   evaluation keeps it (it only strips blocks whose header contains "test"),
#   and tasks like uaa_795 carry the real fix in runtime Spring XML
#   (server/src/main/resources/login-ui.xml); dropping it produced patches
#   that applied cleanly while omitting the fix.
#
# Single source shared with shared.patch.source_patch (extraction input
# filtering); the split/apply path below extends it with
# _SPLIT_ONLY_DROP_SUFFIXES.
NON_SOURCE_EXTENSIONS: frozenset[str] = frozenset(
    {
        # Documentation.
        ".rst",
        ".md",
        ".mdx",
        # Release notes / changelogs (Django ships these as .txt).
        ".txt",
        # Packaging / project metadata that is not runtime source.
        ".cfg",
        ".in",
        ".toml",
        # Manifests / lock files.
        ".json",
        # Spring/Java properties config.
        ".properties",
        # Security artifacts.
        ".pem",
        ".sha1",
        ".sha256",
        ".uuid",
        # Keystores / truststores.
        ".jks",
        ".keystore",
        # Fixture / playground blobs that aren't real source.
        ".golden",
        # Tcl build helpers shipped by some repos.
        ".tcl",
    }
)
# Extension-less or build-metadata files matched on their basename only.
NON_SOURCE_NAMES: frozenset[str] = frozenset(
    {
        "CHANGES",
        "ANNOUNCE",
        "NEWS",
        "file_list",
        # Maven build descriptor (runtime Spring XMLs stay allowed).
        "pom.xml",
        # ``MANIFEST.in`` / ``setup.cfg`` are also caught by their extensions;
        # basenames here cover the extension-less changelog/report files.
    }
)

# Path segments that mark their subtree as documentation. An extension-less
# file living under one of these (e.g. Django's ``docs/spelling_wordlist``)
# is documentation, not runtime source. Matched as a path *segment* so it
# does not false-positive on a legitimate ``docs/`` filename component
# elsewhere. Used by shared.patch.source_patch; the endswith-based
# split/apply path cannot express it.
NON_SOURCE_DIR_SEGMENTS: frozenset[str] = frozenset({"docs", "doc", "documentation"})

# Suffixes the split/apply path has always dropped on top of the tables
# above: YAML manifests, fixture samples, and test sources whose names carry
# the token but sit outside any test directory (``_test.go``, ``*.test``) —
# the segment rule cannot see those.
_SPLIT_ONLY_DROP_SUFFIXES = frozenset({".yaml", ".yml", ".sample", ".test", "_test.go"})

# File types to exclude from patch application (used by split_patch below).
BLACKLIST = sorted(NON_SOURCE_EXTENSIONS | NON_SOURCE_NAMES | _SPLIT_ONLY_DROP_SUFFIXES)


def git_apply_error_message(exc: Exception) -> str:
    """Extract a concise, real git-apply failure reason from a GitPython exception.

    GitPython's ``GitCommandError.stderr`` is not the raw stderr text — it is
    pre-wrapped as ``"\\n  stderr: '<text>'"`` (see ``git.exc.CommandError``).
    Strip that wrapper, then prefer git's own ``error:`` lines: with
    ``--verbose`` the first non-blank line is progress output ("Checking patch
    ..."), not the failure.
    """
    raw = str(getattr(exc, "stderr", None) or str(exc))
    prefix = "\n  stderr: '"
    if raw.startswith(prefix):
        raw = raw[len(prefix) :]
        if raw.endswith("'"):
            raw = raw[:-1]
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    for line in lines:
        if line.startswith("error:") or line.startswith("fatal:"):
            return line[:200]
    for line in lines:
        return line[:200]
    return raw.strip()[:200]


def split_patch(patch: str) -> Generator[str, None, None]:
    """Yield one fragment per hunk, retaining file headers and filtering BLACKLIST."""

    def _is_noise(line: str) -> bool:
        return line.startswith("diff --git ") or line.startswith("index ")

    def split_block(lines: list[str]):
        """Repeat the file headers for each hunk in a file block."""
        file_path_line_a = lines[0]
        file_path_line_b = lines[1]
        last_line = -1
        for line_no in range(2, len(lines)):
            if lines[line_no].startswith("@@ "):
                if last_line != -1:
                    content = (
                        file_path_line_a
                        + "\n"
                        + file_path_line_b
                        + "\n"
                        + "\n".join(lines[last_line:line_no])
                        + "\n"
                    )
                    yield content
                last_line = line_no
        if last_line != -1:
            tail = [line for line in lines[last_line:] if not _is_noise(line)]
            content = (
                file_path_line_a
                + "\n"
                + file_path_line_b
                + "\n"
                + "\n".join(tail)
                + "\n"
            )
            yield content

    try:
        lines = patch.splitlines()
        last_line = -1
        file_header_indices: set[int] = set()
        for _ in scan_hunks(patch, file_header_indices=file_header_indices):
            pass
        for line_no in range(len(lines)):
            if line_no not in file_header_indices:
                continue
            if lines[line_no].startswith("--- a/"):
                if last_line >= 0:
                    for x in split_block(lines[last_line:line_no]):
                        yield x
                if any(
                    lines[line_no].endswith(blacklist_item)
                    for blacklist_item in BLACKLIST
                ):
                    last_line = -2
                else:
                    last_line = line_no
            if lines[line_no].startswith("--- /dev/null"):
                if last_line >= 0:
                    for x in split_block(lines[last_line:line_no]):
                        yield x
                if any(
                    lines[line_no + 1].endswith(blacklist_item)
                    for blacklist_item in BLACKLIST
                ):
                    last_line = -2
                else:
                    last_line = line_no
        if last_line >= 0:
            for x in split_block(lines[last_line:]):
                yield x

    except Exception as e:
        logger.debug("Failed to split patch")
        logger.debug(e)
        logger.warning("".join(traceback.TracebackException.from_exception(e).format()))
        return None
