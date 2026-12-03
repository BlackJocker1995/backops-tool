"""Shared text helpers: line/byte coordinates, similarity matching,
indentation normalization, stripped-line run search, and comment masking.

These helpers provide unified text-coordinate and indentation logic used by
the text executor, the locate layers, and extraction.
"""

from __future__ import annotations

from difflib import SequenceMatcher
import re
from collections import Counter

from backops.core.languages import profile_for_path


def line_start(text: str, byte: int) -> int:
    """Start index of the line containing byte offset *byte*."""
    return text.rfind("\n", 0, byte) + 1


def line_end(text: str, byte: int) -> int:
    """Index of the line terminator at/after *byte*, or ``len(text)``."""
    end = text.find("\n", byte)
    return len(text) if end == -1 else end


def next_line_start(text: str, byte: int) -> int:
    """Start index of the line after the line containing *byte*; ``len(text)``
    when *byte* sits on the last line."""
    end = text.find("\n", byte)
    return len(text) if end == -1 else end + 1


def line_number_at(text: str, index: int) -> int:
    """1-based line number of byte offset *index*."""
    return text.count("\n", 0, index) + 1


def line_offsets(text: str) -> list[int]:
    """Start offset of every line of *text* (``splitlines(keepends=True)`` prefix sums)."""
    offsets: list[int] = []
    offset = 0
    for line in text.splitlines(keepends=True):
        offsets.append(offset)
        offset += len(line)
    return offsets


def line_byte_span(
    text: str, offsets: list[int], first_line: int, last_line: int
) -> tuple[int, int] | None:
    """Byte span of 1-based inclusive lines ``[first_line, last_line]``.

    ``first_line == len(offsets) + 1`` is the empty position after the last
    line and yields ``(len(text), len(text))``; ``last_line < first_line``
    yields the empty span ``(start, start)``.  ``None`` when *first_line* is
    out of range.
    """
    if first_line < 1 or first_line > len(offsets) + 1:
        return None
    if first_line == len(offsets) + 1:
        return len(text), len(text)
    start = offsets[first_line - 1]
    if last_line >= first_line and last_line <= len(offsets):
        end = offsets[last_line] if last_line < len(offsets) else len(text)
    else:
        end = start
    return start, end


def insert_line_offset(text: str, offsets: list[int], line_no: int) -> int | None:
    """Byte position where 1-based *line_no* begins (EOF past the last line)."""
    if line_no < 1 or line_no > len(offsets) + 1:
        return None
    if line_no == len(offsets) + 1:
        return len(text)
    return offsets[line_no - 1]


def unchanged_line_map(before: str, after: str) -> dict[int, int]:
    """Map 1-based line numbers of unchanged lines from before to after."""
    mapping: dict[int, int] = {}
    for block in SequenceMatcher(
        None, before.splitlines(), after.splitlines(), autojunk=False
    ).get_matching_blocks():
        for i in range(block.size):
            mapping[block.a + i + 1] = block.b + i + 1
    return mapping


def _unescape_single_line_newlines(text: str) -> str:
    """Undo the literal ``\\n`` escapes of a one-line payload.

    Newlines at the edges are kept: a leading one is a blank first line, a
    trailing one a blank last line.
    """
    if "\n" not in text and "\\n" in text:
        return text.replace("\\n", "\n")
    return text


def _rebased_line_indent(
    line_indent: str, source_indent: str, target_indent: str
) -> str:
    """Rebase *line_indent* by the shift from *source_indent* to *target_indent*."""
    if line_indent.startswith(source_indent):
        return target_indent + line_indent[len(source_indent) :]
    if source_indent.startswith(line_indent):
        outdent = source_indent[len(line_indent) :]
        if target_indent.endswith(outdent):
            return target_indent[: len(target_indent) - len(outdent)]
        return ""
    if source_indent == target_indent:
        return line_indent
    return target_indent


def rebase_line(line: str, source_indent: str, target_indent: str) -> str:
    """Rebase a single non-blank *line* from *source_indent* onto *target_indent*."""
    line_indent = leading_indent(line)
    return (
        _rebased_line_indent(line_indent, source_indent, target_indent)
        + line[len(line_indent) :]
    )


def rebase_to_indent(payload: str, target_indent: str) -> str:
    """Rebase *payload* from its first-line indent onto *target_indent*.

    Blank lines are kept as they are, a trailing one included.
    """
    if not payload.strip():
        return payload
    normalized = _unescape_single_line_newlines(payload)
    if not normalized:
        return ""
    source_indent = first_line_indent(normalized)
    return "\n".join(
        "" if not line.strip() else rebase_line(line, source_indent, target_indent)
        for line in normalized.split("\n")
    )


def first_line_indent(text: str) -> str:
    """Return the leading whitespace of the first non-empty line in *text*."""
    for line in text.splitlines():
        if line.strip():
            return line[: len(line) - len(line.lstrip(" \t"))]
    return ""


def leading_indent(line: str) -> str:
    """The leading spaces/tabs of a single line."""
    return line[: len(line) - len(line.lstrip(" \t"))]


def stripped_lines(lines: list[str]) -> list[str]:
    """Each line with surrounding whitespace removed."""
    return [line.strip() for line in lines]


def run_occurrences(needle: list[str], hay: list[str]) -> list[int]:
    """Start indices where *needle* occurs as one contiguous run in *hay*.

    An all-blank needle has no occurrences.
    """
    if not any(needle):
        return []
    n = len(needle)
    return [i for i in range(len(hay) - n + 1) if hay[i : i + n] == needle]


def insert_payload_line_at(
    content: str,
    at: int,
    payload: str,
    *,
    locality: int = 2,
) -> int | None:
    """1-based start line if *payload*'s non-blank lines already sit at *at*.

    Both *payload* and *content* are stripped and filtered to non-blank lines so
    blank-line formatting differences do not defeat replay deduplication.
    Matches either a run starting within *locality* non-blank lines at/after
    *at*, or a run ending on the last non-blank line immediately before *at*.
    """
    payload_lines = [ln.strip() for ln in payload.splitlines() if ln.strip()]
    if not payload_lines:
        return None
    lines = content.splitlines()
    insert_line = len(lines) if at >= len(content) else content[:at].count("\n")

    after_indexed = [
        (idx + 1, ln.strip())
        for idx, ln in enumerate(lines[insert_line:], start=insert_line)
        if ln.strip()
    ][: len(payload_lines) + locality]
    starts = run_occurrences(payload_lines, [text for _, text in after_indexed])
    if starts:
        return after_indexed[starts[0]][0]

    before_indexed = [
        (idx + 1, ln.strip())
        for idx, ln in enumerate(lines[:insert_line])
        if ln.strip()
    ]
    if (
        len(before_indexed) >= len(payload_lines)
        and [text for _, text in before_indexed[-len(payload_lines) :]] == payload_lines
    ):
        return before_indexed[-len(payload_lines)][0]
    return None


def base_indent(content: str, index: int) -> str:
    """Return the leading whitespace of the line containing *index* in *content*."""
    line_start = content.rfind("\n", 0, index) + 1
    line_end = content.find("\n", index)
    if line_end == -1:
        line_end = len(content)
    line = content[line_start:line_end]
    return line[: len(line) - len(line.lstrip(" \t"))]


_CLOSING_LINE_RE = re.compile(r"[\]})]")


def next_nonblank_line(content: str, line_start: int) -> str | None:
    """First non-blank line at/after *line_start*, without its newline."""
    pos = line_start
    while pos < len(content):
        end = content.find("\n", pos)
        if end == -1:
            end = len(content)
        line = content[pos:end]
        if line.strip():
            return line
        pos = end + 1
    return None


def prev_nonblank_line(content: str, line_start: int) -> str | None:
    """Last non-blank line strictly before *line_start* (a line start)."""
    end = line_start
    while end > 0:
        start = content.rfind("\n", 0, end - 1) + 1
        line = content[start : end - 1]
        if line.strip():
            return line
        end = start
    return None


def indent_unit(content: str) -> str:
    """One indent level of *content*: a tab, or its most common space step (4 if none)."""
    tab_lines = space_lines = 0
    steps: Counter[int] = Counter()
    prev_width = 0
    for line in content.splitlines():
        if not line.strip():
            continue
        lead = leading_indent(line)
        if lead.startswith("\t"):
            tab_lines += 1
            continue
        if lead:
            space_lines += 1
        if len(lead) > prev_width:
            steps[len(lead) - prev_width] += 1
        prev_width = len(lead)
    if tab_lines > space_lines:
        return "\t"
    return " " * (steps.most_common(1)[0][0] if steps else 4)


def _opens_block(line: str, file_path: str) -> bool:
    """Brackets open a block everywhere; a bare suffix (Python's ``:``) only
    in languages whose profile declares it."""
    stripped = line.rstrip()
    if stripped.endswith(("{", "(", "[")):
        return True
    profile = profile_for_path(file_path)
    suffixes = profile.block_opener_suffixes if profile is not None else frozenset()
    return bool(suffixes) and stripped.endswith(tuple(suffixes))


def destination_indent(content: str, line_start: int, file_path: str) -> str:
    """Indent for a block inserted at *line_start*.

    The block takes the next non-blank line's indent.  When that line closes
    a bracket, or nothing follows, the block ends the enclosing body instead:
    it takes the previous non-blank line's indent, one level deeper when
    that line opens a block.
    """
    following = next_nonblank_line(content, line_start)
    if following is not None and not _CLOSING_LINE_RE.match(following.lstrip(" \t")):
        return leading_indent(following)
    preceding = prev_nonblank_line(content, line_start)
    if preceding is None:
        return ""
    indent = leading_indent(preceding)
    if _opens_block(preceding, file_path):
        indent += indent_unit(content)
    return indent


_LINE_BREAKS = frozenset("\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029")
# A ``/`` after one of these (or at the start) opens a JS regex literal, not a division.
_REGEX_PRECEDERS = frozenset("(,=:[!&|?{};+-*%<>~^")


def _string_end(text: str, start: int, quote: str, *, multiline: bool) -> int:
    """Index just past the string opened at *start*; a fragment may leave it unterminated."""
    i = start + 1
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == quote:
            return i + 1
        if ch == "\n" and not multiline:
            return i
        i += 1
    return len(text)


def _regex_literal_end(text: str, start: int) -> int | None:
    """Index just past a JS regex literal at *start*, or ``None`` if the line never closes it."""
    i, in_class = start + 1, False
    while i < len(text) and text[i] != "\n":
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "[":
            in_class = True
        elif ch == "]":
            in_class = False
        elif ch == "/" and not in_class:
            return i + 1
        i += 1
    return None


def mask_comments(text: str, style: str = "hash") -> str:
    """Replace comment characters with spaces, leaving strings and line
    breaks intact.  *style* is the profile's comment style: ``"hash"`` =
    ``#`` comments with ``'``/``"``/triple-quoted strings; ``"c_style"`` =
    ``//`` and ``/* */`` with ``'``, ``"``, backtick strings and JS regex
    literals.
    """
    is_hash = style == "hash"
    out = list(text)
    n, i, prev = len(text), 0, ""

    def blank(a: int, b: int) -> None:
        for k in range(a, b):
            if out[k] not in _LINE_BREAKS:
                out[k] = " "

    while i < n:
        ch = text[i]
        if is_hash and ch == "#" or not is_hash and text.startswith("//", i):
            end = text.find("\n", i)
            end = n if end == -1 else end
            blank(i, end)
            i = end
            continue
        if not is_hash and text.startswith("/*", i):
            end = text.find("*/", i + 2)
            end = n if end == -1 else end + 2
            blank(i, end)
            i = end
            continue
        triple = text[i : i + 3]
        if triple == '"""' or (is_hash and triple == "'''"):
            end = text.find(triple, i + 3)
            i = n if end == -1 else end + 3
            prev = ch
            continue
        if ch in "'\"" or (ch == "`" and not is_hash):
            i = _string_end(text, i, ch, multiline=ch == "`")
            prev = ch
            continue
        if not is_hash and ch == "/" and (prev == "" or prev in _REGEX_PRECEDERS):
            end = _regex_literal_end(text, i)
            if end is not None:
                i, prev = end, "/"
                continue
        if not ch.isspace():
            prev = ch
        i += 1
    return "".join(out)
