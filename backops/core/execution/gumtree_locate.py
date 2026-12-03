"""Locate operators through GumTree pre-image↔target node mapping.

Structural locate fallback tried when exact context matching abstains.
The operator's frozen extraction anchor supplies the source
line range (structural line numbers, no text matching).  For inserts, the
payload is first parsed into the source pre-image: the inserted member's
container — a statement-sequence scope such as a module, function body, or
class body — and that container's own neighbour members form the site, and
only site members are mapped into the target through a GumTree match of the
two full syntax trees.  A payload that joins an expression (a list element,
a call argument, an initializer entry) has no statement-member site and the
layer abstains.  Span operations (``replace``/``delete``) resolve
``old_code`` along the R2 named ladder (statement → nearest region block →
enclosing definition body).

The layer abstains — skipping it is never worse — when the local bridge is
unavailable, the payload no longer sits inside the frozen range (a repair
edit), the insert has no statement-member site, the site's members and
container are unmapped, or the mapped region holds no unique match.
"""

from __future__ import annotations

import json
from bisect import bisect_left, bisect_right
from collections.abc import Callable
from dataclasses import dataclass
import subprocess
from pathlib import Path

from loguru import logger

from backops.core.anchor_definitions import _def_node_types
from backops.core.execution.existence.backends import tools_dir
from backops.core.execution.match_normalization import (
    base_indent,
    first_line_indent,
    insert_line_offset,
    leading_indent,
    line_byte_span,
    line_end,
    line_offsets,
    line_start,
    run_occurrences,
    stripped_lines,
)
from backops.core.execution.tree_sitter_scope import _load_parser
from backops.core.git_blobs import RefBlobCache
from backops.core.languages import profile_for_path
from backops.core.models import SemanticOperator

log = logger.bind(component="Executor.GumTreeLocate")

_BLOCK_CONTINUATION_TOKENS = frozenset({"else", "elif", "except", "finally", "catch"})


@dataclass(frozen=True)
class AnchorResolution:
    """Where an operator lands in the target content."""

    span: tuple[int, int] | None
    insert_at: int | None
    indent: str


_FAMILY_DEF_PREFIXES: dict[str, tuple[str, ...]] = {
    "python": ("def ", "class ", "@"),
    "javascript": ("function ", "class ", "const ", "let ", "export "),
    "typescript": (
        "function ",
        "class ",
        "const ",
        "let ",
        "export ",
        "interface ",
        "enum ",
        "type ",
    ),
    "java": (
        "class ",
        "interface ",
        "enum ",
        "record ",
        "public ",
        "private ",
        "protected ",
        "static ",
        "final ",
        "abstract ",
        "synchronized ",
    ),
    "c": (
        "struct ",
        "enum ",
        "union ",
        "typedef ",
        "int ",
        "void ",
        "char ",
        "static ",
    ),
}


def _family_def_prefixes(file_path: str) -> tuple[str, ...]:
    profile = profile_for_path(file_path)
    if profile is None:
        return _FAMILY_DEF_PREFIXES["python"]
    return _FAMILY_DEF_PREFIXES.get(profile.family, ("def ", "class "))


def _payload_starts_definition(payload: str, file_path: str) -> bool:
    first = next((ln for ln in payload.splitlines() if ln.strip()), "")
    if not first:
        return False
    if first.lstrip().startswith(_family_def_prefixes(file_path)):
        return True
    def_types = _def_node_types(file_path)
    parser = _load_parser(file_path)
    if parser is None or not def_types:
        return False
    try:
        tree = parser.parse(payload.encode("utf-8"))
    except (OSError, ValueError, TypeError):
        return False
    first_child = next(iter(tree.root_node.named_children), None)
    return first_child is not None and first_child.type in def_types


def _prev_nonblank_indent(text: str, at: int) -> str:
    for line in reversed(text[:at].splitlines()):
        if line.strip():
            return leading_indent(line)
    return ""


def _next_nonblank_indent(text: str, at: int) -> str | None:
    for line in text[at:].splitlines():
        if line.strip():
            return leading_indent(line)
    return None


def _closed_statement_indents(target: str, at: int, file_path: str) -> list[str]:
    parser = _load_parser(file_path)
    if parser is None or at <= 0:
        return []
    b = at - 1
    while b >= 0 and target[b] in " \t\r\n":
        b -= 1
    if b < 0:
        return []
    raw = target.encode("utf-8")
    byte_at = len(target[:at].encode("utf-8"))
    byte_b = len(target[:b].encode("utf-8"))
    try:
        tree = parser.parse(raw)
    except (OSError, ValueError, TypeError):
        return []
    node = tree.root_node.descendant_for_byte_range(byte_b, byte_b + 1)
    indents: list[str] = []
    cur = node
    while cur is not None:
        if cur.end_byte <= byte_at:
            ls = raw.rfind(b"\n", 0, cur.start_byte) + 1
            le = raw.find(b"\n", cur.start_byte)
            line = raw[ls : len(raw) if le == -1 else le].decode("utf-8", "replace")
            indent = leading_indent(line)
            if not indents or len(indent) < len(indents[-1]):
                indents.append(indent)
        cur = cur.parent
    return indents


def _payload_indent(operator: SemanticOperator, target: str, at: int) -> str:
    payload = operator.text.new_code
    first = next((ln for ln in payload.splitlines() if ln.strip()), "")
    first_token = first.lstrip().split(":")[0].split("(")[0].strip()
    prev_indent = _prev_nonblank_indent(target, at)
    if first_token in _BLOCK_CONTINUATION_TOKENS:
        if not prev_indent:
            return ""
        for line in reversed(target[:at].splitlines()):
            if not line.strip():
                continue
            line_indent = leading_indent(line)
            if len(line_indent) < len(prev_indent):
                return line_indent
        return ""
    if _payload_starts_definition(payload, operator.file_path):
        prefixes = _family_def_prefixes(operator.file_path)
        for line in reversed(target[:at].splitlines()):
            if not line.strip():
                continue
            if line.lstrip().startswith(prefixes):
                return leading_indent(line)
    if at <= 0 or not prev_indent:
        return ""
    payload_indent = first_line_indent(payload)
    pre_lines = [ln for ln in operator.text.pre_context.splitlines() if ln.strip()]
    post_lines = [ln for ln in operator.text.post_context.splitlines() if ln.strip()]
    pre_ctx_indent = first_line_indent(pre_lines[-1]) if pre_lines else None
    post_ctx_indent = first_line_indent(post_lines[0]) if post_lines else None
    if (
        pre_ctx_indent is not None
        and len(payload_indent) < len(pre_ctx_indent)
        and (payload_indent or (post_ctx_indent is not None and not post_ctx_indent))
    ):
        closed = _closed_statement_indents(target, at, operator.file_path)
        outer = [ind for ind in closed if len(ind) < len(prev_indent)]
        if outer:
            next_indent = _next_nonblank_indent(target, at)
            if (
                post_ctx_indent is not None
                and payload_indent == post_ctx_indent
                and next_indent is not None
                and next_indent in outer
            ):
                return next_indent
            if not payload_indent and "" in outer:
                return ""
            return outer[0]
    return prev_indent


#: Direct children of these containers count as statement-level members.
_SCOPE_PARENT_TYPES = frozenset(
    {
        "program",
        "module",
        "translation_unit",
        "source_file",
        "class_body",
        "class_declaration",
        "interface_body",
        "enum_body",
        "block",
        "statement_block",
        "compound_statement",
        "constructor_body",
    }
)

#: R2 named ladder: region containers and enclosing definition nodes across the
#: supported language families (statement → nearest region block → def body).
_REGION_BLOCK_TYPES = frozenset(
    {
        "block",
        "statement_block",
        "compound_statement",
        "class_body",
        "constructor_body",
    }
)
_DEF_NODE_TYPES = frozenset(
    {
        "function_definition",
        "function_declaration",
        "method_definition",
        "method_declaration",
        "constructor_declaration",
        "arrow_function",
        "function_expression",
        "class_declaration",
        "abstract_class_declaration",
        "class_definition",
    }
)

_LABEL_CAP = 200


def _gumtree_tools() -> tuple[Path, Path] | None:
    """``(gumtree directory, java binary)`` from the tools dir, or ``None``.

    Same discovery convention as the existence backends: ``$BACKOPS_TOOLS_DIR``
    or ``~/.local/share/backops-v2-tools``; the bridge lives under
    ``gumtree/<version>/`` with a JDK under ``jdk/``.
    """
    tools = tools_dir()
    if tools is None or not tools.is_dir():
        return None
    gumtree_root = tools / "gumtree"
    if not gumtree_root.is_dir():
        return None
    versions = sorted(p for p in gumtree_root.iterdir() if (p / "classes").is_dir())
    if not versions:
        return None
    java = tools / "jdk" / "bin" / "java"
    if not java.is_file():
        return None
    return versions[-1], java


class _FlatNode:
    """One parsed syntax node as the bridge's flat record."""

    __slots__ = ("parent", "type", "label", "start", "end")

    def __init__(self, parent: int, type_: str, label: str, start: int, end: int):
        self.parent = parent
        self.type = type_
        self.label = label
        self.start = start
        self.end = end


def _parse_flat_nodes(text: str, file_path: str) -> list[_FlatNode] | None:
    """Preorder flat node list with parent indices; ``None`` without a parser."""
    parser = _load_parser(file_path)
    if parser is None:
        return None
    raw_bytes = text.encode("utf-8")
    try:
        tree = parser.parse(raw_bytes)
    except (OSError, ValueError, TypeError):
        return None
    byte_to_char: list[int] | None = None
    if len(raw_bytes) != len(text):
        byte_to_char = [0] * (len(raw_bytes) + 1)
        b_idx = 0
        for c_idx, ch in enumerate(text):
            ch_len = len(ch.encode("utf-8"))
            for k in range(ch_len):
                byte_to_char[b_idx + k] = c_idx
            b_idx += ch_len
        byte_to_char[len(raw_bytes)] = len(text)
    nodes: list[_FlatNode] = []

    def walk(node, parent: int) -> None:
        idx = len(nodes)
        start = (
            byte_to_char[node.start_byte]
            if byte_to_char is not None
            else node.start_byte
        )
        end = byte_to_char[node.end_byte] if byte_to_char is not None else node.end_byte
        label = ""
        if node.child_count == 0:
            raw = text[start:end]
            if "\n" not in raw and len(raw) <= _LABEL_CAP:
                label = raw
        nodes.append(_FlatNode(parent, node.type, label, start, end))
        for child in node.children:
            walk(child, idx)

    walk(tree.root_node, -1)
    return nodes


def _bridge_payload(nodes: list[_FlatNode]) -> list[list]:
    """One tree as ``[parent, type, label, start, length, id]`` records.

    The bridge reads six fields per node; the trailing ``id`` is always
    empty (no stable cross-version node ids exist here).
    """
    return [[n.parent, n.type, n.label, n.start, n.end - n.start, ""] for n in nodes]


def _run_bridge(
    gumtree_dir: Path, java: Path, pairs: list[tuple[list, list]]
) -> list[dict[int, int]] | None:
    """One JVM invocation for all pairs; per pair ``{pre index: post index}``."""
    lines = [json.dumps({"pre": pre, "post": post}) for pre, post in pairs]
    try:
        result = subprocess.run(
            [
                str(java),
                "-cp",
                f"{gumtree_dir}/*:{gumtree_dir / 'classes'}",
                "GumTreeBridge",
            ],
            input="\n".join(lines),
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        log.debug("gumtree bridge invocation failed: {}", exc)
        return None
    mappings: list[dict[int, int]] = []
    for line in result.stdout.strip().splitlines():
        try:
            decoded = json.loads(line)
        except json.JSONDecodeError:
            return None
        mapping: dict[int, int] = {}
        for first, second in decoded.get("mappings", []):
            if isinstance(first, str) and isinstance(second, str):
                try:
                    mapping[int(first.split(":", 1)[1])] = int(second.split(":", 1)[1])
                except (IndexError, ValueError):
                    continue
        mappings.append(mapping)
    return mappings if len(mappings) == len(pairs) else None


def _trim_span(text: str, span: tuple[int, int]) -> tuple[int, int]:
    start, end = span
    while start < end and text[start] in " \t\r\n":
        start += 1
    while end > start and text[end - 1] in " \t\r\n":
        end -= 1
    return start, end


def _payload_within_range(
    preimage: str, operator: SemanticOperator, line_start: int, line_end: int
) -> bool:
    """Whether old_code's stripped run sits inside the frozen line range.

    A repair edit that rewrote ``old_code`` leaves the frozen range stale;
    such operators belong to the text path instead.
    """
    old = stripped_lines(operator.text.old_code.splitlines())
    if not any(old):
        return True  # insert: the payload never located in the pre-image
    lines = preimage.splitlines()
    if line_start < 1 or line_end > len(lines):
        return False
    window = stripped_lines(lines[line_start - 1 : line_end])
    return bool(run_occurrences(old, window))


def _scope_members(nodes: list[_FlatNode]) -> list[int]:
    """Indices of statement-level members (direct children of scope containers)."""
    return [
        idx
        for idx, node in enumerate(nodes)
        if node.parent >= 0 and nodes[node.parent].type in _SCOPE_PARENT_TYPES
    ]


def _member_covering(
    nodes: list[_FlatNode], members: list[int], span: tuple[int, int]
) -> int | None:
    """Smallest statement member fully covering the (trimmed) span."""
    best = None
    for idx in members:
        node = nodes[idx]
        if node.start <= span[0] and node.end >= span[1]:
            if best is None or (node.end - node.start) < (
                nodes[best].end - nodes[best].start
            ):
                best = idx
    return best


def _ladder_levels(nodes: list[_FlatNode], pre_idx: int) -> list[int]:
    """R2 named ladder: [anchor, nearest region block, enclosing def body].

    Walks named structural levels only (no numeric depth limit) and stops at
    the enclosing definition's body so search never leaks into outer scopes.
    """
    levels = [pre_idx]
    nearest_block: int | None = None
    idx = nodes[pre_idx].parent
    while idx >= 0:
        node = nodes[idx]
        parent_type = nodes[node.parent].type if node.parent >= 0 else ""
        if node.type in _REGION_BLOCK_TYPES:
            if nearest_block is None:
                nearest_block = idx
            if parent_type in _DEF_NODE_TYPES:
                levels.append(idx)
                break
        idx = node.parent
    if nearest_block is not None:
        levels.insert(1, nearest_block)
    out: list[int] = []
    for lvl in levels:
        if lvl not in out:
            out.append(lvl)
    return out


def _mapped_ladder(
    nodes: list[_FlatNode], mapping: dict[int, int], idx: int
) -> list[int]:
    """Target node indices along the R2 named ladder, inner → outer."""
    return [mapping[lvl] for lvl in _ladder_levels(nodes, idx) if lvl in mapping]


def _region_line_bounds(
    offsets: list[int], text_len: int, start: int, end: int
) -> tuple[int, int]:
    """Half-open 0-based line range ``[lo, hi)`` overlapping ``[start, end)``."""
    if not offsets or start >= text_len or end <= start:
        return 0, 0
    lo = max(0, bisect_right(offsets, start) - 1)
    hi = bisect_left(offsets, end)
    return lo, max(lo, hi)


def _line_extended_region(target: str, start: int, end: int) -> tuple[int, int]:
    """Whole-line byte span from the line of ``start`` through the line of ``end``."""
    region_start = line_start(target, start)
    anchor = max(start, end - 1) if end > start else start
    region_end = line_end(target, anchor)
    return region_start, region_end


def _match_all_in_region(
    target: str, region: tuple[int, int], old_code: str
) -> list[tuple[int, int]]:
    """Every occurrence of ``old_code`` inside ``region`` (exact first, then stripped)."""
    start, end = region
    if not old_code or start >= end:
        return []
    has_leading_ws = old_code[0] in " \t"
    spans: list[tuple[int, int]] = []
    at = target.find(old_code, start, end)
    while at != -1:
        after = at + len(old_code)
        valid_start = not has_leading_ws or at == 0 or target[at - 1] == "\n"
        valid_end = after == len(target) or target[after] in ("\n", "\r")
        if valid_start and valid_end:
            spans.append((at, after))
        at = target.find(old_code, at + 1, end)
    if spans:
        return spans
    offsets = line_offsets(target)
    lo, hi = _region_line_bounds(offsets, len(target), start, end)
    kept = target.splitlines(keepends=True)
    old_stripped = stripped_lines(old_code.splitlines())
    for i in run_occurrences(old_stripped, stripped_lines(kept)):
        if not (lo <= i and i + len(old_stripped) <= hi):
            continue
        span_start = offsets[i]
        last = i + len(old_stripped) - 1
        span_end = offsets[last] + len(kept[last])
        spans.append((span_start, span_end))
    return spans


def _match_old_in_region(
    target: str, region: tuple[int, int], old_code: str
) -> tuple[int, int] | None:
    """Unique occurrence of ``old_code`` in ``region``; abstain on ambiguity."""
    candidates = _match_all_in_region(target, region, old_code)
    if len(candidates) != 1:
        return None
    return candidates[0]


_COMMENT_MEMBER_TYPES = frozenset({"comment", "line_comment", "block_comment"})


@dataclass(frozen=True)
class _InsertSite:
    """Source insert position: one member gap inside one statement container.

    ``container`` is a pre-image node whose direct children are statement
    members; ``left``/``right`` are the members around the payload's own
    inserted member (``None`` at the container edges).
    """

    container: int
    left: int | None
    right: int | None


def _children(nodes: list[_FlatNode], idx: int) -> list[int]:
    return [j for j, node in enumerate(nodes) if node.parent == idx]


def _node_containing(nodes: list[_FlatNode], probe: int) -> int:
    idx = 0
    while True:
        for child in _children(nodes, idx):
            if nodes[child].start <= probe < nodes[child].end:
                idx = child
                break
        else:
            return idx


def _subtree_has_error(nodes: list[_FlatNode], idx: int) -> bool:
    stack = [idx]
    while stack:
        current = stack.pop()
        if nodes[current].type == "ERROR":
            return True
        stack.extend(_children(nodes, current))
    return False


def _statement_member_at(nodes: list[_FlatNode], probe: int) -> int | None:
    """Chain from ``probe`` up to the direct child of a scope container."""
    idx = _node_containing(nodes, probe)
    while nodes[idx].parent >= 0:
        parent = nodes[idx].parent
        if nodes[parent].type in _SCOPE_PARENT_TYPES:
            return idx
        idx = parent
    return None


def _statement_member_covering(nodes: list[_FlatNode], point: int) -> int | None:
    """Smallest scope-parent child whose span strictly contains ``point``."""
    best = None
    for j, node in enumerate(nodes):
        if node.parent >= 0 and nodes[node.parent].type in _SCOPE_PARENT_TYPES:
            if node.start <= point < node.end and node.end > node.start:
                if best is None or (node.end - node.start) < (
                    nodes[best].end - nodes[best].start
                ):
                    best = j
    return best


def _owning_member_pre(
    pre_nodes: list[_FlatNode], origin_point: int, node_type: str
) -> int | None:
    """Pre-image node of the member a continuation payload attaches to.

    When the anchor point sits inside a member, climb from the covering
    member up to ``node_type``; otherwise take the nearest same-type member
    ending at or before the point.
    """
    cover = _statement_member_covering(pre_nodes, origin_point)
    if cover is not None:
        idx = cover
        while idx >= 0:
            if pre_nodes[idx].type == node_type:
                return idx
            idx = pre_nodes[idx].parent
        return None
    best = None
    for j, node in enumerate(pre_nodes):
        if node.type == node_type and node.end <= origin_point:
            if best is None or node.end > pre_nodes[best].end:
                best = j
    return best


def _pre_node_index(
    pre_nodes: list[_FlatNode], node_type: str, start: int, end: int
) -> int | None:
    for j, node in enumerate(pre_nodes):
        if node.type == node_type and node.start == start and node.end == end:
            return j
    return None


def _source_insert_site(
    preimage: str,
    point: int,
    operator: SemanticOperator,
    pre_nodes: list[_FlatNode],
) -> _InsertSite | None:
    """Structural site of an insert in the source pre-image; ``None`` abstains.

    The payload is parsed into the pre-image at ``point``; the inserted
    member's container and its neighbour members identify the statement gap
    the edit belongs to.  A continuation payload (else/elif/except/finally/
    catch) whose anchor line falls inside a multi-line member moves to the
    gap after that member first — it attaches to the preceding statement
    and never stands alone.  ``None``: the payload joins an expression (a
    list element, a call argument) or does not parse — never a guess.
    """
    payload = operator.text.new_code
    if not payload.strip():
        return None
    if point > 0 and preimage[point - 1] != "\n":
        return None
    first_word = (
        payload.lstrip(" \t\n").split()[0].rstrip(":(").lower()
        if payload.strip()
        else ""
    )
    continuation = first_word in _BLOCK_CONTINUATION_TOKENS
    origin_point = point
    if continuation:
        covering = _statement_member_covering(pre_nodes, point)
        if covering is not None:
            after = min(
                len(preimage),
                line_end(preimage, pre_nodes[covering].end - 1) + 1,
            )
            if after > point:
                point = after
    parse_text = payload
    if (
        point < len(preimage)
        and preimage[point] != "\n"
        and not parse_text.endswith("\n")
    ):
        parse_text += "\n"
    lead = len(parse_text) - len(parse_text.lstrip(" \t\n"))
    probe = point + lead
    modified = preimage[:point] + parse_text + preimage[point:]
    m_nodes = _parse_flat_nodes(modified, operator.file_path)
    if not m_nodes:
        return None
    member = _statement_member_at(m_nodes, probe)
    if member is None:
        return None
    if m_nodes[member].start < point and not continuation:
        return None
    if _subtree_has_error(m_nodes, member):
        return None
    container = m_nodes[member].parent
    shift = len(parse_text)
    payload_end = point + shift
    kids = _children(m_nodes, container)
    if m_nodes[member].start < point:
        # A continuation payload (else/elif/except/finally/catch) attaches
        # to the preceding member, which now contains it in the modified
        # tree; its pre-image span is recovered by shifting the end back.
        left_m = member
        right_m = next(
            (c for c in kids if c != member and m_nodes[c].start >= payload_end),
            None,
        )
    else:
        # Neighbours must sit outside the payload's own span: a multi-line
        # payload contributes member nodes of its own (one per comment
        # line, clause nodes) that have no pre-image counterpart.
        left_m = next(
            (c for c in reversed(kids) if c != member and m_nodes[c].end <= point),
            None,
        )
        right_m = next(
            (c for c in kids if c != member and m_nodes[c].start >= payload_end),
            None,
        )

    def back(start: int, end: int) -> tuple[int, int]:
        return (
            start if start < point else start - shift,
            end if end < point else end - shift,
        )

    def pre_of(m_idx: int | None) -> int | None:
        if m_idx is None:
            return None
        node = m_nodes[m_idx]
        start, end = back(node.start, node.end)
        return _pre_node_index(pre_nodes, node.type, start, end)

    if m_nodes[member].start < point:
        # The continuation's owning member spans the payload; its span in
        # the modified tree cannot be shifted back (the newline ahead of
        # the payload becomes internal), so recover it by type from the
        # member covering the original anchor point.
        left_pre = _owning_member_pre(pre_nodes, origin_point, m_nodes[member].type)
        if left_pre is None:
            return None
    else:
        left_pre = pre_of(left_m)
    right_pre = pre_of(right_m)
    if (left_m is not None and left_pre is None) or (
        right_m is not None and right_pre is None
    ):
        return None
    if left_pre is not None:
        # The insert leaves untouched members in place, so their parent in
        # the pre-image is the container; span bookkeeping would miscount
        # trailing whitespace when the payload sits at a container edge.
        container_pre = pre_nodes[left_pre].parent
    elif right_pre is not None:
        container_pre = pre_nodes[right_pre].parent
    else:
        cont_start, cont_end = back(m_nodes[container].start, m_nodes[container].end)
        container_pre = _pre_node_index(
            pre_nodes, m_nodes[container].type, cont_start, cont_end
        )
    if container_pre is None or container_pre < 0:
        return None
    if pre_nodes[container_pre].type != m_nodes[container].type:
        return None
    if (
        left_pre is not None
        and right_pre is not None
        and pre_nodes[left_pre].parent != pre_nodes[right_pre].parent
    ):
        return None
    return _InsertSite(container=container_pre, left=left_pre, right=right_pre)


def _mapped_container(
    pre_nodes: list[_FlatNode],
    tgt_nodes: list[_FlatNode],
    mapping: dict[int, int],
    container: int,
) -> int | None:
    """Target container of the site: direct mapping, else the body block of
    the nearest mapped ancestor (a definition or statement that owns one)."""
    direct = mapping.get(container)
    if direct is not None:
        return direct
    idx = pre_nodes[container].parent
    while idx >= 0:
        mapped = mapping.get(idx)
        if mapped is not None:
            bodies = [
                c
                for c in _children(tgt_nodes, mapped)
                if tgt_nodes[c].type in _REGION_BLOCK_TYPES
            ]
            return bodies[0] if len(bodies) == 1 else None
        idx = pre_nodes[idx].parent
    return None


class GumTreeLocator:
    """Locate operators via GumTree pre-image↔target mapping; abstains by ``None``."""

    def __init__(
        self,
        project_path: Path | None,
        source_commit: str | None,
        preimage: Callable[[str], str | None] | None = None,
    ) -> None:
        self._project_path = project_path
        self._source_commit = source_commit
        self._ref_blobs: RefBlobCache | None = None
        if project_path is not None and source_commit:
            self._ref_blobs = RefBlobCache(project_path, f"{source_commit}~1")
        self._preimage = preimage if preimage is not None else self._git_preimage
        self._mapping_cache: dict[tuple[str, int], dict[int, int] | None] = {}
        self._tools = _gumtree_tools()
        if self._tools is None:
            log.debug("gumtree bridge unavailable; node-mapping locate disabled")

    @property
    def available(self) -> bool:
        return (
            self._tools is not None
            and self._project_path is not None
            and bool(self._source_commit)
        )

    def _git_preimage(self, file_path: str) -> str | None:
        """Pre-image content of *file_path*; ``None`` when git context is unconfigured."""
        if self._ref_blobs is None:
            return None
        return self._ref_blobs.read(file_path)

    def _mapping(
        self, file_path: str, preimage: str, target: str
    ) -> dict[int, int] | None:
        """GumTree mapping pre-image↔this target content (cached per content)."""
        key = (file_path, hash(target))
        if key in self._mapping_cache:
            return self._mapping_cache[key]
        pre_nodes = _parse_flat_nodes(preimage, file_path)
        tgt_nodes = _parse_flat_nodes(target, file_path)
        mapping: dict[int, int] | None = None
        if pre_nodes and tgt_nodes:
            assert self._tools is not None
            results = _run_bridge(
                self._tools[0],
                self._tools[1],
                [(_bridge_payload(pre_nodes), _bridge_payload(tgt_nodes))],
            )
            if results is not None:
                mapping = results[0]
        self._mapping_cache[key] = mapping
        return mapping

    def resolve(
        self, operator: SemanticOperator, target: str
    ) -> AnchorResolution | None:
        """Node-mapping location for *operator* in *target*; ``None`` abstains."""
        if not self.available or operator.anchor is None:
            return None
        anchor = operator.anchor
        preimage = self._preimage(operator.file_path)
        if preimage is None:
            return None
        if not _payload_within_range(
            preimage, operator, anchor.old_line_start, anchor.old_line_end
        ):
            return None
        pre_nodes = _parse_flat_nodes(preimage, operator.file_path)
        tgt_nodes = _parse_flat_nodes(target, operator.file_path)
        if not pre_nodes or not tgt_nodes:
            return None
        mapping = self._mapping(operator.file_path, preimage, target)
        if not mapping:
            return None

        offsets = line_offsets(preimage)
        members = _scope_members(pre_nodes)

        if operator.op_type == "insert":
            point = insert_line_offset(preimage, offsets, anchor.old_line_start)
            if point is None:
                return None
            return self._resolve_insert(
                operator,
                pre_nodes,
                tgt_nodes,
                mapping,
                point,
                preimage,
                target,
            )
        if operator.op_type not in ("replace", "delete"):
            return None
        span = line_byte_span(
            preimage,
            offsets,
            anchor.old_line_start,
            anchor.old_line_end,
        )
        if span is None:
            return None
        return self._resolve_span(
            operator, pre_nodes, tgt_nodes, mapping, members, span, preimage, target
        )

    def _resolve_insert(
        self,
        operator,
        pre_nodes,
        tgt_nodes,
        mapping,
        point,
        preimage,
        target,
    ) -> AnchorResolution | None:
        site = _source_insert_site(preimage, point, operator, pre_nodes)
        if site is None:
            log.debug(
                "insert payload has no statement-member site on {}",
                operator.file_path,
            )
            return None
        src_container_type = pre_nodes[site.container].type
        expected_container = (
            mapping.get(site.container)
            if mapping.get(site.container) is not None
            else _mapped_container(pre_nodes, tgt_nodes, mapping, site.container)
        )

        def at_member(member: int, after: bool):
            mapped = mapping.get(member)
            if mapped is None or mapped >= len(tgt_nodes):
                return None
            node = tgt_nodes[mapped]
            if node.parent < 0:
                return None
            if expected_container is not None:
                if node.parent != expected_container:
                    return None
            elif tgt_nodes[node.parent].type != src_container_type:
                return None
            if after:
                at = min(
                    len(target),
                    line_end(target, max(node.start, node.end - 1)) + 1,
                )
            else:
                at = target.rfind("\n", 0, node.start) + 1
            indent = self._insert_indent(
                operator, preimage, pre_nodes[member], target, node, at
            )
            return at, indent

        left_mapped = site.left is not None and site.left in mapping
        right_mapped = site.right is not None and site.right in mapping
        if (
            left_mapped
            and right_mapped
            and expected_container is None
            and tgt_nodes[mapping[site.left]].parent
            != tgt_nodes[mapping[site.right]].parent
        ):
            # Both members map but into different containers, and no mapped
            # container can arbitrate which one kept the site.
            log.debug(
                "insert site members map into different containers on {}",
                operator.file_path,
            )
            return None
        for member, after in ((site.left, True), (site.right, False)):
            if member is None:
                continue
            edge = at_member(member, after)
            if edge is not None:
                return AnchorResolution(
                    span=None,
                    insert_at=edge[0],
                    indent=edge[1],
                )
        if site.left is not None and site.right is not None:
            # Interior member gap with no mapped member: no position evidence.
            return None
        container_mapped = _mapped_container(
            pre_nodes, tgt_nodes, mapping, site.container
        )
        if container_mapped is None:
            return None
        node = tgt_nodes[container_mapped]
        if site.right is None:
            # Payload after the container's last member.
            at = min(len(target), line_end(target, max(node.start, node.end - 1)) + 1)
        else:
            # Payload before the container's first member.
            first = next(
                (
                    c
                    for c in _children(tgt_nodes, container_mapped)
                    if tgt_nodes[c].type not in _COMMENT_MEMBER_TYPES
                ),
                None,
            )
            if first is None:
                return None
            at = target.rfind("\n", 0, tgt_nodes[first].start) + 1
        indent = _payload_indent(operator, target, at)
        return AnchorResolution(span=None, insert_at=at, indent=indent)

    @staticmethod
    def _insert_indent(
        operator: SemanticOperator,
        preimage: str,
        pre_node: _FlatNode,
        target: str,
        tgt_node: _FlatNode,
        at: int,
    ) -> str:
        """Target indent for an insert adjacent to a mapped statement node."""
        payload_indent = first_line_indent(operator.text.new_code)
        pre_unit_indent = base_indent(preimage, pre_node.start)
        if payload_indent == pre_unit_indent:
            return base_indent(target, tgt_node.start)
        if not payload_indent and pre_unit_indent:
            post_lines = [
                ln for ln in operator.text.post_context.splitlines() if ln.strip()
            ]
            if not post_lines or first_line_indent(post_lines[0]):
                return base_indent(target, tgt_node.start)
        return _payload_indent(operator, target, at)

    def _resolve_span(
        self,
        operator,
        pre_nodes,
        tgt_nodes,
        mapping,
        members,
        span,
        preimage,
        target,
    ) -> AnchorResolution | None:
        trimmed = _trim_span(preimage, span)
        unit = _member_covering(pre_nodes, members, trimmed)
        if unit is None:
            return None
        old_code = operator.text.old_code.strip("\n")
        for mapped in _mapped_ladder(pre_nodes, mapping, unit):
            node = tgt_nodes[mapped]
            region = _line_extended_region(target, node.start, node.end)
            candidates = _match_all_in_region(target, region, old_code)
            if len(candidates) > 1:
                return None
            if len(candidates) == 1:
                found = candidates[0]
                return AnchorResolution(
                    span=found,
                    insert_at=None,
                    indent=base_indent(target, found[0]),
                )
        return None


__all__ = ["AnchorResolution", "GumTreeLocator"]
