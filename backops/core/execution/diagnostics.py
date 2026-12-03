"""Failure-reason collection for operators whose context or old_code do not resolve.

Every check runs independently so repair agents see the full picture: context
presence/ordering/ambiguity, old_code match inside the bounded region, a
delete whose target text is gone from the file, and a move's destination.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from tree_sitter import Parser

from backops.core.execution.context_resolver import ContextResolver
from backops.core.execution.match_normalization import (
    line_number_at,
    line_start,
    next_line_start,
)
from backops.core.execution.tree_sitter_scope import _load_parser
from backops.core.models import FailureReason
from backops.core.logging import CONTEXT_WIDTH, REASON_WIDTH, trunc

if TYPE_CHECKING:
    from backops.core.models import SemanticOperator


def _ast_structure_equal(node_a: object, node_b: object) -> bool:
    """Recursively check if two tree-sitter nodes have identical structure.

    Same node type, same child count, recursively. Only leaf token text
    may differ.
    """
    if not hasattr(node_a, "type") or not hasattr(node_b, "type"):
        return False
    if node_a.type != node_b.type:  # type: ignore[attr-defined]
        return False
    children_a = list(node_a.children)  # type: ignore[attr-defined]
    children_b = list(node_b.children)  # type: ignore[attr-defined]
    if len(children_a) != len(children_b):
        return False
    if not children_a:
        return True
    return all(_ast_structure_equal(ca, cb) for ca, cb in zip(children_a, children_b))


def _ast_leaf_tokens(node: object) -> list[tuple[str, str]]:
    """Extract (node_type, text) pairs for all leaf nodes in AST order."""
    if not hasattr(node, "children"):
        return []
    children = list(node.children)  # type: ignore[attr-defined]
    if not children:
        return [
            (
                node.type,
                node.text.decode() if hasattr(node.text, "decode") else str(node.text),
            )
        ]  # type: ignore[attr-defined]
    result: list[tuple[str, str]] = []
    for child in children:
        result.extend(_ast_leaf_tokens(child))
    return result


def check_ast_equivalence(
    old_code: str,
    region_text: str,
    file_path: str,
    parser: Parser | None = None,
) -> list[dict[str, str]] | None:
    """Check if old_code and the closest AST-equivalent snippet differ only in leaf tokens.

    Returns a list of {old, new} token diffs if AST is structurally equivalent
    but text differs, or None if AST structures are not equivalent. Callers
    that scan many snippets against one file may pass the parser loaded for
    *file_path* to reuse it instead of loading one per call.
    """
    if parser is None:
        parser = _load_parser(file_path)
    if parser is None:
        return None
    try:
        old_tree = parser.parse(old_code.encode())
        region_tree = parser.parse(region_text.encode())
    except Exception:
        return None
    old_root = old_tree.root_node
    region_root = region_tree.root_node
    if not _ast_structure_equal(old_root, region_root):
        return None
    old_tokens = _ast_leaf_tokens(old_root)
    region_tokens = _ast_leaf_tokens(region_root)
    if len(old_tokens) != len(region_tokens):
        return None
    diffs: list[dict[str, str]] = []
    for (_, ov), (_, rv) in zip(old_tokens, region_tokens):
        if ov != rv:
            diffs.append({"old": ov, "new": rv})
    return diffs if diffs else None


def excerpt_text(text: str, max_lines: int = 3) -> str:
    lines = text.splitlines()
    if not lines:
        return "<empty>"
    excerpt = lines[:max_lines]
    if len(lines) > max_lines:
        excerpt.append("...")
    return "\n".join(f"    {line}" for line in excerpt)


class DiagnosticsReporter:
    """Collect structured failure reasons for an operator against file content."""

    def __init__(self, context_resolver: ContextResolver) -> None:
        self._context_resolver = context_resolver

    def collect_failure_reasons(
        self,
        operator: SemanticOperator,
        file_content: str | None,
    ) -> list[FailureReason]:
        """Explain why a replace/delete/insert, or a move's origin, did not resolve.

        Read-only: inspects the operator and file content, never modifies them.
        """
        if file_content is None:
            return [
                FailureReason(
                    reason_type="file_missing",
                    detail=f"target file missing: {operator.file_path}",
                )
            ]

        reasons: list[FailureReason] = []
        pre, post = self._context_resolver.resolution_context_pair(operator)

        context_reason = self.check_context_failure(file_content, operator, pre, post)
        if context_reason is not None:
            reasons.append(context_reason)

        if context_reason is None:
            if not (pre and post):
                missing, present = (
                    ("post_context", pre) if pre else ("pre_context", post)
                )
                reasons.append(
                    FailureReason(
                        reason_type="context_not_found",
                        detail=(
                            f"{operator.op_type} needs a {missing}; only "
                            f"{trunc(present, CONTEXT_WIDTH)!r} is present"
                        ),
                    )
                )
            elif operator.op_type != "insert":
                code_reason = self.check_old_code_failure(
                    file_content, operator, pre, post
                )
                if code_reason is not None:
                    reasons.append(code_reason)

        # Only when the region itself cannot be located: an old_code mismatch
        # inside a located region is repairable drift, not an absent target.
        if operator.op_type == "delete" and context_reason is not None:
            old_code = operator.text.old_code.strip()
            if old_code and old_code not in file_content:
                stripped_lines = {
                    line.strip() for line in old_code.splitlines() if line.strip()
                }
                file_lines = {
                    line.strip() for line in file_content.splitlines() if line.strip()
                }
                if not stripped_lines.issubset(file_lines):
                    reasons.append(
                        FailureReason(
                            reason_type="delete_target_absent",
                            detail=(
                                f"delete target code not present in target file "
                                f"(old_code snippet: {trunc(old_code, REASON_WIDTH)!r})"
                            ),
                        )
                    )

        return reasons

    def check_context_failure(
        self,
        content: str,
        operator: SemanticOperator,
        resolution_pre: str,
        resolution_post: str,
    ) -> FailureReason | None:
        """Check context matching and return a failure reason if context don't resolve.

        Whichever context the operator carries (pre, post, or both) must match
        the file; when both are present they must also form a valid pair.
        """
        if not resolution_pre and not resolution_post:
            pre_snippet = trunc(operator.text.pre_context, CONTEXT_WIDTH)
            post_snippet = trunc(operator.text.post_context, CONTEXT_WIDTH)
            return FailureReason(
                reason_type="context_not_found",
                detail=(
                    f"{operator.op_type} operator has no context "
                    f"(pre_context={pre_snippet!r}, post_context={post_snippet!r})"
                ),
            )

        pre_matches = (
            list(re.finditer(re.escape(resolution_pre), content))
            if resolution_pre
            else []
        )
        post_matches = (
            list(re.finditer(re.escape(resolution_post), content))
            if resolution_post
            else []
        )

        missing_pre = bool(resolution_pre) and not pre_matches
        missing_post = bool(resolution_post) and not post_matches

        if missing_pre or missing_post:
            pre_snippet = trunc(resolution_pre, CONTEXT_WIDTH)
            post_snippet = trunc(resolution_post, CONTEXT_WIDTH)

            # A file line with the same AST shape as a missing context (only
            # leaf tokens differ) means the location is structurally right.
            # A single file line is one statement, so it can only be
            # structurally equivalent to a single-line context; multi-line
            # contexts never match in the per-line scan below.
            contexts = [
                stripped
                for context in (
                    resolution_pre if missing_pre else "",
                    resolution_post if missing_post else "",
                )
                if (stripped := context.strip()) and "\n" not in stripped
            ]
            ast_diff: list[dict[str, str]] | None = None
            parser = _load_parser(operator.file_path) if contexts else None
            for context in contexts:
                for line in content.splitlines():
                    ast_diff = check_ast_equivalence(
                        context, line, operator.file_path, parser=parser
                    )
                    if ast_diff is not None:
                        break
                if ast_diff is not None:
                    break
            missing_which = ",".join(
                name
                for name, missing in (("pre", missing_pre), ("post", missing_post))
                if missing
            )

            if ast_diff is not None:
                return FailureReason(
                    reason_type="context_mismatch",
                    detail=(
                        f"{operator.op_type} context mismatch "
                        f"[missing={missing_which}] but AST structure equivalent "
                        f"(pre={pre_snippet!r} matches={len(pre_matches)}, "
                        f"post={post_snippet!r} matches={len(post_matches)})"
                    ),
                    ast_diff_tokens=ast_diff,
                )

            return FailureReason(
                reason_type="context_not_found",
                detail=(
                    f"{operator.op_type} context not found "
                    f"[missing={missing_which}]: "
                    f"pre={pre_snippet!r} matches={len(pre_matches)}, "
                    f"post={post_snippet!r} matches={len(post_matches)}"
                ),
            )

        if (
            resolution_pre
            and resolution_post
            and not _has_valid_pair(content, pre_matches, post_matches)
        ):
            return FailureReason(
                reason_type="context_not_found",
                detail=(
                    f"{operator.op_type} context found but no valid pair "
                    f"(post appears before pre or overlaps)"
                ),
            )

        if len(pre_matches) > 1 or len(post_matches) > 1:
            pre_lines = [line_number_at(content, m.start()) for m in pre_matches]
            post_lines = [line_number_at(content, m.start()) for m in post_matches]
            pre_snippet = trunc(resolution_pre, CONTEXT_WIDTH)
            post_snippet = trunc(resolution_post, CONTEXT_WIDTH)
            return FailureReason(
                reason_type="context_ambiguous",
                detail=(
                    f"multiple context matches for {operator.op_type}: "
                    f"pre={len(pre_matches)} (lines {pre_lines}) "
                    f"post={len(post_matches)} (lines {post_lines}) "
                    f"(pre={pre_snippet!r}, post={post_snippet!r})"
                ),
            )

        return None

    def check_dest_context_failure(
        self, content: str, operator: SemanticOperator
    ) -> FailureReason:
        """Explain why a move's destination context bracket no region."""
        dest_pre, dest_post = self._context_resolver.dest_resolution_context_pair(
            operator
        )
        pre_snippet = trunc(dest_pre, CONTEXT_WIDTH)
        post_snippet = trunc(dest_post, CONTEXT_WIDTH)
        if not (dest_pre and dest_post):
            return FailureReason(
                reason_type="dest_context_not_found",
                detail=(
                    "move needs both destination context "
                    f"(dest_pre_context={pre_snippet!r}, dest_post_context={post_snippet!r})"
                ),
            )

        pre_matches = list(re.finditer(re.escape(dest_pre), content))
        post_matches = list(re.finditer(re.escape(dest_post), content))
        counts = (
            f"dest_pre={pre_snippet!r} matches={len(pre_matches)}, "
            f"dest_post={post_snippet!r} matches={len(post_matches)}"
        )
        if pre_matches and post_matches:
            detail = f"move destination context found but no valid pair (dest_post never follows dest_pre): {counts}"
        else:
            missing = ",".join(
                name
                for name, matches in (
                    ("dest_pre", pre_matches),
                    ("dest_post", post_matches),
                )
                if not matches
            )
            detail = f"move destination context not found [missing={missing}]: {counts}"
        return FailureReason(
            reason_type="dest_context_not_found",
            detail=detail,
        )

    @staticmethod
    def dest_inside_origin_reason(
        content: str, origin: tuple[int, int], insert_at: int
    ) -> FailureReason:
        first = line_number_at(content, origin[0])
        last = line_number_at(content, max(origin[0], origin[1] - 1))
        return FailureReason(
            reason_type="dest_inside_origin",
            detail=(
                f"move destination (line {line_number_at(content, insert_at)}) lies inside "
                f"the moved block (lines {first}-{last}); the destination context must "
                "bracket a point outside it"
            ),
            region_content=excerpt_text(content[origin[0] : origin[1]], 10),
        )

    def check_old_code_failure(
        self,
        content: str,
        operator: SemanticOperator,
        resolution_pre: str,
        resolution_post: str,
    ) -> FailureReason | None:
        """Check old_code matching in the bounded region and return failure reason."""
        bounded = self._context_resolver.locate_bounded_region(
            content,
            operator,
            pre_context=resolution_pre,
            post_context=resolution_post,
        )
        if bounded is None:
            return None

        bounded_text = content[bounded[0] : bounded[1]]
        old_code = operator.text.old_code.strip()
        if not old_code or old_code in bounded_text:
            return None

        ast_diff = check_ast_equivalence(old_code, bounded_text, operator.file_path)
        if ast_diff is not None:
            return FailureReason(
                reason_type="old_code_mismatch",
                detail="old_code text mismatch but AST structure equivalent",
                ast_diff_tokens=ast_diff,
                region_content=excerpt_text(bounded_text, 10),
            )

        return FailureReason(
            reason_type="old_code_ast_mismatch",
            detail="old_code text and AST both mismatched in bounded region",
            region_content=excerpt_text(bounded_text, 10),
        )


def _has_valid_pair(
    content: str, pre_matches: list[re.Match[str]], post_matches: list[re.Match[str]]
) -> bool:
    return any(
        next_line_start(content, pre_m.end()) <= line_start(content, post_m.start())
        for pre_m in pre_matches
        for post_m in post_matches
    )


__all__ = ["DiagnosticsReporter", "excerpt_text"]
