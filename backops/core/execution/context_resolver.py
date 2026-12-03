"""Context and span resolution for operator application.

``ContextResolver`` answers "where in the file does this operator apply?":
a unique region bracketed by a ``pre_context``/``post_context`` pair
(replace/delete, both regions of a move) or a unique two-sided insertion point
(insert).  Matching is exact text; ambiguous or single-sided contexts abstain
so later locate layers or repair can handle them.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from backops.core.execution.match_normalization import (
    line_start,
    next_line_start,
)
from backops.core.logging import CONTEXT_WIDTH, flat

if TYPE_CHECKING:
    from backops.core.models import SemanticOperator

LineRange = tuple[int, int]


@dataclass(frozen=True)
class _Match:
    start: int
    end: int


def effective_post_context(post_context: str, new_code: str) -> str:
    post_lines = [line.rstrip() for line in post_context.splitlines() if line.strip()]
    new_lines = [line.rstrip() for line in new_code.splitlines() if line.strip()]

    while post_lines and new_lines and post_lines[0].strip() == new_lines[0].strip():
        post_lines.pop(0)
        new_lines.pop(0)

    return "\n".join(post_lines).strip()


def effective_pre_context(pre_context: str, new_code: str) -> str:
    pre_lines = [line.rstrip() for line in pre_context.splitlines() if line.strip()]
    new_lines = [line.rstrip() for line in new_code.splitlines() if line.strip()]

    while pre_lines and new_lines and pre_lines[-1].strip() == new_lines[0].strip():
        pre_lines.pop()
        new_lines.pop(0)

    return "\n".join(pre_lines).strip()


class ContextResolver:
    """Resolve the file span / insert point an operator applies to."""

    def __init__(
        self,
        *,
        trace: Callable[..., None] | None = None,
    ) -> None:
        self._trace = trace if trace is not None else (lambda *a, **k: None)

    @staticmethod
    def resolution_context_pair(operator: SemanticOperator) -> tuple[str, str]:
        """The operator's ``(pre_context, post_context)``, stripped."""
        return operator.text.pre_context.strip(), operator.text.post_context.strip()

    @staticmethod
    def dest_resolution_context_pair(operator: SemanticOperator) -> tuple[str, str]:
        """A move's ``(dest_pre_context, dest_post_context)``, stripped; empty for other ops."""
        if operator.op_type != "move":
            return "", ""
        return (
            operator.dest_pre_context.strip(),  # type: ignore[attr-defined]
            operator.dest_post_context.strip(),  # type: ignore[attr-defined]
        )

    def locate_bounded_region(
        self,
        content: str,
        operator: SemanticOperator,
        *,
        pre_context: str,
        post_context: str,
        match_old_code: bool = True,
    ) -> tuple[int, int] | None:
        """Return the unique region between ``pre_context`` and ``post_context``.

        Candidate regions run from the line after a pre match to the start of
        the line of a later post match.  With ``match_old_code`` a region
        containing the operator's ``old_code`` verbatim is preferred.  Exactly
        one candidate must remain; otherwise ``None`` is returned.
        ``match_old_code=False`` is for a move's destination, where the block
        is not present.
        """
        pre = pre_context.strip("\n")
        post = post_context.strip("\n")
        if not pre or not post:
            return None

        pre_matches = list(re.finditer(re.escape(pre), content))
        post_matches = list(re.finditer(re.escape(post), content))
        self._trace(
            "bounded-search pre_matches={} post_matches={} pre='{}' post='{}'",
            len(pre_matches),
            len(post_matches),
            flat(pre, CONTEXT_WIDTH),
            flat(post, CONTEXT_WIDTH),
        )
        candidates: list[tuple[int, int]] = []
        for pre_match in pre_matches:
            region_start = next_line_start(content, pre_match.end())
            for post_match in post_matches:
                region_end = line_start(content, post_match.start())
                if region_start <= region_end:
                    candidates.append((region_start, region_end))
        if not candidates:
            self._trace("bounded-search no candidate")
            return None

        old_code = operator.text.old_code.strip() if match_old_code else ""
        if old_code:
            containing = [c for c in candidates if old_code in content[c[0] : c[1]]]
            if containing:
                candidates = containing
        if len(candidates) != 1:
            self._trace(
                "bounded-search {} candidate(s); a unique region is required",
                len(candidates),
            )
            return None
        self._trace(
            "bounded-search selected start={} end={}",
            candidates[0][0],
            candidates[0][1],
        )
        return candidates[0]

    def locate_insert_context(
        self,
        content: str,
        *,
        pre_context: str,
        post_context: str,
    ) -> _Match | None:
        self._trace(
            "insert-context pre='{}' post='{}'",
            flat(pre_context, CONTEXT_WIDTH),
            flat(post_context, CONTEXT_WIDTH),
        )
        if not (pre_context and post_context):
            self._trace(
                "insert-context single-sided context not accepted pre='{}' post='{}'",
                flat(pre_context, CONTEXT_WIDTH),
                flat(post_context, CONTEXT_WIDTH),
            )
            return None

        exact_pre_matches = list(re.finditer(re.escape(pre_context), content))
        exact_post_matches = list(re.finditer(re.escape(post_context), content))
        self._trace(
            "insert-context exact pre_matches={} post_matches={}",
            len(exact_pre_matches),
            len(exact_post_matches),
        )

        if exact_pre_matches and exact_post_matches:
            best_exact = self.choose_insert_pair(
                content,
                exact_pre_matches,
                exact_post_matches,
            )
            if best_exact is not None:
                self._trace(
                    "insert-context pair selected start={} end={}",
                    best_exact.start,
                    best_exact.end,
                )
                return best_exact
            self._trace("insert-context pair search failed despite exact context hits")

        return None

    @staticmethod
    def choose_insert_pair(
        content: str,
        pre_matches: list[re.Match[str]],
        post_matches: list[re.Match[str]],
    ) -> _Match | None:
        """Insertion point when ``pre_matches`` and ``post_matches`` form one pair."""
        pairs: list[tuple[int, int]] = []
        for pre_match in pre_matches:
            pre_end = next_line_start(content, pre_match.end())
            for post_match in post_matches:
                post_start = line_start(content, post_match.start())
                if pre_end <= post_start:
                    pairs.append((pre_end, post_start))

        if len(pairs) != 1:
            return None
        point = pairs[0][0]
        return _Match(start=point, end=point)
