"""Operator dependency ordering (in-file and cross-file topological sort).

Operators are chain-applied per file group in list order.  When operators
are coupled — one defines a name another uses — the definition must apply
first.  A dependency edge ``A -> B`` means "A before B".

Edge channels (applied both within each file group and across file groups):

* def -> use: B's ``new_code`` references a name A's ``new_code`` defines.
* removal: A is a delete whose ``old_code`` mentions a name B redefines
  under the same name (the name is also in B's ``old_code``).  A signature
  change applied while the stale use still exists would break it; renames
  never fire, so rename chains keep their order.
* remove-def after remove-use: A deletes a name's definition and B drops a
  use of it (in B's ``old_code`` but not its ``new_code``) — B goes first.

Names come from ``definition_extraction.ts_extract_defined_names`` /
``ts_extract_referenced_identifiers`` (Python, Java, JavaScript,
TypeScript, C).  Header groups (``.h``/``.hh``/``.hpp``/``.hxx``) always
precede non-header groups; within each bucket, file groups and in-file
operators are ordered by Tarjan SCC condensation + stable Kahn topological
sort, preserving physical order inside cycles and between unrelated nodes.
"""

from __future__ import annotations

from loguru import logger

from backops.core.execution.definition_extraction import (
    ts_extract_defined_names,
    ts_extract_referenced_identifiers,
)
from backops.core.models import SemanticOperator

log = logger.bind(component="DepOrder")


def _defs(code: str, file_path: str) -> set[str]:
    if not code.strip():
        return set()
    return set(ts_extract_defined_names(code, file_path))


def _refs(code: str, file_path: str) -> set[str]:
    if not code.strip():
        return set()
    return set(ts_extract_referenced_identifiers(code, file_path))


def _is_delete(op: SemanticOperator) -> bool:
    return getattr(op, "op_type", "") == "delete"


def _op_exports(op: SemanticOperator) -> set[str]:
    """Names defined by an operator's ``new_code``."""
    return _defs(op.text.new_code, op.file_path)


def _op_imports(op: SemanticOperator) -> set[str]:
    """Names referenced by an operator's ``new_code``."""
    return _refs(op.text.new_code, op.file_path)


def _op_old_refs(op: SemanticOperator) -> set[str]:
    """Names present in an operator's pre-edit state (``old_code``): references plus definitions."""
    return _refs(op.text.old_code, op.file_path) | _defs(op.text.old_code, op.file_path)


def _op_removals(op: SemanticOperator) -> set[str]:
    """Names a delete operator removes (references plus definitions in ``old_code``).

    Scoped to deletes: a replace's old references are replaced, not removed,
    and counting them would order rename chains backwards.
    """
    if not _is_delete(op):
        return set()
    return _op_old_refs(op)


def _op_removed_defs(op: SemanticOperator) -> set[str]:
    """Names whose definition a delete operator removes."""
    if not _is_delete(op):
        return set()
    return _defs(op.text.old_code, op.file_path)


def _tarjan_sccs(count: int, edges: dict[int, list[int]]) -> list[list[int]]:
    """Return strongly connected components as sorted local-index lists."""
    index = 0
    indices = [-1] * count
    lowlink = [0] * count
    on_stack = [False] * count
    stack: list[int] = []
    sccs: list[list[int]] = []

    def strongconnect(node: int) -> None:
        nonlocal index
        indices[node] = lowlink[node] = index
        index += 1
        stack.append(node)
        on_stack[node] = True
        for nxt in edges.get(node, ()):
            if indices[nxt] == -1:
                strongconnect(nxt)
                lowlink[node] = min(lowlink[node], lowlink[nxt])
            elif on_stack[nxt]:
                lowlink[node] = min(lowlink[node], indices[nxt])
        if lowlink[node] == indices[node]:
            component: list[int] = []
            while True:
                member = stack.pop()
                on_stack[member] = False
                component.append(member)
                if member == node:
                    break
            sccs.append(sorted(component))

    for node in range(count):
        if indices[node] == -1:
            strongconnect(node)
    return sccs


def _topo_sort(
    count: int,
    edges: dict[int, list[int]],
    *,
    unit: str = "operator(s)",
) -> list[int]:
    """Stable SCC-condensed topological sort over local indices.

    *edges[src]* lists nodes that must follow *src*.  Strongly connected
    components keep ascending physical index order internally, and acyclic
    components are emitted in Kahn order with smallest-index tie-breaking so
    downstream consumers still follow a cycle.
    """
    if count <= 1:
        return list(range(count))

    sccs = _tarjan_sccs(count, edges)
    cycle_sizes = [len(scc) for scc in sccs if len(scc) > 1]
    if cycle_sizes:
        log.warning(
            "dependency cycle among {} {}; keeping physical order within cycle",
            sum(cycle_sizes),
            unit,
        )

    comp_of = {node: cid for cid, scc in enumerate(sccs) for node in scc}
    comp_count = len(sccs)
    comp_edges: dict[int, set[int]] = {cid: set() for cid in range(comp_count)}
    indegree: dict[int, int] = {cid: 0 for cid in range(comp_count)}
    for src, dsts in edges.items():
        comp_src = comp_of[src]
        for dst in dsts:
            comp_dst = comp_of[dst]
            if comp_src != comp_dst and comp_dst not in comp_edges[comp_src]:
                comp_edges[comp_src].add(comp_dst)
                indegree[comp_dst] += 1

    result: list[int] = []
    remaining = set(range(comp_count))
    while remaining:
        ready = sorted(
            (cid for cid in remaining if indegree[cid] == 0),
            key=lambda cid: sccs[cid][0],
        )
        for cid in ready:
            result.extend(sccs[cid])
            remaining.discard(cid)
            for comp_dst in comp_edges[cid]:
                indegree[comp_dst] -= 1
    return result


def _edges_from_symbol_sets(
    exports: list[set[str]],
    imports: list[set[str]],
    removals: list[set[str]],
    removed_defs: list[set[str]],
    old_refs: list[set[str]],
) -> dict[int, list[int]]:
    """Build directed dependency edges from per-node symbol sets."""
    count = len(exports)
    edges: dict[int, set[int]] = {i: set() for i in range(count)}
    for src in range(count):
        for dst in range(count):
            if dst == src:
                continue
            if exports[src] & imports[dst]:
                edges[src].add(dst)
            hit = removals[src] & exports[dst]
            if hit and old_refs[dst]:
                hit &= old_refs[dst]
            if hit:
                edges[src].add(dst)
            if (old_refs[dst] - imports[dst]) & removed_defs[src]:
                edges[dst].add(src)
    return {src: sorted(dsts) for src, dsts in edges.items()}


def _dependency_edges(operators: list[SemanticOperator]) -> dict[int, list[int]]:
    """Edge set within one file group, over local indices.

    ``edges[src]`` lists the local indices that must follow *src*.
    """
    return _edges_from_symbol_sets(
        exports=[_op_exports(op) for op in operators],
        imports=[_op_imports(op) for op in operators],
        removals=[_op_removals(op) for op in operators],
        removed_defs=[_op_removed_defs(op) for op in operators],
        old_refs=[_op_old_refs(op) for op in operators],
    )


def _group_dependency_edges(
    groups: list[list[SemanticOperator]],
) -> dict[int, list[int]]:
    """Edge set across file groups, over local group indices."""
    return _edges_from_symbol_sets(
        exports=[set().union(*(_op_exports(op) for op in g)) for g in groups],
        imports=[set().union(*(_op_imports(op) for op in g)) for g in groups],
        removals=[set().union(*(_op_removals(op) for op in g)) for g in groups],
        removed_defs=[set().union(*(_op_removed_defs(op) for op in g)) for g in groups],
        old_refs=[set().union(*(_op_old_refs(op) for op in g)) for g in groups],
    )


_HEADER_EXTS = (".h", ".hh", ".hpp", ".hxx")


def _is_header_path(file_path: str) -> bool:
    return file_path.lower().endswith(_HEADER_EXTS)


def build_dependency_order(
    operators: list[SemanticOperator],
) -> list[SemanticOperator]:
    """Reorder *operators* so headers precede sources and definitions precede uses.

    Partitions once via :func:`group_by_file` into header groups
    (``.h``/``.hpp``/...) and non-header groups.  Within each bucket, file
    groups are topologically ordered by cross-file dependency edges and each
    group's operators are topologically ordered so definitions precede uses.
    Operators in a language without a name extractor get no edges and keep
    physical order.

    Raises ``ValueError`` if the same operator object appears twice.
    """
    if len(operators) <= 1:
        return list(operators)
    if len({id(o) for o in operators}) != len(operators):
        raise ValueError("operators list contains duplicate object references")

    file_groups = group_by_file(operators)
    header_groups = [g for g in file_groups if _is_header_path(g[0].file_path)]
    source_groups = [g for g in file_groups if not _is_header_path(g[0].file_path)]

    ordered_groups: list[list[SemanticOperator]] = []
    for bucket in (header_groups, source_groups):
        if len(bucket) <= 1:
            ordered_groups.extend(bucket)
            continue
        group_order = _topo_sort(
            len(bucket),
            _group_dependency_edges(bucket),
            unit="file group(s)",
        )
        ordered_groups.extend(bucket[i] for i in group_order)

    ordered: list[SemanticOperator] = []
    moved = 0
    for group in ordered_groups:
        sorted_group = [
            group[i] for i in _topo_sort(len(group), _dependency_edges(group))
        ]
        moved += sum(1 for a, b in zip(group, sorted_group) if a is not b)
        ordered.extend(sorted_group)

    if moved or [g[0].file_path for g in ordered_groups] != [
        g[0].file_path for g in file_groups
    ]:
        log.debug("reordered {} operator(s) by dependency graph", moved)
    return ordered


def group_by_file(
    operators: list[SemanticOperator],
) -> list[list[SemanticOperator]]:
    """Partition *operators* into one group per file.

    Groups follow first-appearance file order and members keep input order,
    so run :func:`build_dependency_order` first.
    """
    groups: dict[str, list[SemanticOperator]] = {}
    for op in operators:
        groups.setdefault(op.file_path, []).append(op)
    return list(groups.values())


__all__ = ["build_dependency_order", "group_by_file"]
