"""Shared definition node selection used by GumTree locate."""

from backops.core.languages import profile_for_path


def _def_node_types(file_path: str) -> frozenset[str]:
    profile = profile_for_path(file_path)
    if profile is None:
        return frozenset()
    types = set(profile.top_level_def_nodes)
    if profile.family == "java":
        types |= {"method_declaration", "constructor_declaration"}
    elif profile.family in ("javascript", "typescript"):
        types |= {"method_definition"}
    return frozenset(types)
