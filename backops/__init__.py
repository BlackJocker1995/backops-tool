"""Backops package marker.

Top-level re-exports for the shared semantic model layer and LLM agents.
"""

from importlib import import_module


_EXPORTS = {
    "BackopsPipeline": ("backops.runner.pipeline", "BackopsPipeline"),
    "CodeSnapshot": ("backops.core.models", "CodeSnapshot"),
    "OperatorExtraction": (
        "backops.core.operator_extraction.extractor",
        "OperatorExtraction",
    ),
    "PatchOutput": ("backops.core.models", "PatchOutput"),
    "SemanticOperator": ("backops.core.models", "SemanticOperator"),
    "ValidationFeedback": ("backops.core.models", "ValidationFeedback"),
}


def __getattr__(name: str):
    # AttributeError (not KeyError) lets ``from backops import <submodule>`` fall
    # back to the import system.
    module_name, attr_name = _EXPORTS.get(name, (None, None))
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


__all__ = list(_EXPORTS)
