"""Backops core package marker.

Core model exports for downstream planning phases.
"""

from importlib import import_module


_EXPORTS = {
    "CodeSnapshot": ("backops.core.models", "CodeSnapshot"),
    "Executor": ("backops.core.execution.executor", "Executor"),
    "OperatorExtraction": (
        "backops.core.operator_extraction.extractor",
        "OperatorExtraction",
    ),
    "PatchOutput": ("backops.core.models", "PatchOutput"),
    "SemanticOperator": ("backops.core.models", "SemanticOperator"),
    "ValidationFeedback": ("backops.core.models", "ValidationFeedback"),
}


def __getattr__(name: str):
    module_name, attr_name = _EXPORTS[name]
    module = import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


__all__ = list(_EXPORTS)
