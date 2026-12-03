"""Operator extraction: split a patch diff into text operators."""

from backops.core.operator_extraction.operator_builder import build_operators
from backops.core.operator_extraction.extractor import OperatorExtractor

__all__ = ["OperatorExtractor", "build_operators"]
