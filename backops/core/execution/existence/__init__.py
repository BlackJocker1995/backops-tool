"""Existence check: language-frontend differential checks for edited files."""

from backops.core.execution.existence.backends import (
    BuildContextUnavailable,
    CheckerError,
    CheckerCrashError,
)
from backops.core.execution.existence.check import (
    ExistenceCheck,
    ProjectOverlay,
    Violation,
    overlay_file,
)

__all__ = [
    "BuildContextUnavailable",
    "CheckerError",
    "CheckerCrashError",
    "ExistenceCheck",
    "ProjectOverlay",
    "Violation",
    "overlay_file",
]
