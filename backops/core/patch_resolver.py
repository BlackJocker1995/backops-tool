"""Resolve the source patch for a backport target.

The implementation lives in :mod:`shared.patch.source_patch`, which the
baseline runners import as well. This module keeps the
``backops.core.patch_resolver`` import path.
"""

from __future__ import annotations

from shared.patch.source_patch import (
    filter_excluded_files,
    is_non_source_file,
    is_test_file,
    resolve_source_patch,
    should_drop_file,
    strip_commit_header,
)

__all__ = [
    "filter_excluded_files",
    "is_non_source_file",
    "is_test_file",
    "resolve_source_patch",
    "should_drop_file",
    "strip_commit_header",
]
