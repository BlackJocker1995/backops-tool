"""Pytest configuration and fixtures."""

import pytest
from pathlib import Path


@pytest.fixture
def kernel_tree(tmp_path: Path) -> Path:
    """Minimal Linux kernel structural fixture: the marker files
    `require_linux_kernel_tree` checks, and nothing more (not a
    configurable or compilable kernel)."""
    for rel in (
        "Makefile",
        "Kconfig",
        "Kbuild",
        "scripts/Makefile.build",
        "scripts/Kbuild.include",
        "init/main.c",
        "include/linux/kernel.h",
    ):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
    return tmp_path
