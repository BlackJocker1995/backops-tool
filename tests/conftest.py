"""Pytest configuration and fixtures."""

import pytest
from pathlib import Path


@pytest.fixture
def workspace_dir() -> Path:
    """Get the workspace directory."""
    return Path(__file__).parent.parent / "workspace"


@pytest.fixture
def instances_dir(workspace_dir: Path) -> Path:
    """Get the instances directory."""
    return workspace_dir / "instances"


@pytest.fixture
def patches_dir(workspace_dir: Path) -> Path:
    """Get the patches directory."""
    return workspace_dir / "patches"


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
