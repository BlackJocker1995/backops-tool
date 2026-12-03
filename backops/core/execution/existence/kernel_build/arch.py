"""Kernel SRCARCH knowledge shared by the Kbuild environment preparation and
the object compile gate: cross-compile prefixes, per-arch environment, and the
per-compiler output directories."""

from __future__ import annotations

import shutil
from pathlib import Path

# Map a kernel SRCARCH to its GNU cross-compile prefix. x86 compiles on the
# host with no prefix; every other arch needs a target-tripled gcc, which the
# host may not have installed.
CROSS_COMPILE_PREFIX: dict[str, str] = {
    "arm64": "aarch64-linux-gnu-",
    "arm": "arm-linux-gnueabihf-",
    "loongarch": "loongarch64-linux-gnu-",
    "mips": "mips-linux-gnu-",
    "powerpc": "powerpc-linux-gnu-",
    "riscv": "riscv64-linux-gnu-",
    "s390": "s390x-linux-gnu-",
}

#: Compilers with their own Kbuild output directory per arch.
COMPILERS = ("clang", "gcc")


def cross_compile_available(arch: str) -> str | None:
    """Return the CROSS_COMPILE prefix for *arch* if its gcc is installed.

    Returns ``""`` for x86 (host gcc, no prefix) or an arch this table does
    not model (let make decide rather than fail-open on the unknown).
    Returns ``None`` only when a specific cross toolchain is known-required
    and its ``gcc`` is not on PATH — the caller's real absent-toolchain signal.
    """
    if arch in ("x86", "x86_64"):
        return ""
    prefix = CROSS_COMPILE_PREFIX.get(arch)
    if prefix is None:
        return ""
    if shutil.which(f"{prefix}gcc") is None:
        return None
    return prefix


def kbuild_env(arch: str, compiler: str) -> dict[str, str]:
    """The ``ARCH``/``CROSS_COMPILE`` environment overrides for a kbuild
    invocation targeting *arch* with *compiler*.

    clang targets a foreign arch through its own ``--target`` flag (kbuild
    derives it from ``ARCH`` under ``LLVM=1``), so only gcc carries
    ``CROSS_COMPILE``; ``None`` from :func:`cross_compile_available` is passed
    through so the caller sees the absent-toolchain signal.
    """
    env: dict[str, str] = {"ARCH": arch}
    if compiler == "gcc":
        cross = cross_compile_available(arch)
        if cross:
            env["CROSS_COMPILE"] = cross
    return env


def compiler_out_dir(project_path: Path, arch: str, compiler: str) -> Path:
    """The kbuild ``O=`` output directory for (*arch*, *compiler*) in
    *project_path*.

    Each pair gets its own directory: kbuild rewrites ``.config`` and
    ``autoconf.h`` whenever the compiler or ARCH differs from the ones the
    configuration was made with (verified: alternating clang and gcc makes on
    one directory flips ``CONFIG_CC_IS_CLANG`` and costs ~8 s per switch),
    and a foreign arch's in-tree make silently rewrites a shared ``.config``.
    """
    if compiler not in COMPILERS:
        raise ValueError(f"unknown kernel compiler: {compiler}")
    suffix = "" if compiler == "clang" else f"-{compiler}"
    return project_path / ".kbuild-out" / f"{arch}{suffix}"


__all__ = [
    "COMPILERS",
    "CROSS_COMPILE_PREFIX",
    "compiler_out_dir",
    "cross_compile_available",
    "kbuild_env",
]
