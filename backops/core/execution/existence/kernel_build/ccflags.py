"""Kbuild Makefile ``ccflags-y`` ``-I`` root derivation.

Ported from ``backops-linux`` ``shared/kernel_build/ccflags.py``. Reads a
file's ancestor Makefiles (plus sibling ``include``-spliced ones) to derive
the subsystem-local ``-I`` include roots real kbuild compiles with — the
roots a single-file ``make <file>.o`` lacks, because it descends only to the
nearest Makefile-bearing ancestor.
"""

from __future__ import annotations

import re
from pathlib import Path

# Kbuild -I flag and variable-assignment forms ``subsystem_include_dirs``
# expands — see its docstring for the cross-file include case.
_CCFLAG_I_RE = re.compile(r"-I\s*(\S+)")
# ``name := value`` / ``= value`` / ``?= value`` (not ``+=`` — accumulation
# has no stable base value to expand from).
_KBUILD_VAR_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?::=|\?|=)\s*(.*)$")
_KBUILD_VAR_REF_RE = re.compile(r"\$\(([A-Za-z_][A-Za-z0-9_]*)\)")
# A literal ``include $(EXPR)`` directive — unlike recursive ``$(MAKE)``
# directory descent, this splices the target file's text into the includer's
# own make invocation, so the includer's variables become visible in it.
_INCLUDE_LINE_RE = re.compile(r"^include\s+(\S+)")


def _expand_kbuild_path(raw: str, src_str: str, var_map: dict[str, str]) -> str:
    """Expand Kbuild ``$(src)``/``$(srctree)`` and in-file ``$(var)`` refs.

    ``$(src)`` and ``$(srctree)/$(src)`` resolve to the Makefile's own
    directory (*src_str*); ``$(srctree)`` alone is the project root (``.``).
    Any ``$(name)`` is looked up in *var_map* and substituted. All three are
    re-expanded together, iteratively (bounded, so chains like
    ``b := $(a)/y`` → ``a := $(src)/x`` resolve and var values that carry
    their own ``$(src)`` are covered). Unresolved refs are left intact — the
    caller's ``is_dir()`` check then drops the path.
    """
    expanded = raw
    for _ in range(8):  # bounded — chains are short; breaks self-references
        before = expanded
        for pattern, repl in (
            ("$(srctree)/$(src)", src_str or "."),
            ("$(srctree)", "."),
            ("$(src)", src_str or "."),
        ):
            expanded = expanded.replace(pattern, repl)
        for name in _KBUILD_VAR_REF_RE.findall(expanded):
            if name in var_map:
                expanded = expanded.replace(f"$({name})", var_map[name])
        if expanded == before:
            break  # no progress — unresolved refs remain, leave them
    return expanded


def _join_continuations(text: str) -> list[str]:
    """Join backslash-continued Makefile lines into logical lines.

    ``ccflags-y := -I...\\`` / ``\\t-I...\\`` / ``\\t-I...`` is one logical
    assignment spread across physical lines — scanning physical lines
    independently silently drops every ``-I`` after the first (amdgpu's own
    ``ccflags-y`` block is written exactly this way).
    """
    logical: list[str] = []
    buf = ""
    for line in text.splitlines():
        joined = f"{buf} {line.strip()}" if buf else line
        if joined.rstrip().endswith("\\"):
            buf = joined.rstrip()[:-1].rstrip()
            continue
        buf = ""
        logical.append(joined)
    if buf:
        logical.append(buf)
    return logical


def _makefile_lines(mf: Path) -> list[str]:
    """Read a Makefile into logical (continuation-joined) lines, or ``[]``."""
    try:
        return _join_continuations(mf.read_text(errors="replace"))
    except OSError:
        return []


def _collect_var_map(lines: list[str]) -> dict[str, str]:
    """Collect a Makefile's ``name := value`` (also ``=``/``?=``) assignments."""
    var_map: dict[str, str] = {}
    for line in lines:
        vm = _KBUILD_VAR_RE.match(line.strip())
        if vm is not None:
            var_map[vm.group(1)] = vm.group(2).strip()
    return var_map


def _scan_ccflags(
    lines: list[str],
    src_str: str,
    var_map: dict[str, str],
    root: Path,
    seen: set[str],
    dirs: list[str],
) -> None:
    """Extract ``ccflags-y``/``subdir-ccflags-y`` ``-I`` dirs from *lines* into
    *dirs*, expanding each path with *var_map* and de-duplicating via *seen*."""
    for line in lines:
        stripped = line.strip()
        if not (
            stripped.startswith("ccflags-y") or stripped.startswith("subdir-ccflags-y")
        ):
            continue
        if "-I" not in line:
            continue
        for m in _CCFLAG_I_RE.finditer(line):
            raw = m.group(1).strip().strip('"')
            if not raw:
                continue
            expanded = _expand_kbuild_path(raw, src_str, var_map)
            resolved = (root / expanded).resolve()
            try:
                resolved.relative_to(root)
            except ValueError:
                continue  # escaped the tree — ignore
            key = str(resolved)
            if key in seen or not resolved.is_dir():
                continue
            seen.add(key)
            dirs.append(key)


def _find_sibling_includer(
    mf: Path, root: Path
) -> tuple[Path, str, dict[str, str], list[str]] | None:
    """Find a *sibling* Makefile whose literal ``include $(EXPR)`` directive
    splices *mf* into its own make invocation.

    Kbuild's ``include`` pastes the target file's text into the includer's own
    parse, in the same variable namespace — so a subsystem can fan a parent
    Makefile's ``ccflags-y``/variables out to a sibling directory this way
    (AMD GPU: ``amdgpu/Makefile`` does ``include
    $(FULL_AMD_DISPLAY_PATH)/Makefile``, splicing in ``display/Makefile``,
    whose own ``ccflags-y`` lines reference ``$(FULL_AMD_PATH)`` — a variable
    only ``amdgpu/Makefile`` defines). Only siblings of *mf*'s directory are
    searched (bounded, not a tree-wide scan) since that is where an including
    Makefile for a non-ancestor directory must live.

    Returns the sibling Makefile path, its project-relative ``$(src)`` string,
    its variable map, and its logical lines.
    """
    siblings_root = mf.parent.parent
    if not siblings_root.is_dir():
        return None
    for sib in sorted(siblings_root.iterdir()):
        if not sib.is_dir() or sib == mf.parent:
            continue
        sib_mf = sib / "Makefile"
        if not sib_mf.is_file():
            continue
        lines = _makefile_lines(sib_mf)
        if not lines:
            continue
        var_map = _collect_var_map(lines)
        try:
            src_str = str(sib.relative_to(root)).replace("\\", "/")
        except ValueError:
            continue
        for line in lines:
            m = _INCLUDE_LINE_RE.match(line.strip())
            if not m:
                continue
            target = _expand_kbuild_path(m.group(1).strip(), src_str, var_map)
            try:
                if (root / target).resolve() == mf.resolve():
                    return sib_mf, src_str, var_map, lines
            except OSError:
                continue
    return None


def subsystem_include_dirs(project_path: Path, file_path: str) -> list[str]:
    """Project-relative include dirs derived from subsystem Makefiles.

    Walks from *file_path*'s directory up to the project root, reading each
    ``Makefile``'s ``ccflags-y`` / ``subdir-ccflags-y`` ``-I`` flags.
    ``$(src)`` / ``$(srctree)/$(src)`` expand to the Makefile's own directory,
    and in-file ``name := value`` assignments (``incdir``, ``FMAN``,
    ``NOUVEAU_PATH``) are resolved iteratively so ``-I$(incdir)`` chains
    expand — without this, subsystem-local ``#include "local.h"`` lines fail
    and the symbol sets collapse (xfs needs ``-I fs/xfs/libxfs``; i915
    ``-I drivers/gpu/drm/i915``; arm64 kvm hyp needs
    ``-I arch/arm64/kvm/hyp/include``).

    For each ancestor Makefile, :func:`_find_sibling_includer` also checks
    whether some sibling Makefile ``include``s it (AMD GPU's ``amdgpu/`` →
    ``display/`` is the known case); when found, the includer's variables are
    merged in (as a base — this Makefile's own values take precedence) before
    expansion, and the includer's own ``ccflags-y`` dirs are added too. Not a
    general Makefile ``include``-graph resolver: only one hop, siblings only.

    Only existing directories are returned, de-duplicated.
    """
    if not file_path:
        return []
    file_dir = (project_path / file_path).resolve().parent
    root = project_path.resolve()
    try:
        file_dir.relative_to(root)
    except ValueError:
        return []  # file_path is outside project — nothing to walk

    makefiles: list[Path] = []
    current = file_dir
    while True:
        mf = current / "Makefile"
        if mf.is_file():
            makefiles.append(mf)
        if current == root:
            break
        parent = current.parent
        if parent == current:
            break
        current = parent

    dirs: list[str] = []
    seen: set[str] = set()
    scanned_makefiles: set[Path] = set()
    for mf in makefiles:
        lines = _makefile_lines(mf)
        if not lines:
            continue
        src_str = str(mf.parent.relative_to(root)).replace("\\", "/")
        var_map = _collect_var_map(lines)

        includer = _find_sibling_includer(mf, root)
        if includer is not None:
            includer_mf, includer_src_str, includer_var_map, includer_lines = includer
            var_map = {**includer_var_map, **var_map}
            if includer_mf not in scanned_makefiles:
                scanned_makefiles.add(includer_mf)
                _scan_ccflags(
                    includer_lines, includer_src_str, includer_var_map, root, seen, dirs
                )

        if mf not in scanned_makefiles:
            scanned_makefiles.add(mf)
            _scan_ccflags(lines, src_str, var_map, root, seen, dirs)
    return dirs


__all__ = ["subsystem_include_dirs"]
