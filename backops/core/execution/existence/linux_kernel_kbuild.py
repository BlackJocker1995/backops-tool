"""Kbuild compile-command provider for Linux kernel C files.

Kbuild itself is the only source of compile arguments: a file's command is
read from the ``make -n V=1 <dir>/`` dry-run transcript of the nearest
ancestor directory whose build actually compiles the file.  A composite
module member (``amd/display/dc/core/dc.c``) is listed by a Makefile in a
sibling subtree (``amd/amdgpu/``); directory goals never fabricate a context
the way a bare ``<file>.o`` goal does, so the first ancestor whose transcript
contains the file's ``-c`` command is the owner (verified: v6.1/v6.6, the
direct ``.o`` goal yields ``KBUILD_MODNAME="dc"`` and a missing-include
error, the ``drm/`` goal yields the correct ``"amdgpu"`` command).

Nothing here compiles a kernel-source object.  Dry runs evaluate makefiles —
their ``$(shell)`` compiler capability probes do run real compiler
invocations — but no compile or link recipe executes.  Generated headers the
analysis is missing are produced by executing the generator command segment
the owner transcript prints (``scripts/selinux/genheaders/genheaders ...``
for ``flask.h``), with the file's appearance on disk as the postcondition;
a header no transcript produces is left to the caller to fail on.

The environment (``allyesconfig`` + ``prepare``, ``O=`` out-of-tree into
``.kbuild-out/<arch>`` for the Clang analysis and ``.kbuild-out/<arch>-gcc``
for the object compile gate) is prepared once per source commit, compiler and
architecture — a file under ``arch/<name>/`` builds under that SRCARCH,
everything else under x86; ``.autoconf.commit`` records the commit and a
mismatch regenerates everything.  The out dirs are listed in
``.git/info/exclude`` so untracked-file tooling never sees them.
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import re
import shlex
import shutil
import stat
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from loguru import logger

from backops.core.languages import _REQUIRED_KERNEL_TREE_FILES, is_linux_kernel_tree
from backops.core.execution.existence.kernel_build.arch import (
    compiler_out_dir,
    kbuild_env,
)

log = logger.bind(component="LinuxKernelKbuildProvider")

DEFAULT_ARCH = "x86"
CONFIG_TIMEOUT = 120
PREPARE_TIMEOUT = 900
DRY_RUN_TIMEOUT = 900
GENERATION_TIMEOUT = 120
JOBS = min(os.cpu_count() or 2, 8)
# Header files have no translation unit of their own; this many real includer
# TUs (nearest by directory first) carry the check.  One passing includer is
# insufficient (verified: the same bpf_types.h edit reports under syscall.c
# and not under verifier.c), so this is a bounded sample, reported by count.
HEADER_INCLUDER_LIMIT = 8
# A header that no ``.c`` file includes directly is reached through the
# headers that include it: at most this many header hops, following at most
# HEADER_INCLUDE_FANOUT of those headers per hop (nearest to the header first).
HEADER_INCLUDE_DEPTH = 3
HEADER_INCLUDE_FANOUT = 4
GENERATION_ROUNDS = 3
# Transcripts of large subtrees reach tens of megabytes; cache them anyway
# (per root, per run) but never past this size.
_TRANSCRIPT_CACHE_LIMIT = 256 * 1024 * 1024

_PREPARED: set[tuple[str, str, str]] = set()
_HEADERS_PREPARED: set[tuple[str, str, str]] = set()
_EXCLUDED_ROOTS: set[str] = set()
_TRANSCRIPTS: dict[tuple[str, str, str], str] = {}
_COMMANDS: dict[tuple[str, str, str, str, str], "CommandContext"] = {}


class KbuildError(RuntimeError):
    """The Kbuild environment could not be prepared or queried."""


class UnhashableEntryError(KbuildError):
    """A snapshot holds an entry whose content the digest cannot pin: a
    symlink resolving outside the snapshot root, or a non-regular file."""


class BuildContextUnavailable(RuntimeError):
    """The project or file has no applicable Linux kernel analysis context."""


@dataclass(frozen=True)
class CommandContext:
    """One file's real compile command, minus the compiler token itself."""

    argv: tuple[str, ...]
    cwd: Path  # directory the command runs from (Kbuild O= or tools subproject dir)
    owner_dir: str  # project-relative directory whose build compiles the file
    source_abs: str
    arch: str = DEFAULT_ARCH  # SRCARCH the command builds under
    compiler_bin: str = ""  # compiler executable when non-Kbuild (e.g. tools/)


def _make(
    root: Path, arch: str, compiler: str, *args: str, timeout: int
) -> subprocess.CompletedProcess:
    """``make O=<out_dir> ARCH=<arch> [LLVM=1] <args>`` for one environment."""
    command = [
        "make",
        "-C",
        str(root),
        f"O={compiler_out_dir(root, arch, compiler)}",
        f"ARCH={arch}",
        f"-j{JOBS}",
        *args,
    ]
    if compiler == "clang":
        command.insert(4, "LLVM=1")
    try:
        return subprocess.run(
            command,
            cwd=str(root),
            capture_output=True,
            text=True,
            errors="surrogateescape",
            timeout=timeout,
            env={**os.environ, **kbuild_env(arch, compiler)},
        )
    except subprocess.TimeoutExpired as exc:
        raise KbuildError(
            f"make {' '.join(args[:2])} timed out after {timeout}s"
        ) from exc
    except OSError as exc:
        raise KbuildError(f"make could not run: {exc}") from exc


def _head_commit(root: Path) -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise KbuildError(f"git rev-parse failed in {root}: {exc}") from exc
    if proc.returncode != 0:
        raise KbuildError(
            f"git rev-parse rc={proc.returncode}: {proc.stderr.strip()[:200]}"
        )
    return proc.stdout.strip()


def _exclude_out_dir(root: Path) -> None:
    """Keep the out dir out of untracked-file listings (info/exclude).

    A linked worktree's ``.git`` is a pointer file, not a directory, so the
    exclude path comes from git itself.
    """
    root_key = str(root)
    if root_key in _EXCLUDED_ROOTS or not (root / ".git").exists():
        return
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--git-path", "info/exclude"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise KbuildError(f"git rev-parse --git-path failed in {root}: {exc}") from exc
    if proc.returncode != 0:
        raise KbuildError(
            f"git rev-parse --git-path rc={proc.returncode}: {proc.stderr.strip()[:200]}"
        )
    exclude = root / proc.stdout.strip()
    try:
        exclude.parent.mkdir(parents=True, exist_ok=True)
        existing = exclude.read_text() if exclude.exists() else ""
        if ".kbuild-out/" not in existing:
            exclude.write_text(existing.rstrip("\n") + "\n.kbuild-out/\n")
        _EXCLUDED_ROOTS.add(root_key)
    except OSError as exc:
        raise KbuildError(f"could not update {exclude}: {exc}") from exc


def require_linux_kernel_tree(root: Path) -> None:
    """Require kernel source/build structure before invoking kernel tools.

    A Makefile or a .c suffix alone does not establish a kernel project.
    These files identify the kernel source layout and its Kbuild machinery;
    their presence does not guarantee successful configuration or analysis.
    """
    missing = [rel for rel in _REQUIRED_KERNEL_TREE_FILES if not (root / rel).is_file()]
    if missing:
        raise BuildContextUnavailable(
            "c_linux_kernel (C (Linux Kernel)) requires Linux kernel source/build "
            f"structure; missing: {', '.join(missing)}"
        )


def arch_for_file(rel: str, project_path: Path) -> str:
    """The SRCARCH ``rel`` builds under: ``arch/<name>/...`` → ``<name>`` when
    that arch directory exists; anything else (``fs/``, ``kernel/``, drivers)
    → ``DEFAULT_ARCH`` — generic files compile under the configured arch and
    must not be pinned to a foreign arch's include tree."""
    parts = Path(rel).parts
    if (
        len(parts) > 2
        and parts[0] == "arch"
        and (project_path / "arch" / parts[1] / "include").is_dir()
    ):
        return parts[1]
    return DEFAULT_ARCH


def is_tools_path(rel: str) -> bool:
    """Whether *rel* lies under the kernel's standalone ``tools/`` subtree."""
    parts = Path(rel).parts
    return len(parts) > 1 and parts[0] == "tools"


def _uapi_overlay_tag(root: Path, arch: str) -> str:
    """Content digest of dirty UAPI headers so base and candidate never share
    a stale ``headers_install`` output."""
    uapi_paths = ("include/uapi", f"arch/{arch}/include/uapi")
    if (root / ".git").exists():
        try:
            proc = subprocess.run(
                ["git", "-C", str(root), "diff", "HEAD", "--", *uapi_paths],
                capture_output=True,
                text=True,
                errors="replace",
                timeout=30,
            )
            if proc.returncode == 0:
                if not proc.stdout:
                    return ""
                return hashlib.sha1(proc.stdout.encode("utf-8", "replace")).hexdigest()[
                    :12
                ]
        except (OSError, subprocess.SubprocessError):
            pass
    hasher = hashlib.sha1()
    has_files = False
    for rel_dir in uapi_paths:
        base = root / rel_dir
        if not base.is_dir():
            continue
        for header in sorted(base.rglob("*.h")):
            has_files = True
            hasher.update(str(header.relative_to(root)).encode("utf-8"))
            hasher.update(b"\0")
            hasher.update(header.read_bytes())
    return hasher.hexdigest()[:12] if has_files else ""


def _digest_record(
    hasher: "hashlib._Hash", rel: str, path: Path, *, root_resolved: Path | None
) -> None:
    """Hash one filesystem entry with framed fields — relative path, file
    type and permission bits, then raw content (or link target) — so no
    concatenation of two entries can ever alias one key.  A symlink whose
    target resolves outside *root_resolved* is refused in shared mode: its
    content can change with no observable key change."""
    entry = path.lstat()
    hasher.update(str(rel).encode("utf-8"))
    hasher.update(b"\0")
    hasher.update(
        f"{stat.S_IFMT(entry.st_mode):o}:{stat.S_IMODE(entry.st_mode):o}".encode(
            "utf-8"
        )
    )
    hasher.update(b"\0")
    if stat.S_ISLNK(entry.st_mode):
        target = os.readlink(path)
        if root_resolved is not None:
            resolved = Path(os.path.realpath(path))
            if root_resolved not in resolved.parents and resolved != root_resolved:
                raise UnhashableEntryError(
                    f"symlink {path} escapes the worktree ({target}); refusing "
                    "shared headers caching for this tree"
                )
        hasher.update(target.encode("utf-8", "surrogateescape"))
    else:
        if not stat.S_ISREG(entry.st_mode):
            raise UnhashableEntryError(f"non-regular entry {path} in headers snapshot")
        try:
            hasher.update(hashlib.sha256(path.read_bytes()).digest())
        except OSError as exc:
            raise KbuildError(
                f"could not read {path} for headers snapshot: {exc}"
            ) from exc
    hasher.update(b"\0")


def _walk_digest(
    root: Path,
    *,
    prune: tuple[str, ...],
    header_products_only: bool = False,
    require_inside_root: bool = False,
) -> str:
    """Raw-byte digest of every entry under *root*.  No git semantics: ignore
    rules, clean filters and index state would collapse byte-different inputs
    into one key.  *prune* names are excluded only at the top level, whatever
    their type — a linked worktree's ``.git`` is a file whose gitdir path is
    unique per tree, and ``.kbuild-out`` is our own build-output directory; a
    same-named entry at any deeper level is real tree content and is hashed.
    With *header_products_only* only installed headers (``*.h``, the files a
    compiler actually reads) are hashed: ``.cmd`` files and other install
    metadata embed absolute build paths and must not enter the published
    identity.  *require_inside_root* turns out-of-tree symlink targets into
    errors."""
    root_resolved = root.resolve() if require_inside_root else None
    hasher = hashlib.sha1()
    for dirpath, dirnames, filenames in os.walk(root):
        at_top = not Path(dirpath).relative_to(root).parts
        if at_top:
            dirnames[:] = [d for d in dirnames if d not in prune]
            filenames[:] = [f for f in filenames if f not in prune]
        kept: list[str] = []
        for name in sorted(dirnames):
            dir_path = Path(dirpath) / name
            if dir_path.is_symlink():
                # A directory symlink is a single framed record; its members
                # are reached (and hashed) through their real paths.
                _digest_record(
                    hasher,
                    str(dir_path.relative_to(root)),
                    dir_path,
                    root_resolved=root_resolved,
                )
            else:
                kept.append(name)
        dirnames[:] = kept
        for name in sorted(filenames):
            if header_products_only and not name.endswith(".h"):
                continue
            path = Path(dirpath) / name
            _digest_record(
                hasher,
                str(path.relative_to(root)),
                path,
                root_resolved=root_resolved,
            )
    return hasher.hexdigest()


def _environment_fingerprint() -> str:
    """Digest of the complete ``os.environ``.  The shared install inherits
    the caller environment exactly like the legacy mode, so any environment
    change (``MAKEFLAGS``, ``HOSTCC``, toolchain selection, ...) changes the
    store key: a warm hit can never mask a cold install that would behave
    differently.  Hashing the whole environment avoids enumerating the
    variables make actually consumes.  ``BACKOPS_KBUILD_HEADERS_CACHE``
    selects the storage location only — it is excluded, otherwise switching
    cache roots would pointlessly invalidate every entry."""
    items = sorted(
        f"{key}={value}"
        for key, value in os.environ.items()
        if key != "BACKOPS_KBUILD_HEADERS_CACHE"
    )
    return hashlib.sha1("\0".join(items).encode("utf-8", "surrogateescape")).hexdigest()


_HOST_TOOLS = ("make", "sh", "bash", "awk", "sed", "perl")
_HOST_COMPILERS = ("gcc", "cc", "clang")
_COMPILER_PROGRAMS = ("cc1", "as", "ld")
_PROBE_TIMEOUT = 30


def _hash_executable(hasher: "hashlib._Hash", name: str, path: str | None) -> None:
    """Record one executable by name, resolved path and content, or by its
    absence / unreadability — never skipped."""
    hasher.update(name.encode("utf-8"))
    hasher.update(b"\0")
    if path is None:
        hasher.update(b"absent")
        return
    hasher.update(os.path.realpath(path).encode("utf-8", "surrogateescape"))
    hasher.update(b"\0")
    try:
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                hasher.update(chunk)
    except OSError as exc:
        hasher.update(f"unreadable:{exc}".encode("utf-8", "surrogateescape"))
    hasher.update(b"\0")


def _toolchain_fingerprint() -> str:
    """Digest of the executables ``make headers_install`` runs, resolved
    through the caller environment: make, the script interpreters, the host
    compilers, and the compiler-internal programs (cc1, as, ld) each compiler
    reports.  Each is recorded by resolved path and content, so a retargeted
    symlink or a replaced binary changes the store key even when every
    environment string is unchanged; a tool that cannot be resolved, probed
    or read is recorded by that state.  Shared libraries and tools outside
    this list are identified by environment strings only: a toolchain
    replaced while a job is running is out of scope."""
    hasher = hashlib.sha1()
    for name in (*_HOST_TOOLS, *_HOST_COMPILERS):
        path = shutil.which(name)
        _hash_executable(hasher, name, path)
        if path is None or name not in _HOST_COMPILERS:
            continue
        for program in _COMPILER_PROGRAMS:
            try:
                probe = subprocess.run(
                    [path, f"-print-prog-name={program}"],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    errors="surrogateescape",
                    timeout=_PROBE_TIMEOUT,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                reported = f"error:{exc}"
            else:
                reported = (
                    probe.stdout.strip()
                    if probe.returncode == 0
                    else f"rc={probe.returncode}:{probe.stdout.strip()}"
                    f"{probe.stderr.strip()[-200:]}"
                )
            program_path = (
                reported
                if os.path.isabs(reported) and os.path.exists(reported)
                else None
            )
            if program_path is None:
                hasher.update(
                    f"{name}:{program}\0{reported}\0".encode("utf-8", "surrogateescape")
                )
            else:
                _hash_executable(hasher, f"{name}:{program}", program_path)
    return hasher.hexdigest()


def _worktree_content_key(root: Path) -> str:
    """Lookup key for the shared headers cache: the raw-byte digest of every
    worktree entry ``make headers_install`` could read — tracked or
    untracked, kernel version vars, syscall tables and install scripts
    included, with top-level ``.git`` and ``.kbuild-out`` pruned — plus the
    complete-environment fingerprint and the toolchain fingerprint.  Equal
    keys imply equal install output; failures raise, since a weaker key would
    risk wrong cache hits."""
    snapshot = _walk_digest(
        root, prune=(".git", ".kbuild-out"), require_inside_root=True
    )
    return f"{_environment_fingerprint()}-{_toolchain_fingerprint()}-{snapshot}"


def _uapi_raw_digest(root: Path, arch: str) -> str:
    """Raw-byte digest of the UAPI trees, tracked or untracked.  Unlike the
    diff-based :func:`_uapi_overlay_tag`, it sees untracked headers and does
    not depend on git filters, so the command memo cannot serve a stale
    ``KHDR_INCLUDES`` when base and candidate alternate in one worktree."""
    hasher = hashlib.sha1()
    for rel_dir in ("include/uapi", f"arch/{arch}/include/uapi"):
        base = root / rel_dir
        if not base.is_dir():
            continue
        for path in sorted(p for p in base.rglob("*") if p.is_file()):
            hasher.update(str(path.relative_to(root)).encode("utf-8"))
            hasher.update(b"\0")
            hasher.update(path.read_bytes())
    return hasher.hexdigest()


def _headers_cache_from_env() -> Path | None:
    """The deployment-configured shared headers_install cache root, or
    ``None`` for per-tree output.  Relative paths are refused: ``make``
    would resolve ``O=`` against the kernel worktree and split the installed
    output from the marker."""
    raw = os.environ.get("BACKOPS_KBUILD_HEADERS_CACHE", "").strip()
    if not raw:
        return None
    shared = Path(raw).expanduser()
    if not shared.is_absolute():
        raise KbuildError(f"BACKOPS_KBUILD_HEADERS_CACHE must be absolute, got {raw!r}")
    return shared


def _run_headers_install(root: Path, arch: str, hdr_out: Path) -> None:
    hdr_out.mkdir(parents=True, exist_ok=True)
    command = [
        "make",
        "-s",
        "-C",
        str(root),
        f"O={hdr_out}",
        f"ARCH={arch}",
        f"-j{JOBS}",
        "headers_install",
    ]
    # Both modes inherit the caller environment unchanged — the store key
    # folds in the complete environment, so a warm hit and a cold install
    # always run under one configuration.
    try:
        proc = subprocess.run(
            command,
            cwd=str(root),
            capture_output=True,
            text=True,
            errors="surrogateescape",
            timeout=CONFIG_TIMEOUT,
            env=os.environ,
        )
    except subprocess.TimeoutExpired as exc:
        raise KbuildError(
            f"make headers_install timed out after {CONFIG_TIMEOUT}s"
        ) from exc
    except OSError as exc:
        raise KbuildError(f"make headers_install could not run: {exc}") from exc
    if proc.returncode != 0:
        raise KbuildError(
            f"make headers_install rc={proc.returncode}: "
            f"{(proc.stderr or proc.stdout).strip()[-400:]}"
        )


def _marker_matches(marker: Path, expected: str) -> bool:
    """Whether the published-marker file holds *expected*.  Undecodable or
    unreadable bytes mean the marker is corrupted — treated as a mismatch so
    the caller's repair path (steal and republish) can run; real I/O errors
    other than a missing file are swallowed the same way, since a published
    item is repairable by construction."""
    try:
        return marker.read_text(encoding="ascii").strip() == expected
    except (OSError, UnicodeDecodeError, ValueError):
        return False


def _store_entry_verified(store_entry: Path) -> bool:
    """Whether a store entry's installed headers still match the digest
    recorded at publish time; a corrupted entry fails here and the caller
    reinstalls it."""
    try:
        recorded = (store_entry / ".store.digest").read_text(encoding="ascii").strip()
    except (OSError, UnicodeDecodeError, ValueError):
        return False
    if not re.fullmatch(r"[0-9a-f]{40}", recorded):
        return False
    try:
        actual = _walk_digest(
            store_entry / "usr" / "include",
            prune=(),
            header_products_only=True,
            require_inside_root=True,
        )
    except UnhashableEntryError:
        # An entry holding an escaping symlink or a non-regular file is
        # structurally invalid: a miss the caller reinstalls.  Genuine read
        # failures propagate.
        return False
    return actual == recorded


def _published_headers(hdr_out: Path) -> bool:
    """Whether ``hdr_out`` holds a complete published install (marker plus
    ``usr/include``); partial output is never treated as a hit."""
    return (hdr_out / ".headers.commit").is_file() and (
        hdr_out / "usr" / "include"
    ).is_dir()


def _install_headers_shared(
    root: Path,
    arch: str,
    store_entry: Path,
    *,
    snapshot: str,
) -> None:
    """Install into a staging dir unique to this call, then publish the
    finished output as the store entry.  The per-entry lock re-verifies the
    published output by digest and steals a partial or corrupted entry only
    inside the lock, so concurrent verifiers of one entry can neither race a
    partial install nor move a complete one aside, and a corrupted entry
    self-heals on the next install."""
    staging = store_entry.parent / f"staging-{uuid4().hex}"
    try:
        _run_headers_install(root, arch, staging)
        if not (staging / "usr" / "include").is_dir():
            raise KbuildError(
                f"headers_install produced no usr/include under {staging}"
            )
        store_digest = _walk_digest(
            staging / "usr" / "include",
            prune=(),
            header_products_only=True,
            require_inside_root=True,
        )
        (staging / ".headers.commit").write_text(snapshot)
        (staging / ".store.digest").write_text(store_digest)
        with (store_entry.parent / f"{store_entry.name}.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            published_matches = (
                _published_headers(store_entry)
                and _marker_matches(store_entry / ".headers.commit", snapshot)
                and _store_entry_verified(store_entry)
            )
            if published_matches:
                shutil.rmtree(staging, ignore_errors=True)
                return
            if store_entry.exists():
                trash = store_entry.parent / f"trash-{uuid4().hex[:12]}"
                shutil.rmtree(trash, ignore_errors=True)
                os.replace(store_entry, trash)
                shutil.rmtree(trash, ignore_errors=True)
            os.replace(staging, store_entry)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _materialize_headers(
    store_entry: Path, legacy_hdr_out: Path, expected_marker: str
) -> None:
    """Populate the legacy per-tree headers directory from a store entry by
    copying, so each worktree owns independent writable files: a hard-linked
    materialization would propagate an in-place write in one worktree to the
    store and every other worktree sharing the inode.  The copy is built in
    a sibling staging directory and published by rename only once complete,
    with the marker removed first, so an interrupted copy (ENOSPC, crash)
    never leaves a partial ``usr/include`` under a valid marker.  Callers
    materializing the same destination serialize on a lock file beside it;
    one that waited reuses the complete publication.  The store entry itself
    stays untouched."""
    legacy_hdr_out.mkdir(parents=True, exist_ok=True)
    marker = legacy_hdr_out / ".headers.commit"
    staging = legacy_hdr_out.parent / f".materialize-{uuid4().hex}"
    with (legacy_hdr_out.parent / f".{legacy_hdr_out.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            if _published_headers(legacy_hdr_out) and _marker_matches(
                marker, expected_marker
            ):
                return
            shutil.copytree(
                store_entry / "usr" / "include", staging / "usr" / "include"
            )
            marker.unlink(missing_ok=True)
            if (legacy_hdr_out / "usr").exists():
                shutil.rmtree(legacy_hdr_out / "usr")
            os.rename(staging / "usr", legacy_hdr_out / "usr")
            marker.write_text(expected_marker)
        finally:
            shutil.rmtree(staging, ignore_errors=True)


def ensure_headers_installed(
    root: Path, arch: str = DEFAULT_ARCH, *, cache_root: Path | None = None
) -> Path | None:
    """Install sanitized UAPI headers via ``make headers_install`` once per
    install-input state and architecture, returning ``usr/include`` or
    ``None`` when the tree lacks ``scripts/headers_install.sh``.

    ``cache_root``, else the ``BACKOPS_KBUILD_HEADERS_CACHE`` environment
    variable, shares the installed output across worktrees.  The cache key is
    the whole-worktree content snapshot (see :func:`_worktree_content_key`) —
    a strict superset of the install inputs — so equal keys imply equal
    output and verdicts are unchanged.  ``None`` keeps the legacy per-tree
    output under ``root/.kbuild-out`` with the original marker semantics.
    """
    require_linux_kernel_tree(root)
    if not (root / "scripts" / "headers_install.sh").is_file():
        return None
    shared = cache_root if cache_root is not None else _headers_cache_from_env()
    marker_rel = ".headers.commit"
    if shared is None:
        uapi_tag = _uapi_overlay_tag(root, arch)
        suffix = f"{arch}-headers" if not uapi_tag else f"{arch}-headers-{uapi_tag}"
        hdr_out = root / ".kbuild-out" / suffix
        include_dir = hdr_out / "usr" / "include"
        key = (str(root), arch, uapi_tag)
        if key in _HEADERS_PREPARED and include_dir.is_dir():
            return include_dir
        head = _head_commit(root) if (root / ".git").exists() else "worktree"
        expected_marker = f"{head}:{uapi_tag}"
        if (
            _marker_matches(hdr_out / marker_rel, expected_marker)
            and include_dir.is_dir()
        ):
            _HEADERS_PREPARED.add(key)
            return include_dir
        log.info(
            "kbuild: installing UAPI headers for {} arch={} @{}",
            root,
            arch,
            head[:12],
        )
        hdr_out.mkdir(parents=True, exist_ok=True)
        _exclude_out_dir(root)
        _run_headers_install(root, arch, hdr_out)
        (hdr_out / marker_rel).write_text(expected_marker)
        _HEADERS_PREPARED.add(key)
        return include_dir if include_dir.is_dir() else None
    if not shared.is_absolute():
        raise KbuildError(f"headers cache root must be absolute, got {shared}")
    shared_resolved = shared.resolve()
    root_resolved = root.resolve()
    if shared_resolved == root_resolved or root_resolved in shared_resolved.parents:
        raise KbuildError(
            f"headers cache root {shared} must live outside the worktree {root}"
        )
    # Shared cache as a pure build-result store.  The compiler-visible path
    # stays exactly the legacy per-tree scheme (.kbuild-out/<arch>-headers
    # [-<uapi_tag>], marker head:uapi_tag), so the diagnostic differential's
    # path identity — and therefore every verdict — matches the default mode
    # byte for byte.  The store is keyed by (arch, uapi_tag, whole-tree
    # snapshot, complete-environment fingerprint): a hit means identical
    # install inputs under an identical environment were already installed
    # once, and its output is materialized into the legacy directory by
    # copying, skipping the minutes-long make.  Corrupted store entries are
    # detected by digest and reinstalled.
    uapi_tag = _uapi_overlay_tag(root, arch)
    snapshot = _worktree_content_key(root)
    suffix = f"{arch}-headers" if not uapi_tag else f"{arch}-headers-{uapi_tag}"
    hdr_out = root / ".kbuild-out" / suffix
    include_dir = hdr_out / "usr" / "include"
    key = (str(root), arch, uapi_tag)
    head = _head_commit(root) if (root / ".git").exists() else "worktree"
    expected_marker = f"{head}:{uapi_tag}"
    if key in _HEADERS_PREPARED and include_dir.is_dir():
        return include_dir
    if _published_headers(hdr_out) and _marker_matches(
        hdr_out / marker_rel, expected_marker
    ):
        _HEADERS_PREPARED.add(key)
        return include_dir
    store_entry = shared / "store" / f"{arch}-{uapi_tag or 'clean'}-{snapshot}"
    # A hit must prove both that the artifacts are intact (digest) and that
    # they were installed for this very snapshot (marker): a store directory
    # moved under another entry's name would otherwise be served as that
    # entry's headers.
    store_usable = (
        _published_headers(store_entry)
        and _marker_matches(store_entry / ".headers.commit", snapshot)
        and _store_entry_verified(store_entry)
    )
    if not store_usable:
        log.info(
            "kbuild: installing UAPI headers for {} arch={} @{} -> store {}",
            root,
            arch,
            head[:12],
            store_entry,
        )
        _install_headers_shared(root, arch, store_entry, snapshot=snapshot)
    _materialize_headers(store_entry, hdr_out, expected_marker)
    if not include_dir.is_dir():
        raise KbuildError(
            f"headers materialization produced no usr/include at {hdr_out}"
        )
    _HEADERS_PREPARED.add(key)
    return include_dir


def ensure_prepared(
    root: Path, arch: str = DEFAULT_ARCH, *, compiler: str = "clang"
) -> None:
    """``allyesconfig`` + ``prepare`` once per source commit, compiler and
    architecture (marker-keyed)."""
    require_linux_kernel_tree(root)
    key = (str(root), compiler, arch)
    if key in _PREPARED:
        return
    out = compiler_out_dir(root, arch, compiler)
    marker = out / ".autoconf.commit"
    head = _head_commit(root)
    if (
        marker.exists()
        and marker.read_text().strip() == head
        and (out / ".config").is_file()
    ):
        _PREPARED.add(key)
        return
    log.info(
        "kbuild: preparing {} environment for {} arch={} @{}",
        compiler,
        root,
        arch,
        head[:12],
    )
    out.mkdir(parents=True, exist_ok=True)
    _exclude_out_dir(root)
    durations: list[str] = []
    for target, timeout in (
        ("allyesconfig", CONFIG_TIMEOUT),
        ("prepare", PREPARE_TIMEOUT),
    ):
        started = time.monotonic()
        proc = _make(root, arch, compiler, target, timeout=timeout)
        durations.append(f"{target}={time.monotonic() - started:.1f}s")
        if proc.returncode != 0:
            raise KbuildError(
                f"make {target} rc={proc.returncode}: "
                f"{(proc.stderr or proc.stdout).strip()[-400:]}"
            )
    marker.write_text(head)
    _PREPARED.add(key)
    log.info(
        "kbuild: prepared {} environment arch={} @{} ({})",
        compiler,
        arch,
        head[:12],
        " ".join(durations),
    )


def dry_transcript(root: Path, dir_goal: str, arch: str = DEFAULT_ARCH) -> str:
    """The ``make -n V=1 <dir_goal>/`` transcript (cached per root, arch and goal)."""
    ensure_prepared(root, arch)
    key = (str(root), arch, dir_goal)
    cached = _TRANSCRIPTS.get(key)
    if cached is not None:
        return cached
    log.debug("kbuild: dry run {} {} arch={}", root, dir_goal, arch)
    proc = _make(root, arch, "clang", "-n", "V=1", dir_goal, timeout=DRY_RUN_TIMEOUT)
    if proc.returncode != 0:
        raise KbuildError(
            f"make -n V=1 {dir_goal} rc={proc.returncode}: "
            f"{(proc.stderr or proc.stdout).strip()[-400:]}"
        )
    transcript = proc.stdout
    if len(transcript) <= _TRANSCRIPT_CACHE_LIMIT:
        _TRANSCRIPTS[key] = transcript
    return transcript


def ancestor_dirs(rel: str) -> list[str]:
    """The file's directory and every ancestor, nearest first, root excluded."""
    parts = Path(rel).parts[:-1]
    return ["/".join(parts[:i]) for i in range(len(parts), 0, -1)]


def _tokenize(line: str) -> list[str] | None:
    """Shell tokens, or ``None`` for a line whose quoting does not close —
    transcripts carry arbitrary recipe text; an unparseable line simply
    cannot be the raw recipe form we extract from."""
    lexer = shlex.shlex(line, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        return list(lexer)
    except ValueError:
        return None


_SHELL_BREAKS = frozenset({";", "&&", "||", "|", ">", ">>", "<", "&"})


def source_arg_match(token: str, root: Path, source_real: str) -> bool:
    """Whether a compile-argument token names the source file (Kbuild spells
    composite-member sources with ``..`` segments; compare realpaths)."""
    if token.startswith("-"):
        return False
    candidate = (
        os.path.realpath(token)
        if os.path.isabs(token)
        else os.path.realpath(os.path.join(str(root), token))
    )
    return candidate == source_real


def _command_from_transcript(
    transcript: str, root: Path, rel: str
) -> tuple[str, ...] | None:
    """The unique ``clang ... -c -o <obj> <source>`` argv for ``root/rel``.

    Only the raw recipe form tokenizes into an argv (the ``echo '...'``
    bookkeeping form stays one quoted token and never contains ``-c``);
    duplicates of the same argv collapse.  Two distinct commands for one
    source is an environment error, not a guess.
    """
    source_real = os.path.realpath(str(root / rel))
    basename = os.path.basename(rel)
    found: list[tuple[str, ...]] = []
    for line in transcript.splitlines():
        if "-c -o" not in line or basename not in line:
            continue
        tokens = _tokenize(line)
        if tokens is None:
            continue
        for i, token in enumerate(tokens):
            if Path(token).name != "clang":
                continue
            argv: list[str] = []
            for tok in tokens[i + 1 :]:
                if tok in _SHELL_BREAKS:
                    break
                argv.append(tok)
            if "-c" in argv and any(
                source_arg_match(a, root, source_real) for a in argv
            ):
                found.append(tuple(argv))
    distinct = list(dict.fromkeys(found))
    if not distinct:
        return None
    if len(distinct) > 1:
        raise KbuildError(
            f"ambiguous compile commands for {rel}: {len(distinct)} variants"
        )
    return distinct[0]


_MAKE_ENTER_RE = re.compile(r"^make(?:\[\d+\])?: Entering directory ['`](.+)['`]$")
_MAKE_LEAVE_RE = re.compile(r"^make(?:\[\d+\])?: Leaving directory ['`](.+)['`]$")
_PKG_CONFIG_SUB_RE = re.compile(r"\$\(\s*(?:[\w./-]*pkg-config)\s+([^()]*)\)")
_CLANG_BIN_RE = re.compile(r"(?:.*-)?clang(?:-\d+(?:\.\d+)?)?")
_GCC_BIN_RE = re.compile(r"(?:.*-)?gcc(?:-\d+(?:\.\d+)?)?|cc")
_SKIP_SEGMENT_CMDS = frozenset(
    {
        "echo",
        "@echo",
        "printf",
        "trap",
        "rm",
        "mkdir",
        "ln",
        "test",
        ":",
        "if",
        "then",
        "fi",
    }
)
_VALUE_KEEP_FLAGS = frozenset(
    {
        "-I",
        "-isystem",
        "-iquote",
        "-idirafter",
        "-include",
        "-imacros",
        "-iprefix",
        "-iwithprefix",
        "-iwithprefixbefore",
        "-x",
        "-D",
        "-U",
    }
)
_VALUE_DROP_FLAGS = frozenset({"-o", "-MF", "-MT", "-MQ", "-L", "-l", "-Xlinker"})
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")


def _expand_pkg_config(
    line: str,
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> str:
    """Safely expand ``$(pkg-config ...)`` substitutions in a dry-run line."""
    if "pkg-config" not in line:
        return line

    def _replace(match: re.Match[str]) -> str:
        try:
            args = shlex.split(match.group(1))
        except ValueError:
            return ""
        try:
            proc = subprocess.run(
                ["pkg-config", *args],
                cwd=str(cwd) if cwd is not None else None,
                env=env,
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            return ""
        return proc.stdout.strip() if proc.returncode == 0 else ""

    return _PKG_CONFIG_SUB_RE.sub(_replace, line)


def _is_compiler_token(token: str, compiler: str) -> bool:
    name = Path(token).name
    pattern = _CLANG_BIN_RE if compiler == "clang" else _GCC_BIN_RE
    return pattern.fullmatch(name) is not None


def _tools_makefile_dir(root: Path, rel: str) -> str | None:
    """Nearest ancestor directory strictly under ``tools/`` with a Makefile."""
    for directory in ancestor_dirs(rel):
        if directory == "tools":
            continue
        if (root / directory / "Makefile").is_file():
            return directory
    return None


def _tools_uses_uapi_headers(root: Path, mf_dir: str) -> bool:
    """Whether *mf_dir*'s Makefile (or an included ``../lib.mk``) references
    ``KHDR_INCLUDES``, ``usr/include``, or ``headers_install``."""
    candidates = [root / mf_dir / "Makefile", root / mf_dir / ".." / "lib.mk"]
    for path in candidates:
        if not path.is_file():
            continue
        try:
            text = path.read_text(errors="replace")
        except OSError:
            continue
        if (
            "KHDR_INCLUDES" in text
            or "usr/include" in text
            or "headers_install" in text
        ):
            return True
    return False


def _tools_context_signature(
    root: Path, mf_dir: str, arch: str, uses_uapi: bool
) -> str:
    """Content signature of the tools subproject Makefile(s) and UAPI state."""
    hasher = hashlib.sha1()
    for path in (root / mf_dir / "Makefile", root / mf_dir / ".." / "lib.mk"):
        if path.is_file():
            hasher.update(str(path).encode("utf-8"))
            hasher.update(b"\0")
            hasher.update(path.read_bytes())
    if uses_uapi:
        hasher.update(_uapi_raw_digest(root, arch).encode("utf-8"))
    return hasher.hexdigest()[:12]


def _tools_command_from_transcript(
    transcript: str,
    initial_cwd: Path,
    source_real: str,
    compiler: str,
    *,
    env: dict[str, str] | None = None,
) -> tuple[str, tuple[str, ...], Path] | None:
    """Extract the unique ``(compiler_bin, argv, cwd)`` for *source_real* from
    a ``tools/`` ``make -n`` transcript.

    Raises :class:`BuildContextUnavailable` when multiple distinct commands
    compile *source_real*.
    """
    cwd_stack: list[Path] = [initial_cwd]
    found: list[tuple[str, tuple[str, ...], Path]] = []
    for line in transcript.splitlines():
        stripped = line.strip()
        m_enter = _MAKE_ENTER_RE.match(stripped)
        if m_enter is not None:
            cwd_stack.append(Path(m_enter.group(1)))
            continue
        m_leave = _MAKE_LEAVE_RE.match(stripped)
        if m_leave is not None:
            if len(cwd_stack) > 1:
                cwd_stack.pop()
            continue
        current_cwd = cwd_stack[-1]
        expanded = _expand_pkg_config(line, cwd=current_cwd, env=env)
        tokens = _tokenize(expanded)
        if not tokens:
            continue
        segment: list[str] = []
        line_changed_dir = False
        for tok in [*tokens, ";"]:
            if tok in _SHELL_BREAKS:
                if segment and Path(segment[0]).name in ("cd", "pushd", "popd"):
                    line_changed_dir = True
                elif (
                    not line_changed_dir
                    and segment
                    and Path(segment[0]).name not in _SKIP_SEGMENT_CMDS
                ):
                    for idx, word in enumerate(segment):
                        if not _is_compiler_token(word, compiler):
                            continue
                        prefix = segment[:idx]
                        if any(_ENV_ASSIGN_RE.match(p) for p in prefix):
                            break
                        argv = segment[idx + 1 :]
                        if "-E" in argv or "-M" in argv or "-MM" in argv:
                            continue
                        if any(
                            source_arg_match(arg, current_cwd, source_real)
                            for arg in argv
                        ):
                            found.append((word, tuple(argv), current_cwd))
                            break
                segment = []
                continue
            segment.append(tok)
    distinct = list(dict.fromkeys(found))
    if not distinct:
        return None
    if len(distinct) > 1:
        raise BuildContextUnavailable(
            f"ambiguous tools compile commands for {source_real}: {len(distinct)} variants"
        )
    return distinct[0]


def _append_isystem_if_absent(
    argv: tuple[str, ...], include_dir: Path
) -> tuple[str, ...]:
    target = str(include_dir)
    for idx, arg in enumerate(argv):
        if arg == target and idx > 0 and argv[idx - 1] in ("-isystem", "-I"):
            return argv
        if arg in (f"-isystem{target}", f"-I{target}"):
            return argv
    return (*argv, "-isystem", target)


def _run_tools_dry_make(
    cwd: Path,
    env: dict[str, str],
    make_args: list[str],
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            ["make", "-n", "-B", *make_args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            errors="surrogateescape",
            timeout=DRY_RUN_TIMEOUT,
            env=env,
        )
    except subprocess.TimeoutExpired as exc:
        raise KbuildError(
            f"tools make -n timed out after {DRY_RUN_TIMEOUT}s in {cwd}"
        ) from exc
    except OSError as exc:
        raise KbuildError(f"tools make could not run: {exc}") from exc


def tools_compile_command(
    root: Path,
    rel: str,
    arch: str | None = None,
    *,
    compiler: str = "clang",
) -> CommandContext:
    """Resolve a compile command for a ``tools/`` source file via its nearest
    subproject ``Makefile``."""
    require_linux_kernel_tree(root)
    arch = arch or arch_for_file(rel, root)
    mf_dir = _tools_makefile_dir(root, rel)
    if mf_dir is None:
        raise BuildContextUnavailable(f"no tools subproject Makefile covers {rel}")
    uses_uapi = _tools_uses_uapi_headers(root, mf_dir)
    # Resolve the headers install before the memo lookup: the resolved
    # include directory is part of the memo key, so a candidate↔pristine
    # alternation within one worktree (different snapshots, different
    # installs) can never serve a context built for the other state.
    hdr_include_dir = ensure_headers_installed(root, arch) if uses_uapi else None
    sig = _tools_context_signature(root, mf_dir, arch, uses_uapi)
    key = (str(root), arch, compiler, rel, sig, str(hdr_include_dir))
    cached = _COMMANDS.get(key)
    if cached is not None:
        return cached
    tools_out = compiler_out_dir(root, arch, compiler) / "tools" / mf_dir
    tools_out.mkdir(parents=True, exist_ok=True)
    _exclude_out_dir(root)

    mf_path = root / mf_dir
    sub_rel = Path(rel).relative_to(mf_dir).as_posix()
    stem = sub_rel.removesuffix(".c")
    source_real = os.path.realpath(str(root / rel))
    base_vars = [f"ARCH={arch}"]
    if hdr_include_dir is not None:
        base_vars.append(f"KHDR_INCLUDES=-isystem {hdr_include_dir}")
    env = {**os.environ, **kbuild_env(arch, compiler), "LC_ALL": "C"}

    compiler_variants = (["LLVM=1"], ["CC=clang"]) if compiler == "clang" else ([],)
    probes: list[tuple[list[str], str | None, bool]] = [
        (["-r", f"OUTPUT={tools_out}"], f"{tools_out}/{stem}", False),
        (["-r", f"OUTPUT={tools_out}/"], f"{tools_out}/{stem}", False),
        ([], Path(mf_dir).name, True),
        ([f"OUTPUT={tools_out}"], None, True),
        (["-r"], f"{stem}.o", False),
    ]
    for extra_vars, goal, authoritative_build in probes:
        for comp_vars in compiler_variants:
            args = [*base_vars, *extra_vars, *comp_vars]
            if goal:
                args.append(goal)
            proc = _run_tools_dry_make(mf_path, env, args)
            if proc.returncode != 0:
                continue
            parsed = _tools_command_from_transcript(
                proc.stdout, mf_path, source_real, compiler, env=env
            )
            if parsed is None:
                if authoritative_build:
                    raise BuildContextUnavailable(
                        f"{mf_dir} build does not compile {rel} under {arch} ({compiler})"
                    )
                continue
            compiler_bin, argv, cmd_cwd = parsed
            if hdr_include_dir is not None:
                argv = _append_isystem_if_absent(argv, hdr_include_dir)
            ctx = CommandContext(
                argv=argv,
                cwd=cmd_cwd,
                owner_dir=mf_dir,
                source_abs=str(root / rel),
                arch=arch,
                compiler_bin=compiler_bin,
            )
            _COMMANDS[key] = ctx
            return ctx
    raise BuildContextUnavailable(
        f"no tools Makefile rule compiles {rel} under {arch} ({compiler})"
    )


def single_tu_flags(ctx: CommandContext) -> list[str]:
    """Compiler flags from *ctx* for single-translation-unit checking or
    object compilation: drops ``-c``, output/dep flags, linker flags, and
    source/object inputs while preserving include/macro flags and their args."""
    flags: list[str] = []
    source_real = os.path.realpath(ctx.source_abs)
    skip_next = False
    keep_next = False
    for arg in ctx.argv:
        if skip_next:
            skip_next = False
            continue
        if keep_next:
            flags.append(arg)
            keep_next = False
            continue
        if arg in _VALUE_DROP_FLAGS:
            skip_next = True
            continue
        if arg in _VALUE_KEEP_FLAGS:
            flags.append(arg)
            keep_next = True
            continue
        if (
            arg in ("-c", "-MD", "-MMD", "-MP", "-MG")
            or arg.startswith(
                ("-Wp,-MMD,", "-Wp,-MD,", "-Wp,-MF,", "-Wp,-MT,", "-Wp,-MQ,")
            )
            or arg == "-flto"
            or arg.startswith("-flto=")
            or arg.startswith(("-l", "-L", "-Wl,"))
            or arg in ("-static", "-shared", "-pie", "-no-pie", "-rdynamic")
        ):
            continue
        if source_arg_match(arg, ctx.cwd, source_real) or source_arg_match(
            arg, ctx.cwd.parent, source_real
        ):
            continue
        if not arg.startswith("-") and (
            arg.endswith((".c", ".o", ".a", ".so")) or ".so." in Path(arg).name
        ):
            continue
        flags.append(arg)
    return flags


def compile_command(root: Path, rel: str, arch: str | None = None) -> CommandContext:
    """The Kbuild compile command for ``root/rel`` under its architecture's
    configuration (:func:`arch_for_file` unless *arch* is given).

    For files under ``tools/``, resolves the compile command from the nearest
    tools subproject ``Makefile`` instead of top-level Kbuild.
    Raises :class:`BuildContextUnavailable` when no ancestor build compiles
    the file under that configuration.
    """
    arch = arch or arch_for_file(rel, root)
    if is_tools_path(rel):
        return tools_compile_command(root, rel, arch=arch, compiler="clang")
    key = (str(root), arch, "clang", rel, "")
    cached = _COMMANDS.get(key)
    if cached is not None:
        return cached
    ensure_prepared(root, arch)
    source_abs = str(root / rel)
    tried: list[str] = []
    for owner in ancestor_dirs(rel):
        goal = f"{owner}/"
        transcript = dry_transcript(root, goal, arch)
        argv = _command_from_transcript(transcript, root, rel)
        if argv is None:
            tried.append(owner)
            continue
        ctx = CommandContext(
            argv=argv,
            cwd=compiler_out_dir(root, arch, "clang"),
            owner_dir=owner,
            source_abs=source_abs,
            arch=arch,
        )
        _COMMANDS[key] = ctx
        return ctx
    raise BuildContextUnavailable(
        f"no ancestor build compiles {rel} under {arch} (tried: {tried or 'none'})"
    )


# One include on the path from an includer ``.c`` file to a header: the
# including file, the include specifier as written, whether it was quoted,
# and the included file (all project-relative).
_IncludeHop = tuple[str, str, bool, str]


def includer_sources(
    root: Path, header_rel: str, arch: str | None = None
) -> list[CommandContext]:
    """Compile commands of up to ``HEADER_INCLUDER_LIMIT`` real includer ``.c``
    files, nearest to the header first.

    An include counts only when it resolves to the header through the
    includer's own ``-I`` roots (a bare basename match is not a resolution).
    A header that no ``.c`` file includes directly is followed through the
    headers that include it (:data:`HEADER_INCLUDE_DEPTH` header hops,
    :data:`HEADER_INCLUDE_FANOUT` of them per hop) until ``.c`` includers are
    found; every include of that chain must resolve under the includer's own
    compile command.
    """
    arch = arch or arch_for_file(header_rel, root)
    parts = Path(header_rel).parts
    resolved: list[CommandContext] = []
    # The headers whose includers the current hop examines, and for every
    # header reached the include chain that leads to it.
    frontier = [header_rel]
    chains: dict[str, list[_IncludeHop]] = {header_rel: []}
    textual_c = 0
    for hop in range(HEADER_INCLUDE_DEPTH + 1):
        # ``.c`` includers of the frontier with the chain that reaches each.
        candidates: dict[str, list[_IncludeHop]] = {}
        reached: set[str] = set()
        for node in frontier:
            for includer, (spec, quoted) in _textual_includers(root, node).items():
                chain = [*chains[node], (includer, spec, quoted, node)]
                if includer.endswith(".h"):
                    if includer not in chains:
                        chains[includer] = chain
                        reached.add(includer)
                else:
                    if hop == 0:
                        textual_c += 1
                    candidates.setdefault(includer, chain)
        for includer, chain in sorted(
            candidates.items(), key=lambda item: _proximity(item[0], parts)
        ):
            if len(resolved) >= HEADER_INCLUDER_LIMIT:
                break
            try:
                ctx = compile_command(root, includer, arch)
            except BuildContextUnavailable:
                continue
            if all(
                _include_resolves(
                    root,
                    ctx,
                    spec,
                    quoted,
                    including,
                    os.path.realpath(str(root / included)),
                )
                for including, spec, quoted, included in chain
            ):
                resolved.append(ctx)
        if len(resolved) >= HEADER_INCLUDER_LIMIT or not reached:
            break
        frontier = sorted(reached, key=lambda hit: _proximity(hit, parts))[
            :HEADER_INCLUDE_FANOUT
        ]
    if not resolved:
        raise BuildContextUnavailable(
            f"c_linux_kernel: no includer translation unit resolved for {header_rel} "
            f"({textual_c} textual includers)"
        )
    return resolved


def _textual_includers(root: Path, target: str) -> dict[str, tuple[str, bool]]:
    """``{file: (include specifier, quoted)}`` of the ``.c`` and ``.h`` files
    whose text has an ``#include`` of *target* under one of its path suffixes
    (``linux/foo.h`` and ``foo.h`` for ``include/linux/foo.h``); the longest
    matching specifier is the one that resolves."""
    parts = Path(target).parts
    includers: dict[str, tuple[str, bool]] = {}
    for depth in range(len(parts)):
        spec = "/".join(parts[depth:])
        for quoted in (False, True):
            form = f'#include "{spec}"' if quoted else f"#include <{spec}>"
            try:
                proc = subprocess.run(
                    [
                        "git",
                        "-C",
                        str(root),
                        "grep",
                        "--untracked",
                        "-l",
                        "-F",
                        "-e",
                        form,
                        "--",
                        "*.c",
                        "*.h",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
            except subprocess.TimeoutExpired as exc:
                raise KbuildError(f"git grep timed out after 60s for {form}") from exc
            except OSError as exc:
                raise KbuildError(f"git grep could not run for {form}: {exc}") from exc
            if proc.returncode not in (0, 1):
                raise KbuildError(
                    f"git grep rc={proc.returncode} for {form}: {proc.stderr.strip()[:200]}"
                )
            for hit in proc.stdout.splitlines():
                if not hit.endswith((".c", ".h")):
                    continue
                prior = includers.get(hit)
                if prior is None or (len(spec), quoted) > (len(prior[0]), prior[1]):
                    includers[hit] = (spec, quoted)
    return includers


def _proximity(path: str, header_parts: tuple[str, ...]) -> tuple[int, str]:
    """Sort key placing the file sharing more leading directories with the
    header first; paths tie alphabetically."""
    common = 0
    for a, b in zip(Path(path).parts, header_parts):
        if a != b:
            break
        common += 1
    return (-common, path)


def _include_roots(ctx: CommandContext, *, quoted: bool = False) -> list[str]:
    """Search directories of a compile command's include flags in compiler
    search order: ``-iquote`` (for *quoted* includes) → ``-I`` → ``-isystem``
    → ``-idirafter``, resolving relative paths against ``ctx.cwd``."""
    iquote_dirs: list[str] = []
    i_dirs: list[str] = []
    isystem_dirs: list[str] = []
    idirafter_dirs: list[str] = []
    buckets = {
        "-iquote": iquote_dirs,
        "-I": i_dirs,
        "-isystem": isystem_dirs,
        "-idirafter": idirafter_dirs,
    }
    index = 0
    while index < len(ctx.argv):
        arg = ctx.argv[index]
        if arg in buckets and index + 1 < len(ctx.argv):
            buckets[arg].append(os.path.join(str(ctx.cwd), ctx.argv[index + 1]))
            index += 2
            continue
        for flag, bucket in buckets.items():
            if arg.startswith(flag) and len(arg) > len(flag):
                bucket.append(os.path.join(str(ctx.cwd), arg[len(flag) :]))
                break
        index += 1
    return [*(iquote_dirs if quoted else []), *i_dirs, *isystem_dirs, *idirafter_dirs]


def _include_resolves(
    root: Path,
    ctx: CommandContext,
    specifier: str,
    quoted: bool,
    including_file: str,
    target_abs: str,
) -> bool:
    """Whether ``#include <specifier>`` (the quoted form when *quoted*) as
    written in *including_file* (project-relative) resolves to the file at
    *target_abs* under *ctx*: the first search directory holding the
    specifier is the file the compiler reads."""
    directories = _include_roots(ctx, quoted=quoted)
    if quoted:
        directories.insert(0, str(root / Path(including_file).parent))
    for directory in directories:
        candidate = os.path.realpath(os.path.join(directory, specifier))
        if candidate == target_abs:
            return True
        if os.path.isfile(candidate):
            # Another file of that name shadows the target here.
            return False
    return False


def generate_missing_header(
    root: Path,
    owner_dirs: list[str],
    specifier: str,
    arch: str = DEFAULT_ARCH,
    *,
    object_targets: Sequence[str] = (),
) -> bool:
    """Build a missing generated header via Kbuild or its generator command.

    A ``True`` return means the header was generated (or a generator ran);
    whether the header resolves the include is decided by re-running the
    analysis.

    *specifier* is the include path as written (``flask.h``).  First attempts
    Kbuild's ``single-targets=%.h`` rule for the header target extracted from
    the owner transcript (so Kbuild builds ``hostprogs`` and output directories
    along the dependency graph), then falls back to running the standalone
    generator segment, and finally to building the caller's ``.o`` target(s).
    """
    kbuild_owners = [
        owner
        for owner in owner_dirs
        if owner != "tools" and not owner.startswith("tools/")
    ]
    if not kbuild_owners:
        return False
    basename = specifier.rsplit("/", 1)[-1]
    out_dir = compiler_out_dir(root, arch, "clang")
    out_resolved = out_dir.resolve()
    candidate_targets: list[str] = []
    for owner in kbuild_owners:
        transcript = dry_transcript(root, f"{owner}/", arch)
        for line in transcript.splitlines():
            if basename not in line:
                continue
            tokens = _tokenize(line)
            if tokens is None:
                continue
            segment: list[str] = []
            for token in [*tokens, ";"]:
                if token == ";":
                    if segment and _segment_generates(segment, basename):
                        target = _header_target_from_segment(
                            segment, specifier, basename, out_resolved
                        )
                        if target is not None and target not in candidate_targets:
                            candidate_targets.append(target)
                        if target is not None and _make_header_target(
                            root, arch, target, out_dir
                        ):
                            return True
                        if _run_generator(root, segment, arch) and (
                            (out_dir / target).is_file()
                            if target is not None
                            else _header_exists_in_out(
                                out_dir, kbuild_owners, specifier
                            )
                        ):
                            return True
                    segment = []
                    continue
                segment.append(token)
    return _make_object_header_fallback(
        root, arch, kbuild_owners, specifier, object_targets, candidate_targets, out_dir
    )


def _header_target_from_segment(
    segment: list[str], specifier: str, basename: str, out_resolved: Path
) -> str | None:
    """Return the first generated-header output path inside *out_resolved*."""
    has_dir = "/" in specifier
    for want_spec in (True, False) if has_dir else (False,):
        for token in segment:
            if want_spec:
                if token != specifier and not token.endswith(f"/{specifier}"):
                    continue
            elif token != basename and not token.endswith(f"/{basename}"):
                continue
            path = Path(token)
            if path.is_absolute():
                try:
                    return str(path.resolve().relative_to(out_resolved))
                except ValueError:
                    continue
            rel = token.removeprefix("./")
            if not rel or ".." in Path(rel).parts:
                continue
            resolved = (out_resolved / rel).resolve()
            if resolved.is_relative_to(out_resolved):
                return rel
    return None


def _header_exists_in_out(
    out_dir: Path, owner_dirs: Sequence[str], specifier: str
) -> bool:
    clean_spec = specifier.lstrip("/")
    if not clean_spec or ".." in Path(clean_spec).parts:
        return False
    candidates = [out_dir / "include" / clean_spec]
    candidates.extend(out_dir / owner / clean_spec for owner in owner_dirs)
    return any(path.is_file() for path in candidates)


def _make_header_target(root: Path, arch: str, target: str, out_dir: Path) -> bool:
    log.info("kbuild: building generated header target {}", target)
    try:
        proc = _make(
            root,
            arch,
            "clang",
            "single-targets=%.h",
            target,
            timeout=GENERATION_TIMEOUT,
        )
    except KbuildError as exc:
        log.warning("kbuild: single-targets=%.h {} failed: {}", target, exc)
        return False
    if proc.returncode == 0 and (out_dir / target).is_file():
        return True
    log.debug(
        "kbuild: single-targets=%.h {} rc={}: {}",
        target,
        proc.returncode,
        (proc.stderr or proc.stdout).strip()[-200:],
    )
    return False


def _make_object_header_fallback(
    root: Path,
    arch: str,
    owner_dirs: Sequence[str],
    specifier: str,
    object_targets: Sequence[str],
    candidate_targets: Sequence[str],
    out_dir: Path,
) -> bool:
    for obj_target in object_targets:
        log.info("kbuild: building object {} for generated headers", obj_target)
        try:
            _make(root, arch, "clang", obj_target, timeout=GENERATION_TIMEOUT)
        except KbuildError as exc:
            log.warning("kbuild: object fallback {} failed: {}", obj_target, exc)
            continue
        if candidate_targets:
            if any((out_dir / target).is_file() for target in candidate_targets):
                return True
        elif _header_exists_in_out(out_dir, owner_dirs, specifier):
            return True
    return False


def _segment_generates(segment: list[str], basename: str) -> bool:
    if not segment or Path(segment[0]).name in {
        "echo",
        "trap",
        "rm",
        "printf",
        "make",
        ":",
        "if",
        "then",
        "fi",
    }:
        return False
    if "-c" in segment or "-E" in segment:
        return False
    return any(t == basename or t.endswith("/" + basename) for t in segment)


def _run_generator(root: Path, segment: list[str], arch: str = DEFAULT_ARCH) -> bool:
    log.info("kbuild: generating header via {}", " ".join(segment[:4]))
    try:
        proc = subprocess.run(
            segment,
            cwd=str(compiler_out_dir(root, arch, "clang")),
            capture_output=True,
            text=True,
            errors="surrogateescape",
            timeout=GENERATION_TIMEOUT,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        log.warning("kbuild: generator failed {}: {}", segment[0], exc)
        return False
    if proc.returncode != 0:
        log.warning(
            "kbuild: generator rc={}: {}",
            proc.returncode,
            (proc.stderr or proc.stdout).strip()[-300:],
        )
        return False
    return True


__all__ = [
    "DEFAULT_ARCH",
    "BuildContextUnavailable",
    "CommandContext",
    "GENERATION_ROUNDS",
    "HEADER_INCLUDE_DEPTH",
    "HEADER_INCLUDE_FANOUT",
    "HEADER_INCLUDER_LIMIT",
    "KbuildError",
    "is_linux_kernel_tree",
    "is_tools_path",
    "require_linux_kernel_tree",
    "ancestor_dirs",
    "arch_for_file",
    "includer_sources",
    "compile_command",
    "tools_compile_command",
    "single_tu_flags",
    "dry_transcript",
    "ensure_headers_installed",
    "ensure_prepared",
    "generate_missing_header",
]
