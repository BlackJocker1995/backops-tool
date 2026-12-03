"""Read blob contents from a git repository.

``read_blob`` reads one path at a ref; ``RefBlobCache`` repeats one ref's
reads with a per-path cache (absent paths and git failures cache ``None``);
``read_blobs_at_ref`` reads many paths in one ``git cat-file --batch`` call.
"""

from __future__ import annotations

import subprocess
from pathlib import Path


def read_blob(project_path: Path, ref: str, path: str) -> str | None:
    """Content of ``ref:path``; ``None`` when git cannot resolve it."""
    result = subprocess.run(
        ["git", "-C", str(project_path), "show", f"{ref}:{path}"],
        capture_output=True,
        text=True,
        errors="replace",
    )
    return result.stdout if result.returncode == 0 else None


class RefBlobCache:
    """Blob contents of one ref, read once per path and cached."""

    def __init__(self, project_path: Path, ref: str) -> None:
        self._project_path = project_path
        self._ref = ref
        self._blobs: dict[str, str | None] = {}

    def read(self, path: str) -> str | None:
        """Content of *path* at the ref; ``None`` when absent at the ref."""
        if path not in self._blobs:
            self._blobs[path] = read_blob(self._project_path, self._ref, path)
        return self._blobs[path]


def read_blobs_at_ref(project_path: Path, ref: str, paths: list[str]) -> dict[str, str]:
    """Read *paths* at *ref* with one ``git cat-file --batch`` call.

    Paths absent at *ref* (or not blobs) are left out of the result.  Raises
    ``RuntimeError`` when *ref* does not resolve to a commit or git fails.
    """
    verify = subprocess.run(
        [
            "git",
            "-C",
            str(project_path),
            "rev-parse",
            "--verify",
            "--quiet",
            f"{ref}^{{commit}}",
        ],
        capture_output=True,
        text=True,
    )
    if verify.returncode != 0:
        raise RuntimeError(f"cannot resolve {ref!r} to a commit in {project_path}")
    if not paths:
        return {}

    requests = "".join(f"{ref}:{path}\n" for path in paths).encode("utf-8")
    proc = subprocess.run(
        ["git", "-C", str(project_path), "cat-file", "--batch"],
        input=requests,
        capture_output=True,
    )
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git cat-file --batch failed in {project_path}: {stderr}")

    out = proc.stdout
    pos = 0
    contents: dict[str, str] = {}
    for path in paths:
        header_end = out.index(b"\n", pos)
        header = out[pos:header_end]
        pos = header_end + 1
        if header.endswith(b" missing"):
            continue
        _oid, obj_type, size = header.split(b" ")
        body = out[pos : pos + int(size)]
        pos += int(size) + 1
        if obj_type == b"blob":
            contents[path] = body.decode("utf-8", errors="replace")
    return contents


__all__ = ["RefBlobCache", "read_blob", "read_blobs_at_ref"]
