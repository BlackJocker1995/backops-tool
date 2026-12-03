"""Task-local artifacts; only the coordinator publishes formal patch files."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

from shared.core.durable_files import write_bytes, write_json

TASK_DIR_ENV = "BACKOPS_TASK_DIR"


def task_dir() -> Path | None:
    value = os.environ.get(TASK_DIR_ENV)
    return Path(value) if value else None


def save_patch(content: str, destination: Path) -> Path:
    return save_text_artifact(content, destination)


def save_text_artifact(content: str, destination: Path) -> Path:
    destination = Path(destination)
    root = task_dir()
    raw_bytes = content.encode("utf-8", "surrogateescape")
    if root is None:
        write_bytes(destination, raw_bytes)
        return destination
    key = hashlib.sha256(str(destination.resolve()).encode()).hexdigest()
    staged = root / "artifacts" / key
    write_bytes(staged, raw_bytes)
    write_json(staged.with_suffix(".json"), {"destination": str(destination.resolve())})
    return destination


def publish_artifacts(root: Path) -> list[Path]:
    published = []
    for metadata in sorted((root / "artifacts").glob("*.json")):
        destination = Path(json.loads(metadata.read_text())["destination"])
        write_bytes(destination, metadata.with_suffix("").read_bytes())
        published.append(destination)
    return published


def register_docker_container(name: str) -> None:
    root = task_dir()
    if root is not None:
        write_json(root / "containers" / f"{name}.json", {"name": name})


def cleanup_docker_containers(root: Path) -> list[str]:
    """Remove task-owned daemon containers after terminating task processes."""
    errors = []
    for marker in (root / "containers").glob("*.json"):
        name = json.loads(marker.read_text())["name"]
        try:
            listed = subprocess.run(
                [
                    "docker",
                    "container",
                    "ls",
                    "-a",
                    "--filter",
                    f"name=^/{name}$",
                    "--format",
                    "{{.Names}}",
                ],
                capture_output=True,
                text=True,
                timeout=15,
                check=True,
            )
            if name in listed.stdout.splitlines():
                subprocess.run(
                    ["docker", "rm", "-f", name],
                    capture_output=True,
                    timeout=15,
                    check=True,
                )
            marker.unlink()
        except (OSError, subprocess.SubprocessError) as exc:
            errors.append(f"container cleanup failed for {name}: {exc}")
    return errors


def read_usage(root: Path) -> dict:
    path = root / "usage.json"
    return (
        json.loads(path.read_text())
        if path.exists()
        else {
            "token_usage": 0,
            "token_usage_details": {},
            "usage_complete": False,
        }
    )
