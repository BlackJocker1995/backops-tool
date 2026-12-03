"""Task artifacts and daemon-owned resource cleanup."""

import subprocess
from types import SimpleNamespace


from shared.runner.task_artifacts import (
    cleanup_docker_containers,
    publish_artifacts,
    register_docker_container,
    save_patch,
)


def test_worker_stages_patch_until_coordinator_publishes(tmp_path, monkeypatch):
    task = tmp_path / "task"
    monkeypatch.setenv("BACKOPS_TASK_DIR", str(task))
    destination = tmp_path / "formal.patch"
    destination.write_text("old")
    assert save_patch("new", destination) == destination
    assert destination.read_text() == "old"
    assert publish_artifacts(task) == [destination]
    assert destination.read_text() == "new"


def test_supervisor_removes_only_registered_container(tmp_path, monkeypatch):
    monkeypatch.setenv("BACKOPS_TASK_DIR", str(tmp_path))
    register_docker_container("owned-container")
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(stdout="owned-container\n", returncode=0)

    monkeypatch.setattr("shared.runner.task_artifacts.subprocess.run", run)
    assert cleanup_docker_containers(tmp_path) == []
    assert calls[-1] == ["docker", "rm", "-f", "owned-container"]
    assert not list((tmp_path / "containers").glob("*.json"))


def test_failed_container_cleanup_retains_registration(tmp_path, monkeypatch):
    monkeypatch.setenv("BACKOPS_TASK_DIR", str(tmp_path))
    register_docker_container("owned-container")

    def fail(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, 15)

    monkeypatch.setattr("shared.runner.task_artifacts.subprocess.run", fail)
    assert cleanup_docker_containers(tmp_path)
    assert (tmp_path / "containers" / "owned-container.json").exists()
