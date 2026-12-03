"""Agno debug capture must not mix concurrent instances or console output."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest
from agno.utils import log as agno_log
from loguru import logger

from shared.llm.client import create_tool_agent, run_agent_sync
from shared.llm.logging import instance_agno_log
from tests.llm_model import ScriptedModel, tool_call


@pytest.mark.parametrize("stream", [False, True])
def test_concurrent_agent_logs_are_separate(tmp_path, monkeypatch, capsys, stream):
    barrier = Barrier(2, timeout=10)

    def build_model(provider, model, timeout):
        return ScriptedModel(
            steps=[
                [tool_call("work", {"value": f"{model}-argument"})],
                f"{model}-answer",
            ]
        )

    monkeypatch.setattr("shared.llm.client._build_llm", build_model)

    def run(name):
        def work(value: str) -> str:
            """Return a result after both instances have entered their tool."""
            barrier.wait()
            return f"{value}-result"

        with instance_agno_log(tmp_path / f"{name}.log"):
            agent = create_tool_agent(
                SimpleNamespace(), name, f"{name}-system", tools=[work]
            )
            return run_agent_sync(agent, f"{name}-prompt", stream=stream).output

    project_log = tmp_path / "project.log"
    sink = logger.add(project_log)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            assert list(pool.map(run, ["first", "second"])) == [
                "first-answer",
                "second-answer",
            ]
    finally:
        logger.remove(sink)

    console = capsys.readouterr()
    for name, other in [("first", "second"), ("second", "first")]:
        content = (tmp_path / f"{name}.agno.log").read_text()
        assert f"{name}-system" in content
        assert f"{name}-prompt" in content
        assert f"{name}-argument-result" in content
        assert f"{other}-" not in content
        assert f"{name}-" not in console.out + console.err
        assert f"{name}-" not in project_log.read_text()


def test_log_scope_closes_on_failure_and_restores_parent(tmp_path, monkeypatch):
    import shared.llm.logging as logging_config

    handlers = []
    file_handler = logging_config.logging.FileHandler

    def track_handler(*args, **kwargs):
        handler = file_handler(*args, **kwargs)
        handlers.append(handler)
        return handler

    monkeypatch.setattr(logging_config.logging, "FileHandler", track_handler)
    with instance_agno_log(tmp_path / "outer.log"):
        agno_log.log_error("outer-before")
        with pytest.raises(RuntimeError, match="tool failed"):
            with instance_agno_log(tmp_path / "inner.log"):
                agno_log.log_error("inner-failure")
                raise RuntimeError("tool failed")
        agno_log.log_error("outer-after")
    assert all(handler.stream is None for handler in handlers)
    outer = (tmp_path / "outer.agno.log").read_text()
    inner = (tmp_path / "inner.agno.log").read_text()
    assert "outer-before" in outer and "outer-after" in outer
    assert "inner-failure" not in outer
    assert "inner-failure" in inner and "outer-" not in inner

    with instance_agno_log(tmp_path / "inner.log"):
        agno_log.log_error("replacement-run")
    replacement = (tmp_path / "inner.agno.log").read_text()
    assert "replacement-run" in replacement
    assert "inner-failure" not in replacement
