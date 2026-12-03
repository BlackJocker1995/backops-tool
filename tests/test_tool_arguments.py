"""Exact JSON payloads and bounded argument corrections through Agno's real loop."""

import json
from types import SimpleNamespace

import pytest
from agno.tools.function import Function
from pydantic import ValidationError

from shared.llm.client import create_tool_agent, run_agent_sync
from shared.llm.runtime import ToolArgumentError
from tests.llm_model import ScriptedModel, tool_call

SOURCE = "\n\tif ready:\n\t    value = 'False'  \n\t    return value\n\n"


def run_calls(monkeypatch, steps, tools, **kwargs):
    model = ScriptedModel(steps=steps)
    monkeypatch.setattr("shared.llm.client._build_llm", lambda *args: model)
    agent = create_tool_agent(SimpleNamespace(), "", "Test", tools=tools)
    return run_agent_sync(agent, "capture", **kwargs), model


@pytest.mark.parametrize(
    "content,stream",
    [
        (SOURCE, False),
        (SOURCE, True),
        (" False ", False),
        ("null", False),
        ("", False),
    ],
)
def test_dispatch_preserves_source_and_literal_strings(monkeypatch, content, stream):
    received = []

    def capture(content: str) -> str:
        """Capture source text."""
        received.append(content)
        return content

    run_calls(
        monkeypatch,
        [[tool_call("capture", {"content": content})], "done"],
        [capture],
        stream=stream,
    )
    assert received == [content]


def test_dispatch_preserves_raw_json_string_arguments(monkeypatch):
    received = []

    def capture(content: str) -> str:
        """Capture source text."""
        received.append(content)
        return content

    run_calls(
        monkeypatch,
        [[tool_call("capture", json.dumps({"content": SOURCE}))], "done"],
        [capture],
    )
    assert received == [SOURCE]


def test_dispatch_preserves_parsed_dictionary_arguments(monkeypatch):
    received = []

    def capture(content: str) -> str:
        """Capture source text."""
        received.append(content)
        return content

    call = tool_call("capture", {})
    call["function"]["arguments"] = {"content": SOURCE}
    run_calls(monkeypatch, [[call], "done"], [capture])
    assert received == [SOURCE]


def test_dispatch_preserves_nested_json_types(monkeypatch):
    received = []

    def capture_nested(
        content: str,
        flag: bool = False,
        count: int = 0,
        nothing=None,
        nested: dict | None = None,
    ) -> str:
        """Capture structured values."""
        received.append(
            dict(
                content=content, flag=flag, count=count, nothing=nothing, nested=nested
            )
        )
        return content

    arguments = dict(
        content=SOURCE,
        flag=False,
        count=0,
        nothing=None,
        nested={"text": " False ", "values": ["None", True, None]},
    )
    run_calls(
        monkeypatch,
        [[tool_call("capture_nested", arguments)], "done"],
        [capture_nested],
    )
    assert received == [arguments]


@pytest.mark.parametrize(
    "call",
    [
        tool_call("capture", "{broken"),
        tool_call("missing", {}),
        tool_call("capture", "[]"),
        tool_call("capture", {"obsolete": True}),
    ],
)
def test_bad_arguments_produce_tool_feedback(monkeypatch, call):
    received = []

    def capture(content: str) -> str:
        """Capture source text."""
        received.append(content)
        return content

    result, model = run_calls(monkeypatch, [[call], "done"], [capture])
    assert result.output == "done" and received == []
    feedback = [m for m in model.observed[-1] if m.role == "tool"]
    assert feedback and feedback[0].tool_call_error


def test_persistently_broken_calls_end_the_run_loudly(monkeypatch):
    stream = False

    def capture(content: str) -> str:
        """Capture source text."""
        pytest.fail("Invalid calls must not execute")

    with pytest.raises(ToolArgumentError):
        run_calls(
            monkeypatch,
            [[tool_call("missing", {})] for _ in range(6)],
            [capture],
            stream=stream,
        )


def test_schema_errors_can_be_corrected_without_losing_whitespace(monkeypatch):
    received = []

    def capture(content: str) -> str:
        """Capture source text."""
        received.append(content)
        return content

    result, _ = run_calls(
        monkeypatch,
        [
            [tool_call("capture", {"obsolete": True})],
            [tool_call("capture", {"content": SOURCE})],
            "done",
        ],
        [capture],
    )
    assert received == [SOURCE] and result.tool_calls == 2


def test_operator_adapter_tools_reject_obsolete_parameters():
    from backops.core.operator_adapter.toolkit import OperatorAdapterToolkit
    from backops.core.execution.executor import Executor

    kit = OperatorAdapterToolkit(
        operators=[], file_path="test.py", file_content="x = 1\n", executor=Executor()
    )
    finish = Function.from_callable(kit.finish_task)
    edit = Function.from_callable(kit.edit_operator)
    with pytest.raises(ValidationError):
        finish.entrypoint(path="test.py", op_index=0)
    with pytest.raises(ValidationError):
        edit.entrypoint(which="pre", content="x = 1", op_index=0)


def test_locator_submission_rejects_arbitrary_paths():
    from backops.core.locator.toolkit import RemapToolkit
    from backops.core.locator.path_resolver import RetrievalResult

    retrieval = RetrievalResult(
        "source.py",
        None,
        "fixed",
        None,
        "text_context",
        [],
        [],
        True,
        0,
        0,
        0,
        0,
        ["source_preimage_unavailable"],
        0.0,
        0.0,
    )
    kit = RemapToolkit(retrieval)
    submit = Function.from_callable(kit.submit_mapping)
    with pytest.raises(ValidationError):
        submit.entrypoint(path="test.py", reason="found in tree")
    read = Function.from_callable(kit.view_source)
    with pytest.raises(ValidationError):
        read.entrypoint(path="../outside.py", start_line=1, end_line=2)


def test_file_adapter_bash_schema_requires_only_command(tmp_path):
    from backops.core.file_adapter.tools import FileAdapterToolkit

    with FileAdapterToolkit(tmp_path, "test.py") as kit:
        assert list(kit.functions) == ["bash", "view_diff", "finish_task"]
        function = Function.from_callable(kit.bash)
        assert set(function.parameters["properties"]) == {"command"}
        assert function.parameters["required"] == ["command"]
        finish = Function.from_callable(kit.finish_task)
        assert set(finish.parameters["properties"]) == {"summary", "status"}
        assert finish.parameters.get("required", []) == []


def test_unexpected_tool_failure_propagates(monkeypatch):
    stream = False

    def fail() -> str:
        """Raise an infrastructure error."""
        raise RuntimeError("infrastructure unavailable")

    with pytest.raises(RuntimeError, match="infrastructure unavailable"):
        run_calls(monkeypatch, [[tool_call("fail", {})]], [fail], stream=stream)
