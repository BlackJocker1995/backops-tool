"""Sequential Agno tool dispatch with exact JSON values and explicit stop checks."""

from __future__ import annotations

import json
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Callable

from agno.metrics import RunMetrics
from agno.models.response import ModelResponseEvent
from agno.tools.function import Function, FunctionCall, FunctionExecutionResult
from pydantic import ValidationError

from shared.llm.usage import TokenUsage
from shared.runner.timeout import check_instance_timeout


class ToolArgumentError(ValueError):
    """The model exhausted its tool-argument correction budget."""


class ProjectFunctionCall(FunctionCall):
    """Return argument errors as feedback; propagate tool execution failures."""

    def execute(self) -> FunctionExecutionResult:
        if self.error is not None:
            return FunctionExecutionResult(status="failure", error=self.error)
        try:
            self.result = self.function.entrypoint(**(self.arguments or {}))
        except ValidationError as exc:
            self.error = str(exc)
            return FunctionExecutionResult(status="failure", error=self.error)
        return FunctionExecutionResult(status="success", result=self.result)


@dataclass
class ToolRunState:
    """State for exactly one synchronous agent run."""

    limit: int = 30
    completion: Callable[[], str | None] | None = None
    tool_calls: int = 0
    argument_errors: int = 0
    max_argument_errors: int = 5
    output: str | None = None
    budget_exhausted: bool = False
    error: Exception | None = None
    prior_usage: TokenUsage = field(default_factory=TokenUsage)
    metrics: RunMetrics = field(default_factory=RunMetrics)
    pause_for_llm: Callable[[], Any] | None = None
    request_timeout_fn: Callable[[], float | None] | None = None
    post_turn_check: Callable[[list[FunctionCall]], str | None] | None = None

    @property
    def usage(self) -> TokenUsage:
        return self.prior_usage + TokenUsage.from_agno(self.metrics)


class SequentialToolModel:
    """Use Agno's response loop with project-specific tool execution rules.

    Agno's default dispatch strips string values and catches tool exceptions.
    Patch payloads require exact JSON values and checker failures must abort.
    Each call is checked before its successor, including calls in one response.
    """

    run_state: ToolRunState

    def invoke(self, *args, **kwargs):
        from shared.llm.usage_progress import (
            request_started,
            request_finished,
            response_usage,
        )

        request_started()
        result = super().invoke(*args, **kwargs)
        request_finished(response_usage(result))
        return result

    def invoke_stream(self, *args, **kwargs):
        from shared.llm.usage_progress import (
            request_started,
            request_finished,
            response_usage,
        )

        request_started()
        last_usage = TokenUsage.from_chat(None)
        for chunk in super().invoke_stream(*args, **kwargs):
            usage = response_usage(chunk)
            if usage.total_tokens is not None:
                last_usage = usage
            yield chunk
        request_finished(last_usage)

    def get_client(self, *args, **kwargs):
        """Return the underlying client, with per-request timeout clamping when active."""
        client = super().get_client(*args, **kwargs)
        override = getattr(self, "_active_request_timeout", None)
        if override is not None and hasattr(client, "with_options"):
            return client.with_options(timeout=override)
        return client

    def _prepare_request_timeout(self) -> float | None:
        """Compute remaining timeout for the upcoming model request, or abort if exhausted."""
        fn = getattr(self.run_state, "request_timeout_fn", None)
        if fn is None:
            return None
        remaining = fn()
        if remaining is not None and remaining <= 0:
            raise TimeoutError("Group repair budget exceeded before model request")
        return max(1.0, remaining) if remaining is not None else None

    def _pause_context(self):
        """Context manager pausing any active group budget while waiting on the LLM."""
        fn = getattr(self.run_state, "pause_for_llm", None)
        return fn() if fn is not None else nullcontext()

    def response(self, *args, **kwargs):
        check_instance_timeout("model response")
        self.run_state.metrics = kwargs["run_response"].metrics
        try:
            self._active_request_timeout = self._prepare_request_timeout()
            with self._pause_context():
                return super().response(*args, **kwargs)
        except Exception as exc:
            self.run_state.error = exc
            raise
        finally:
            self._active_request_timeout = None

    def response_stream(self, *args, **kwargs):
        check_instance_timeout("model response")
        self.run_state.metrics = kwargs["run_response"].metrics
        try:
            self._active_request_timeout = self._prepare_request_timeout()
            with self._pause_context():
                yield from super().response_stream(*args, **kwargs)
        except Exception as exc:
            self.run_state.error = exc
            raise
        finally:
            self._active_request_timeout = None

    def get_function_calls_to_run(self, assistant_message, messages, functions=None):
        calls = []
        for tool_call in assistant_message.tool_calls or []:
            spec = tool_call.get("function") or {}
            name = spec.get("name") or "unknown"
            function = (functions or {}).get(name)
            error = None
            arguments = None
            if function is None:
                error = f"Unknown tool: {name}. Use a registered tool."
                function = Function(name=name)
            else:
                raw = spec.get("arguments")
                try:
                    arguments = json.loads(raw) if isinstance(raw, str) else raw
                    if arguments is None:
                        arguments = {}
                    if not isinstance(arguments, dict):
                        raise ValueError("arguments must be a JSON object")
                except (TypeError, ValueError) as exc:
                    error = f"Invalid JSON tool arguments: {exc}. Correct and retry."
            calls.append(
                ProjectFunctionCall(
                    function=function,
                    call_id=tool_call.get("id"),
                    arguments=arguments if error is None else None,
                    error=error,
                )
            )
        return calls

    def run_function_calls(
        self,
        function_calls,
        function_call_results,
        *args,
        **kwargs,
    ):
        state = self.run_state
        executed_calls: list[FunctionCall] = []
        last_completed_execution = None
        for call in function_calls:
            check_instance_timeout("tool call execution")
            if state.output is not None or state.budget_exhausted:
                break
            state.tool_calls += 1
            for event in super().run_function_calls(
                [call], function_call_results, *args, **kwargs
            ):
                if getattr(
                    event, "event", None
                ) == ModelResponseEvent.tool_call_completed.value and getattr(
                    event, "tool_executions", None
                ):
                    last_completed_execution = event.tool_executions[-1]
                yield event
            executed_calls.append(call)
            if call.error is not None:
                state.argument_errors += 1
                if state.argument_errors > state.max_argument_errors:
                    raise ToolArgumentError(call.error)
            if state.completion is not None:
                state.output = state.completion()
            state.budget_exhausted = (
                state.output is None and state.tool_calls >= state.limit
            )
            if state.output is not None or state.budget_exhausted:
                function_call_results[-1].stop_after_tool_call = True
                break
        if (
            state.output is None
            and not state.budget_exhausted
            and state.post_turn_check is not None
            and executed_calls
        ):
            note = state.post_turn_check(executed_calls)
            if state.completion is not None:
                state.output = state.completion()
            if note and function_call_results:
                last = function_call_results[-1]
                last.content = f"{last.content}\n\n{note}" if last.content else note
                if last_completed_execution is not None:
                    last_completed_execution.result = str(last.content)
            if state.output is not None and function_call_results:
                function_call_results[-1].stop_after_tool_call = True
                if last_completed_execution is not None:
                    last_completed_execution.stop_after_tool_call = True
