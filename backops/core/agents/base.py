"""Shared Agno invocation and token accounting for recovery agents."""

from __future__ import annotations

from types import SimpleNamespace

from loguru import logger

from backops.core.logging import RESPONSE_WIDTH, flat
from shared.llm.client import AgentRunOutcome, create_tool_agent, run_agent_sync
from shared.llm.runtime import ToolRunState
from shared.llm.usage import TokenUsage


class RecoveryAgent:
    """Invoke recovery tools and accumulate reported usage across attempts."""

    def __init__(self, provider: SimpleNamespace, model: str = "") -> None:
        self._provider = provider
        self._model = model
        self._token_usage: int | float = 0
        self._token_usage_details = TokenUsage()
        self._llm_called = False
        self._llm_cache: dict[float | None, object] = {}

    @property
    def token_usage(self) -> int | float:
        return self._token_usage

    @property
    def llm_called(self) -> bool:
        return self._llm_called

    def reset_token_usage(self) -> None:
        self._token_usage = 0
        self._token_usage_details = TokenUsage()
        self._llm_called = False

    @property
    def token_usage_details(self) -> TokenUsage:
        return self._token_usage_details

    def _accumulate_usage(self, usage: TokenUsage) -> None:
        self._token_usage_details += usage
        # Keep reported subtotals even when a later response omits usage fields.
        self._token_usage += (usage.input_tokens or 0) + (usage.output_tokens or 0)

    def _invoke_agent(
        self,
        *,
        system_message: str,
        toolkit,
        prompt: str,
        request_timeout_s: float | None = None,
        **agent_kwargs,
    ) -> AgentRunOutcome | None:
        """Run the current tools; exhausted, unsubmitted candidates stay rejected."""
        log = logger.bind(component=type(self).__name__)
        tool_call_limit = agent_kwargs.pop("tool_call_limit", 30)
        completion = agent_kwargs.pop("completion", None)
        pause_for_llm = agent_kwargs.pop("pause_for_llm", None)
        request_timeout_fn = agent_kwargs.pop("request_timeout_fn", None)
        post_turn_check = agent_kwargs.pop("post_turn_check", None)
        continuation_prompt = agent_kwargs.pop("continuation_prompt", None)
        max_continuations = agent_kwargs.pop("max_continuations", None)
        cached_llm = self._llm_cache.get(request_timeout_s)
        if cached_llm is not None:
            agent_kwargs["llm"] = cached_llm
        agent = create_tool_agent(
            provider=self._provider,
            model=self._model,
            system_message=system_message,
            toolkit=toolkit,
            request_timeout_s=request_timeout_s,
            **agent_kwargs,
        )
        if cached_llm is None and getattr(agent, "model", None) is not None:
            self._llm_cache[request_timeout_s] = agent.model
        outcome = None
        try:
            self._llm_called = True
            run_kwargs: dict[str, object] = {}
            if pause_for_llm is not None:
                run_kwargs["pause_for_llm"] = pause_for_llm
            if request_timeout_fn is not None:
                run_kwargs["request_timeout_fn"] = request_timeout_fn
            if post_turn_check is not None:
                run_kwargs["post_turn_check"] = post_turn_check
            if continuation_prompt is not None:
                run_kwargs["continuation_prompt"] = continuation_prompt
            if max_continuations is not None:
                run_kwargs["max_continuations"] = max_continuations
            outcome = run_agent_sync(
                agent,
                prompt,
                stream=bool(getattr(self._provider, "stream", False)),
                tool_call_limit=tool_call_limit,
                completion=completion,
                **run_kwargs,
            )
        finally:
            self._accumulate_usage(
                outcome.usage if outcome is not None else agent.model.run_state.usage
            )
            if getattr(agent, "model", None) is not None:
                agent.model.run_state = ToolRunState()
        if outcome.budget_exhausted:
            log.warning(
                "agent stopped by the tool-call budget ({}/{})",
                outcome.tool_calls,
                tool_call_limit,
            )
            return None
        log.debug(
            "agent exit | reason=terminal tool_calls={}/{} output_type={} content={}",
            outcome.tool_calls,
            tool_call_limit,
            type(outcome.output).__name__,
            flat(str(outcome.output), RESPONSE_WIDTH),
        )
        return outcome
