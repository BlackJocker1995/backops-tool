"""Agno model factories and the shared synchronous agent entry point."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable, Sequence

import requests
from agno.agent import Agent
from agno.metrics import RunMetrics
from agno.models.deepseek import DeepSeek
from agno.models.google import Gemini
from agno.models.message import Message
from agno.models.openai import OpenAIChat, OpenAIResponses
from agno.run.agent import RunOutput
from loguru import logger

from shared.llm.runtime import SequentialToolModel, ToolRunState
from shared.runner.timeout import check_instance_timeout
from shared.llm.sampling import resolve_sampling as _resolve_sampling
from shared.llm.usage import TokenUsage


@dataclass
class AgnoChat(SequentialToolModel, OpenAIChat):
    """Chat Completions model using sequential project tool dispatch."""


@dataclass
class AgnoResponses(SequentialToolModel, OpenAIResponses):
    """Responses model using sequential project tool dispatch."""


@dataclass
class AgnoGemini(SequentialToolModel, Gemini):
    """Gemini model using sequential project tool dispatch."""


@dataclass
class AgnoDeepSeek(SequentialToolModel, DeepSeek):
    """DeepSeek model using sequential project tool dispatch."""


@dataclass(frozen=True)
class AgentRunOutcome:
    """Final output, reported token usage, and the tool-loop exit state."""

    output: Any
    usage: TokenUsage
    tool_calls: int = 0
    budget_exhausted: bool = False


# Default timeout for one chat-completion request, in seconds.
_REQUEST_TIMEOUT_S = 600

_DEFAULTS = {
    "openai": "gpt-4o",
    "gemini": "gemini-2.0-flash-001",
    "deepseek": "deepseek-chat",
    "glm": "glm-5.3-flash",
}


def _normalize_openai_model_id(model_name: str) -> str:
    """Normalize configured short OpenAI model IDs, retaining sampling profiles."""
    raw = model_name.strip()
    base, sep, profile = raw.partition(":")
    if base.startswith(("5.", "6.")):
        base = f"gpt-{base}"
    return f"{base}{sep}{profile}" if profile else base


def _is_openai_reasoning_model(model_name: str) -> bool:
    name = model_name.lower().split("/")[-1].split(":")[0]
    return name.startswith(("o1", "o3", "o4", "gpt-5", "gpt-6")) or any(
        family in name for family in ("luna", "sol", "terra")
    )


def _is_openai_responses_model(model_name: str) -> bool:
    name = model_name.lower().split("/")[-1].split(":")[0]
    if name.startswith("gpt-6"):
        return True
    if name.startswith("gpt-5."):
        try:
            return int(name.removeprefix("gpt-5.").split("-")[0].split(".")[0]) >= 4
        except ValueError:
            return False
    return False


def resolve_effective_model(
    provider: str | SimpleNamespace,
    model: str = "",
    provider_yml: str | None = None,
    provider_cfg: SimpleNamespace | None = None,
) -> str:
    """Resolve explicit IDs, local server IDs, configured IDs, then defaults."""
    if model:
        return model
    if isinstance(provider, str):
        provider_name = provider.lower().strip()
        if provider_cfg is not None:
            config = provider_cfg
        else:
            from shared.llm.provider import get_default_provider_yml, load_provider

            config = load_provider(
                provider_name, provider_yml or get_default_provider_yml()
            )
    else:
        config = provider
        provider_name = getattr(config, "name", "").lower().strip()
        if not provider_name and hasattr(config, "url"):
            provider_name = "vllm"
    if provider_name == "vllm":
        return _vllm_detect_model(
            getattr(config, "url", ""), getattr(config, "api_key", "") or "EMPTY"
        )
    configured_model = getattr(config, "model", None)
    if configured_model:
        return str(configured_model).strip()
    return _DEFAULTS.get(provider_name, "")


def _vllm_detect_model(url: str, api_key: str = "EMPTY") -> str:
    try:
        response = requests.get(
            f"{url.rstrip('/')}/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=10,
        )
        response.raise_for_status()
        models = response.json().get("data", [])
        if not models:
            logger.error("No models found at local model endpoint {}", url)
            raise SystemExit(1)
        model = models[0]["id"]
        logger.debug("Local server auto-detected model: {}", model)
        return model
    except requests.RequestException as exc:
        logger.error("Failed to reach local model endpoint {}: {}", url, exc)
        raise SystemExit(1) from exc


def _max_tokens(resolved: dict[str, Any]) -> int | None:
    return resolved.get("max_completion_tokens", resolved.get("max_tokens"))


def _retry_kwargs(request_timeout_s: float | None) -> dict[str, int]:
    """Retry policy for one agent's requests.

    A budgeted request must not amplify its timeout: agno retries the whole
    invocation and the OpenAI SDK retries each attempt, so retries stay on
    only for unbudgeted agents.
    """
    if request_timeout_s is not None:
        return {"retries": 0, "max_retries": 0}
    return {"retries": 3}


def _build_vllm(
    provider: SimpleNamespace, model: str, request_timeout_s: float | None = None
) -> AgnoChat:
    key = getattr(provider, "api_key", "") or "EMPTY"
    model = model or _vllm_detect_model(provider.url, key)
    if getattr(provider, "name", "") == "omp":
        # The omp gateway serves the OpenAI catalog (openai-codex upstream):
        # expand short ids like 6.1-terra to gpt-6.1-terra, as the OpenAI
        # builder does; the gateway answers "Unknown model" for the short form.
        model = _normalize_openai_model_id(model)
    resolved = _resolve_sampling(provider, model)
    # ":profile" selects a sampling block only; the endpoint gets the base id
    # (the omp gateway answers "Unknown model" for a suffixed id).
    served_id = model.split(":")[0]
    body = {
        key: resolved[key]
        for key in ("top_k", "min_p", "repetition_penalty", "reasoning_effort")
        if resolved.get(key) is not None
    }
    body.setdefault("top_k", 20)
    template = {
        key: resolved[key]
        for key in ("enable_thinking", "preserve_thinking")
        if resolved.get(key) is not None
    }
    if template:
        body["chat_template_kwargs"] = template
    if resolved.get("thinking_budget") is not None:
        body["custom_params"] = {"thinking_budget": int(resolved["thinking_budget"])}
    kwargs = {
        key: resolved[key]
        for key in ("frequency_penalty", "seed")
        if resolved.get(key) is not None
    }
    for name, default in (
        ("temperature", 0.6),
        ("top_p", 0.95),
        ("presence_penalty", 0.0),
    ):
        if (value := resolved.get(name, default)) is not None:
            kwargs[name] = value
    return AgnoChat(
        id=served_id,
        api_key=key,
        base_url=provider.url,
        timeout=request_timeout_s or _REQUEST_TIMEOUT_S,
        **_retry_kwargs(request_timeout_s),
        max_tokens=_max_tokens(resolved),
        extra_body=body,
        role_map={**OpenAIChat.default_role_map, "system": "system"},
        **kwargs,
    )


def _build_gemini(provider: SimpleNamespace, model: str) -> AgnoGemini:
    resolved = _resolve_sampling(provider, model)
    kwargs = {
        key: resolved[key]
        for key in ("temperature", "top_p", "top_k", "seed")
        if resolved.get(key) is not None
    }
    return AgnoGemini(
        id=model,
        api_key=provider.api_key,
        retries=3,
        max_output_tokens=_max_tokens(resolved),
        **kwargs,
    )


def _build_deepseek(
    provider: SimpleNamespace, model: str, request_timeout_s: float | None = None
) -> AgnoDeepSeek:
    resolved = _resolve_sampling(provider, model)
    kwargs = {
        key: resolved[key]
        for key in (
            "temperature",
            "top_p",
            "presence_penalty",
            "frequency_penalty",
            "seed",
        )
        if resolved.get(key) is not None
    }
    return AgnoDeepSeek(
        id=model,
        api_key=provider.api_key,
        timeout=request_timeout_s or _REQUEST_TIMEOUT_S,
        **_retry_kwargs(request_timeout_s),
        max_tokens=_max_tokens(resolved),
        **kwargs,
    )


def _build_openai(
    provider: SimpleNamespace, model: str, request_timeout_s: float | None = None
) -> AgnoChat | AgnoResponses:
    raw_model = model or getattr(provider, "model", None) or _DEFAULTS["openai"]
    normalized = _normalize_openai_model_id(raw_model)
    actual_model = normalized.split(":")[0]
    resolved = _resolve_sampling(provider, normalized)
    if not resolved and raw_model != normalized:
        resolved = _resolve_sampling(provider, raw_model)
    reasoning = _is_openai_reasoning_model(actual_model)
    kwargs = dict(
        id=actual_model,
        api_key=provider.api_key,
        base_url=getattr(provider, "base_url", None) or None,
        organization=getattr(provider, "organization", None) or None,
        timeout=request_timeout_s
        or getattr(provider, "timeout", None)
        or _REQUEST_TIMEOUT_S,
        **_retry_kwargs(request_timeout_s),
    )
    if reasoning:
        if "temperature" in resolved:
            kwargs["temperature"] = resolved["temperature"]
    else:
        kwargs["temperature"] = resolved.get("temperature", 0.7)
        for key in ("top_p", "presence_penalty", "frequency_penalty", "seed"):
            if key in resolved:
                kwargs[key] = resolved[key]
    if "reasoning_effort" in resolved:
        kwargs["reasoning_effort"] = resolved["reasoning_effort"]
    if _is_openai_responses_model(actual_model):
        return AgnoResponses(max_output_tokens=_max_tokens(resolved), **kwargs)
    if not reasoning:
        kwargs["role_map"] = {**OpenAIChat.default_role_map, "system": "system"}
    token_key = (
        "max_completion_tokens"
        if reasoning or "max_completion_tokens" in resolved
        else "max_tokens"
    )
    kwargs[token_key] = _max_tokens(resolved)
    return AgnoChat(**kwargs)


def _build_glm(
    provider: SimpleNamespace, model: str, request_timeout_s: float | None = None
) -> AgnoChat:
    base_url = (
        getattr(provider, "base_url", None) or "https://api.z.ai/api/coding/paas/v4"
    )
    resolved = _resolve_sampling(provider, model)
    kwargs = {
        "id": model,
        "api_key": provider.api_key,
        "base_url": base_url,
        "timeout": request_timeout_s or _REQUEST_TIMEOUT_S,
        **_retry_kwargs(request_timeout_s),
        "role_map": {**OpenAIChat.default_role_map, "system": "system"},
    }
    if "temperature" in resolved:
        kwargs["temperature"] = resolved["temperature"]
    if "top_p" in resolved:
        kwargs["top_p"] = resolved["top_p"]
    if "max_tokens" in resolved or "max_completion_tokens" in resolved:
        kwargs["max_tokens"] = _max_tokens(resolved)
    if "reasoning_effort" in resolved:
        kwargs["reasoning_effort"] = resolved["reasoning_effort"]
    return AgnoChat(**kwargs)


_PROVIDERS = {
    "vllm": (_build_vllm, ("url",)),
    "xdlocal": (_build_vllm, ("url",)),
    "gemini": (_build_gemini, ("api_key",)),
    "deepseek": (_build_deepseek, ("api_key",)),
    "openai": (_build_openai, ("api_key",)),
    "glm": (_build_glm, ("api_key",)),
    "omp": (_build_vllm, ("url",)),
}


def _build_llm(
    provider: SimpleNamespace, model: str, request_timeout_s: float | None = None
):
    if provider.name not in _PROVIDERS:
        raise ValueError(f"Unsupported provider: {provider.name}")
    factory, required = _PROVIDERS[provider.name]
    missing = [field for field in required if not getattr(provider, field, None)]
    if missing:
        raise ValueError(f"Missing required fields: {', '.join(missing)}")
    model = (
        model or getattr(provider, "model", None) or _DEFAULTS.get(provider.name, "")
    )
    if request_timeout_s is None or factory is _build_gemini:
        # The installed agno Gemini client exposes no request timeout knob.
        return factory(provider, model)
    return factory(provider, model, request_timeout_s)


def create_tool_agent(
    provider: SimpleNamespace,
    model: str,
    system_message: str,
    toolkit=None,
    tools: Sequence[Any] | None = None,
    request_timeout_s: float | None = None,
    llm: Any = None,
) -> Agent:
    resolved_tools = list(tools or [])
    if toolkit is not None:
        resolved_tools.append(toolkit)
        if toolkit.instructions:
            system_message = f"{system_message}\n\n{toolkit.instructions}"
    if llm is None:
        llm = _build_llm(provider, model, request_timeout_s)
    llm.run_state = ToolRunState()
    return Agent(
        model=llm,
        system_message=system_message,
        tools=resolved_tools,
        telemetry=False,
        markdown=False,
        debug_mode=True,
        debug_level=2,
    )


def _run_agent_once(
    agent: Agent,
    prompt: str | list[Message],
    *,
    stream: bool,
) -> RunOutput:
    if stream:
        result = None
        for event in agent.run(prompt, stream=True, yield_run_output=True):
            if isinstance(event, RunOutput):
                result = event
        if result is None:
            raise RuntimeError("Agno stream ended without a run output")
        return result
    return agent.run(prompt)


def run_agent_sync(
    agent: Agent,
    prompt: str,
    *,
    stream: bool = False,
    tool_call_limit: int = 30,
    completion: Callable[[], str | None] | None = None,
    pause_for_llm: Callable[[], Any] | None = None,
    request_timeout_fn: Callable[[], float | None] | None = None,
    post_turn_check: Callable[[list[Any]], str | None] | None = None,
    continuation_prompt: str | None = None,
    max_continuations: int = 2,
) -> AgentRunOutcome:
    """Drain Agno responses; keep reported usage accessible even on exceptions."""
    check_instance_timeout("agent invocation")
    if tool_call_limit < 1:
        raise ValueError("tool_call_limit must be positive")
    state = ToolRunState(
        limit=tool_call_limit,
        completion=completion,
        pause_for_llm=pause_for_llm,
        request_timeout_fn=request_timeout_fn,
        post_turn_check=post_turn_check,
    )
    agent.model.run_state = state
    try:
        result = _run_agent_once(agent, prompt, stream=stream)
        continuations = 0
        while (
            continuation_prompt
            and continuations < max_continuations
            and completion is not None
            and state.error is None
            and result.status.value == "COMPLETED"
            and not state.budget_exhausted
            and state.tool_calls < state.limit
        ):
            last_msg = result.messages[-1] if result.messages else None
            if getattr(last_msg, "tool_calls", None):
                break
            if state.output is None:
                state.output = completion()
            if state.output is not None:
                break
            continuations += 1
            state.prior_usage = state.usage
            state.metrics = RunMetrics()
            history = [m for m in (result.messages or []) if m.role != "system"]
            history.append(Message(role="user", content=continuation_prompt))
            result = _run_agent_once(agent, history, stream=stream)
    except Exception:
        if state.error is not None:
            raise state.error
        raise
    if state.error is not None:
        raise state.error
    if result.status.value == "ERROR":
        raise RuntimeError(str(result.content))
    if state.output is None and completion is not None:
        state.output = completion()
    return AgentRunOutcome(
        output=state.output if state.output is not None else result.content,
        usage=state.usage,
        tool_calls=state.tool_calls,
        budget_exhausted=state.budget_exhausted,
    )
