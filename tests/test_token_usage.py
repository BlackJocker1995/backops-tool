"""Usage accounting across native Responses, chat, and recovery-agent runs."""

from types import SimpleNamespace

import pytest
from agno.metrics import RunMetrics

from backops.core.agents.base import RecoveryAgent
from shared.llm.client import AgentRunOutcome
from shared.llm.usage import TokenUsage, collect_swe_usage


def responses_usage(input_tokens=100, output_tokens=20, cached=80, reasoning=12):
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "input_tokens_details": {"cached_tokens": cached},
        "output_tokens_details": {"reasoning_tokens": reasoning},
    }


def test_responses_reads_all_turns_without_double_counting_details():
    first = responses_usage()
    second = responses_usage(200, 30, 100, 15)
    messages = [
        {"role": "user", "content": "fix"},
        {"object": "response", "usage": first, "extra": {"response": {"usage": first}}},
        {"type": "function_call_output", "output": "source code"},
        {"object": "response", "usage": second},
    ]
    assert collect_swe_usage(messages).to_dict() == {
        "input_tokens": 300,
        "output_tokens": 50,
        "total_tokens": 350,
        "cached_input_tokens": 180,
        "reasoning_output_tokens": 27,
    }


def test_chat_and_billed_format_error_responses_are_counted():
    chat = {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "total_tokens": 120,
        "prompt_tokens_details": {"cached_tokens": 80},
        "completion_tokens_details": {"reasoning_tokens": 12},
    }
    messages = [
        {"role": "assistant", "extra": {"response": {"usage": chat}}},
        {
            "role": "assistant",
            "extra": {"response": {"object": "response", "usage": responses_usage()}},
        },
    ]
    assert collect_swe_usage(messages) == TokenUsage(200, 40, 240, 160, 24)


def test_unknown_usage_is_not_reported_as_zero_or_estimated():
    assert collect_swe_usage([]) == TokenUsage()
    assert collect_swe_usage([{"object": "response", "usage": None}]) == TokenUsage(
        None, None, None, None, None
    )
    partial = TokenUsage.from_responses({"input_tokens": 10, "output_tokens": 5})
    assert partial.total_tokens is None
    assert partial.cached_input_tokens is None
    assert partial.reasoning_output_tokens is None
    combined = partial + TokenUsage.from_responses(responses_usage())
    assert combined.input_tokens == 110
    assert combined.total_tokens is None
    assert combined.reasoning_output_tokens is None
    assert collect_swe_usage([], api_calls=1).total_tokens is None
    assert (
        collect_swe_usage(
            [{"object": "response", "usage": responses_usage()}], api_calls=2
        ).total_tokens
        is None
    )


def test_usage_accepts_sdk_objects_and_preserves_explicit_zero():
    usage = SimpleNamespace(
        input_tokens=10,
        output_tokens=5,
        total_tokens=15,
        input_tokens_details=SimpleNamespace(cached_tokens=0),
        output_tokens_details=SimpleNamespace(reasoning_tokens=0),
    )
    assert TokenUsage.from_responses(usage) == TokenUsage(10, 5, 15, 0, 0)


def test_from_agno_maps_run_metrics_fields():
    usage = RunMetrics(
        input_tokens=100, output_tokens=20, cache_read_tokens=80, reasoning_tokens=12
    )
    assert TokenUsage.from_agno(usage) == TokenUsage(100, 20, 120, 80, 12)
    assert TokenUsage.from_agno(RunMetrics()) == TokenUsage()
    assert TokenUsage.from_agno(
        SimpleNamespace(input_tokens=10, output_tokens=5, cache_read_tokens=None)
    ) == TokenUsage(10, 5, 15, None, None)


def test_recovery_agent_accumulates_outcome_usage_and_budget_stops(monkeypatch):
    agent = RecoveryAgent(SimpleNamespace(stream=False), "test")
    monkeypatch.setattr(
        "backops.core.agents.base.create_tool_agent", lambda **kwargs: object()
    )
    usage = TokenUsage(100, 20, 120, 80, 12)
    monkeypatch.setattr(
        "backops.core.agents.base.run_agent_sync",
        lambda *args, **kwargs: AgentRunOutcome(output="done", usage=usage),
    )
    agent._invoke_agent(system_message="fix", toolkit=None, prompt="fix")
    monkeypatch.setattr(
        "backops.core.agents.base.run_agent_sync",
        lambda *args, **kwargs: AgentRunOutcome(
            output=None, usage=usage, tool_calls=30, budget_exhausted=True
        ),
    )
    assert agent._invoke_agent(system_message="fix", toolkit=None, prompt="fix") is None
    assert agent.token_usage == 240
    assert agent.token_usage_details == TokenUsage(200, 40, 240, 160, 24)
    assert agent.llm_called
    agent.reset_token_usage()
    assert agent.token_usage == 0
    assert agent.token_usage_details == TokenUsage()
    assert not agent.llm_called


@pytest.mark.parametrize(
    "usages,reported_subtotal",
    [
        ([TokenUsage(None, None, None)], 0),
        (
            [
                TokenUsage(100, 20, 120),
                TokenUsage(None, None, None),
                TokenUsage(10, 5, 15),
            ],
            135,
        ),
    ],
)
def test_recovery_agent_records_calls_and_reported_subtotal_with_unknown_usage(
    monkeypatch, usages, reported_subtotal
):
    agent = RecoveryAgent(SimpleNamespace(stream=False), "test")
    monkeypatch.setattr(
        "backops.core.agents.base.create_tool_agent", lambda **kwargs: object()
    )
    responses = iter(usages)
    monkeypatch.setattr(
        "backops.core.agents.base.run_agent_sync",
        lambda *args, **kwargs: AgentRunOutcome(output="done", usage=next(responses)),
    )
    for _ in usages:
        agent._invoke_agent(system_message="fix", toolkit=None, prompt="fix")
    assert agent.llm_called
    assert agent.token_usage == reported_subtotal
    assert agent.token_usage_details.total_tokens is None


@pytest.mark.parametrize("stream", [False, True])
def test_usage_from_failed_real_run_is_still_accumulated(monkeypatch, stream):
    from tests.llm_model import ScriptedModel, tool_call
    from agno.tools import Toolkit

    def fail() -> str:
        """Raise an infrastructure failure."""
        raise RuntimeError("checker failed")

    model = ScriptedModel(steps=[[tool_call("fail", {})]])
    monkeypatch.setattr("shared.llm.client._build_llm", lambda *args: model)
    agent = RecoveryAgent(SimpleNamespace(stream=stream))
    with pytest.raises(RuntimeError, match="checker failed"):
        agent._invoke_agent(
            system_message="fix", toolkit=Toolkit(tools=[fail]), prompt="fix"
        )
    assert agent.token_usage_details.total_tokens == 12
    assert agent.token_usage == 12


def test_token_breakdown_formatting_and_cost_estimation():
    from shared.llm.usage import (
        estimate_cost,
        extract_token_breakdown,
        format_usage_summary,
        parse_token_prices,
    )

    details = {
        "input_tokens": 3_000_000,
        "cached_input_tokens": 2_000_000,
        "output_tokens": 500_000,
        "reasoning_output_tokens": 100_000,
        "total_tokens": 3_500_000,
    }
    bd = extract_token_breakdown(details)
    assert bd.has_cache_breakdown
    assert bd.uncached_input_tokens == 1_000_000
    assert bd.cached_input_tokens == 2_000_000
    assert bd.output_tokens == 500_000
    assert bd.cache_hit_rate == pytest.approx(2 / 3)

    assert (
        format_usage_summary(details, unit="M")
        == "3.50M (uncached_in=1.00M, cached_in=2.00M [66.7%], out=0.50M)"
    )
    prices = parse_token_prices("2.0, 0.2, 8.0")
    assert estimate_cost(bd, prices) == pytest.approx(1.0 * 2.0 + 2.0 * 0.2 + 0.5 * 8.0)

    # Missing details falls back to total without pretending uncached == total.
    partial_bd = extract_token_breakdown({}, fallback_total=1234)
    assert not partial_bd.has_cache_breakdown
    assert partial_bd.total_tokens == 1234
    assert estimate_cost(partial_bd, prices) is None
    assert format_usage_summary({}, fallback_total=1234) == "1234"
