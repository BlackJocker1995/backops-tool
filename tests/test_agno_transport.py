"""Exercise real Agno/OpenAI parsing and request serialization without a network."""

import json
from types import SimpleNamespace

import httpx
import pytest
from openai import OpenAI

from shared.llm.client import create_tool_agent, run_agent_sync
from shared.llm.usage import TokenUsage

PAYLOAD = "\n    return 'False'  \n\n"


def sse(events):
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events)


@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.parametrize("stream", [False, True])
def test_actual_sdk_tool_dispatch_preserves_payload_and_usage(api, stream):
    requests = []
    received = []
    arguments = json.dumps({"content": PAYLOAD})
    call = {
        "id": "call_test",
        "type": "function",
        "function": {"name": "capture", "arguments": arguments},
    }
    output_item = {
        "id": "fc_test",
        "call_id": "call_test",
        "type": "function_call",
        "name": "capture",
        "arguments": arguments,
        "status": "completed",
    }
    response = {
        "id": "resp_test",
        "object": "response",
        "created_at": 1,
        "model": "gpt-5.6-luna",
        "status": "completed",
        "output": [output_item],
        "usage": {
            "input_tokens": 100,
            "output_tokens": 20,
            "total_tokens": 120,
            "input_tokens_details": {"cached_tokens": 80},
            "output_tokens_details": {"reasoning_tokens": 12},
        },
    }

    def handle(request):
        body = json.loads(request.content)
        requests.append((request.url.path, body))
        assert len(requests) == 1, "A request followed accepted completion"
        if api == "chat":
            usage = {
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "total_tokens": 120,
                "prompt_tokens_details": {"cached_tokens": 80},
                "completion_tokens_details": {"reasoning_tokens": 12},
            }
            if not stream:
                return httpx.Response(
                    200,
                    json={
                        "id": "chat_test",
                        "object": "chat.completion",
                        "created": 1,
                        "model": "test",
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "tool_calls",
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [call],
                                },
                            }
                        ],
                        "usage": usage,
                    },
                )
            events = [
                {
                    "id": "chat_test",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "test",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "delta": {
                                "role": "assistant",
                                "tool_calls": [{"index": 0, **call}],
                            },
                        }
                    ],
                },
                {
                    "id": "chat_test",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "test",
                    "choices": [],
                    "usage": usage,
                },
            ]
        elif not stream:
            return httpx.Response(200, json=response)
        else:
            events = [
                {
                    "type": "response.created",
                    "sequence_number": 0,
                    "response": {**response, "output": []},
                },
                {
                    "type": "response.output_item.added",
                    "sequence_number": 1,
                    "output_index": 0,
                    "item": {**output_item, "arguments": ""},
                },
                {
                    "type": "response.function_call_arguments.delta",
                    "sequence_number": 2,
                    "item_id": "fc_test",
                    "output_index": 0,
                    "delta": arguments,
                },
                {
                    "type": "response.output_item.done",
                    "sequence_number": 3,
                    "output_index": 0,
                    "item": output_item,
                },
                {
                    "type": "response.completed",
                    "sequence_number": 4,
                    "response": response,
                },
            ]
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, text=sse(events)
        )

    def capture(content: str) -> str:
        """Accept source text exactly as supplied."""
        received.append(content)
        return "accepted"

    provider = SimpleNamespace(
        name="vllm" if api == "chat" else "openai",
        api_key="test",
        url="https://model.invalid/v1",
        base_url="https://model.invalid/v1",
        models={"default": {"max_tokens": 1234, "enable_thinking": False}},
    )
    agent = create_tool_agent(
        provider, "test" if api == "chat" else "5.6-luna", "Test", tools=[capture]
    )
    with httpx.Client(transport=httpx.MockTransport(handle)) as http_client:
        agent.model.client = OpenAI(
            api_key="test", base_url="https://model.invalid/v1", http_client=http_client
        )
        outcome = run_agent_sync(
            agent,
            "capture",
            stream=stream,
            tool_call_limit=1,
            completion=lambda: "accepted" if received else None,
        )
    assert received == [PAYLOAD]
    assert outcome.output == "accepted" and not outcome.budget_exhausted
    assert outcome.usage == TokenUsage(100, 20, 120, 80, 12)
    path, body = requests[0]
    assert path == ("/v1/chat/completions" if api == "chat" else "/v1/responses")
    if api == "chat":
        assert body["top_k"] == 20 and body["max_tokens"] == 1234
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert body["messages"][0]["role"] == "system"
    else:
        assert body["max_output_tokens"] == 1234
