"""Network-free Agno provider responses for real agent-loop regression tests."""

import json
from copy import deepcopy
from dataclasses import dataclass, field
from uuid import uuid4

from agno.metrics import MessageMetrics
from agno.models.response import ModelResponse
from openai.types.chat.chat_completion_chunk import ChoiceDeltaToolCall

from shared.llm.client import AgnoChat


def tool_call(tool_name, args):
    return {
        "id": str(uuid4()),
        "type": "function",
        "function": {
            "name": tool_name,
            "arguments": json.dumps(args) if not isinstance(args, str) else args,
        },
    }


@dataclass
class ScriptedModel(AgnoChat):
    steps: list = field(default_factory=list)
    observed: list = field(default_factory=list)

    def invoke(self, messages, **kwargs):
        self.observed.append(deepcopy(messages))
        assert len(self.observed) <= len(self.steps), "Unexpected model request"
        step = self.steps[len(self.observed) - 1]
        return ModelResponse(
            content=step if isinstance(step, str) else None,
            tool_calls=None if isinstance(step, str) else deepcopy(step),
            response_usage=MessageMetrics(
                input_tokens=10, output_tokens=2, total_tokens=12
            ),
        )

    def invoke_stream(self, messages, **kwargs):
        response = self.invoke(messages, **kwargs)
        if response.tool_calls:
            response.tool_calls = [
                ChoiceDeltaToolCall(index=index, **call)
                for index, call in enumerate(response.tool_calls)
            ]
        yield response
