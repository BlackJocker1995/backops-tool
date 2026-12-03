"""Persist observed current-task usage independently of task completion."""

from __future__ import annotations

import os
from pathlib import Path

from shared.core.durable_files import write_json
from shared.llm.usage import TokenUsage
from shared.runner.task_artifacts import read_usage, task_dir


def _persist(root: Path, state: dict) -> None:
    write_json(root / "usage.json", state)
    progress = os.environ.get("BACKOPS_PROGRESS_FILE")
    if progress:
        write_json(
            Path(progress),
            {
                **state,
                "instance_id": os.environ.get("BACKOPS_TASK_KEY"),
                "status": "running",
            },
        )


def request_started() -> None:
    root = task_dir()
    if root is None:
        return
    state = read_usage(root)
    state.setdefault("observations_complete", True)
    if state.get("in_flight"):
        state["observations_complete"] = False
    state["usage_complete"] = False
    state["in_flight"] = True
    _persist(root, state)


def request_finished(usage: TokenUsage) -> None:
    root = task_dir()
    if root is None:
        return
    state = read_usage(root)
    details = state.get("token_usage_details") or {}
    values = usage.to_dict()
    for key, value in values.items():
        # Preserve the observed portion, with an explicit completeness flag.
        details[key] = (details.get(key) or 0) + (value or 0)
    complete = (
        state.get("observations_complete", True) and usage.total_tokens is not None
    )
    state.update(
        token_usage=details["total_tokens"],
        token_usage_details=details,
        observations_complete=complete,
        usage_complete=complete,
        in_flight=False,
    )
    _persist(root, state)


def response_usage(response) -> TokenUsage:
    def get(value, key):
        return value.get(key) if isinstance(value, dict) else getattr(value, key, None)

    metrics = get(response, "response_usage")
    if metrics is not None:
        return TokenUsage.from_agno(metrics)
    usage = get(response, "usage")
    if usage is not None:
        if get(usage, "prompt_tokens") is not None:
            return TokenUsage.from_chat(usage)
        return TokenUsage.from_responses(usage)
    metadata = get(response, "usage_metadata")
    if metadata is not None:
        return TokenUsage(
            input_tokens=get(metadata, "prompt_token_count"),
            output_tokens=get(metadata, "candidates_token_count"),
            total_tokens=get(metadata, "total_token_count"),
            cached_input_tokens=get(metadata, "cached_content_token_count"),
            reasoning_output_tokens=get(metadata, "thoughts_token_count"),
        )
    # mini-swe-agent chat messages retain the provider response under extra.
    extra = get(response, "extra") or {}
    nested = get(extra, "response")
    return response_usage(nested) if nested is not None else TokenUsage.from_chat(None)
