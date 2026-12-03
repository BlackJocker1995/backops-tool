"""Sampling configuration shared by the Agno and mini-SWE runners."""

from types import SimpleNamespace
from typing import Any

SAMPLING_KEYS = (
    "temperature",
    "top_p",
    "top_k",
    "presence_penalty",
    "frequency_penalty",
    "min_p",
    "repetition_penalty",
    "enable_thinking",
    "preserve_thinking",
    "reasoning_effort",
    "thinking_budget",
    "max_tokens",
    "max_completion_tokens",
    "seed",
)


def resolve_sampling(provider: SimpleNamespace, model: str) -> dict[str, Any]:
    models = getattr(provider, "models", None)
    if models is None:
        return {}
    if not isinstance(models, dict):
        raise ValueError("provider.models must be a mapping")

    base_name, _, profile = model.partition(":")
    normalized_full = model.lower().replace(":", "-")
    normalized_base = base_name.lower().replace(":", "-")

    found = False
    found_block = None

    # 1. Match full string if explicitly defined as a top-level key
    for name, block in models.items():
        if str(name).lower().replace(":", "-") == normalized_full:
            found_block = block
            found = True
            break

    # 2. Match base model and select profile from its profiles sub-mapping
    if not found and profile:
        for name, block in models.items():
            if str(name).lower().replace(":", "-") == normalized_base and isinstance(
                block, dict
            ):
                base_params = {k: v for k, v in block.items() if k != "profiles"}
                profiles = block.get("profiles", {})
                if isinstance(profiles, dict) and profile in profiles:
                    profile_params = profiles[profile]
                    if isinstance(profile_params, dict):
                        merged = dict(base_params)
                        merged.update(profile_params)
                        found_block = merged
                        found = True
                        break
                found_block = base_params
                found = True
                break

    # 3. Match base model directly
    if not found:
        for name, block in models.items():
            if str(name).lower().replace(":", "-") == normalized_base:
                found_block = block
                found = True
                break

    # 4. Fallback to default block if defined
    if not found:
        found_block = models.get("default", {})

    if not isinstance(found_block, dict):
        raise ValueError(f"Sampling configuration for {model!r} must be a mapping")
    return {key: value for key, value in found_block.items() if key in SAMPLING_KEYS}
