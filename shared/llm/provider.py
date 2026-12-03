"""Load and validate provider.yml configuration."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import yaml
from loguru import logger

VALID_PROVIDERS = {"openai", "vllm", "xdlocal", "gemini", "deepseek", "glm", "omp"}
_DEFAULT_PROVIDER_YML = str(Path(__file__).resolve().parents[2] / "provider.yml")


def load_provider(
    provider_name: str, provider_yml: str = _DEFAULT_PROVIDER_YML
) -> SimpleNamespace:
    name = provider_name.lower().strip()
    if name not in VALID_PROVIDERS:
        logger.error(
            f"Unknown provider '{provider_name}'. "
            f"Valid options: {', '.join(sorted(VALID_PROVIDERS))}"
        )
        raise SystemExit(1)

    provider_yml = os.path.normpath(provider_yml)
    if not os.path.isfile(provider_yml):
        logger.error(
            f"provider.yml not found at '{provider_yml}'. "
            "Create it from provider.yml.example in the repository root, "
            "or pass --provider-yml <path>."
        )
        raise SystemExit(1)

    with open(provider_yml, encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    if name not in raw:
        logger.error(
            f"Provider '{name}' not found in '{provider_yml}'. "
            f"Available blocks: {', '.join(raw.keys())}"
        )
        raise SystemExit(1)

    block = raw[name]
    provider = SimpleNamespace(**block)
    provider.name = name

    return provider


def get_default_provider_yml() -> str:
    return _DEFAULT_PROVIDER_YML


class DeferredProviderConfig:
    """Provider block whose ``provider.yml`` is read on the first attribute access.

    A migration that succeeds without an LLM repair stage never reads the file.
    """

    def __init__(self, provider_name: str, provider_yml: str | None = None) -> None:
        object.__setattr__(self, "_provider_name", provider_name)
        object.__setattr__(self, "_provider_yml", provider_yml)
        object.__setattr__(self, "_loaded", None)

    def __getattr__(self, name: str):
        loaded = object.__getattribute__(self, "_loaded")
        if loaded is None:
            loaded = load_provider(
                object.__getattribute__(self, "_provider_name"),
                object.__getattribute__(self, "_provider_yml") or _DEFAULT_PROVIDER_YML,
            )
            object.__setattr__(self, "_loaded", loaded)
        return getattr(loaded, name)
