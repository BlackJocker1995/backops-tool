"""Token and cost accounting from reported LLM usage."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from typing import Any

# Published USD prices per 1M tokens as (input, cached_input, output).
# Cached input is billed at the full input price when a provider discount
# is unknown, so the estimate errs on the expensive side.
MODEL_PRICES_PER_1M: dict[str, tuple[float, float, float]] = {
    "qwen3-coder-30b-a3b": (0.07, 0.07, 0.28),
    "qwen3-coder_30b": (0.07, 0.07, 0.28),
    "qwen3.6-35b-a3b": (0.10, 0.05, 0.90),
    "gpt-6.1-terra": (1.00, 0.05, 5.00),
}


def model_token_prices(model: str | None) -> tuple[float, float, float] | None:
    """Look up known (input, cached_input, output) prices for a model name."""
    if not model:
        return None
    needle = model.strip().lower()
    for key, prices in MODEL_PRICES_PER_1M.items():
        if key in needle:
            return prices
    return None


def _field(value: object, name: str):
    if isinstance(value, Mapping):
        return value.get(name)
    return getattr(value, name, None)


def _opt_int(value: object) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class TokenBreakdown:
    """Normalized billing-oriented token counts for one instance or aggregate."""

    total_tokens: int = 0
    input_tokens: int | None = None
    cached_input_tokens: int | None = None
    uncached_input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_output_tokens: int | None = None

    @property
    def has_cache_breakdown(self) -> bool:
        return (
            self.uncached_input_tokens is not None
            and self.cached_input_tokens is not None
            and self.output_tokens is not None
        )

    @property
    def cache_hit_rate(self) -> float | None:
        if not self.input_tokens or self.cached_input_tokens is None:
            return None
        return self.cached_input_tokens / self.input_tokens


def extract_token_breakdown(
    details: Mapping[str, Any] | TokenUsage | None,
    *,
    fallback_total: int | float | None = None,
) -> TokenBreakdown:
    """Build a billing breakdown from ``token_usage_details`` and optional fallback total."""
    if isinstance(details, TokenUsage):
        details_map: Mapping[str, Any] = details.to_dict()
    elif isinstance(details, Mapping):
        details_map = details
    else:
        details_map = {}

    input_tokens = _opt_int(details_map.get("input_tokens"))
    cached_input = _opt_int(details_map.get("cached_input_tokens"))
    output_tokens = _opt_int(details_map.get("output_tokens"))
    reasoning_output = _opt_int(details_map.get("reasoning_output_tokens"))
    total = _opt_int(details_map.get("total_tokens"))
    if total is None:
        total = _opt_int(fallback_total) or 0

    uncached_input: int | None = None
    if input_tokens is not None and cached_input is not None:
        uncached_input = max(0, input_tokens - cached_input)

    return TokenBreakdown(
        total_tokens=total,
        input_tokens=input_tokens,
        cached_input_tokens=cached_input,
        uncached_input_tokens=uncached_input,
        output_tokens=output_tokens,
        reasoning_output_tokens=reasoning_output,
    )


def format_token_count(count: int | float | None, *, unit: str = "raw") -> str:
    """Format a token count either as integer or in millions (``M``)."""
    if count is None:
        return "unknown"
    value = float(count)
    if unit == "M":
        return f"{value / 1_000_000:.2f}M"
    return f"{value:.0f}"


def format_usage_summary(
    details: Mapping[str, Any] | TokenUsage | None,
    *,
    fallback_total: int | float | None = None,
    unit: str = "raw",
) -> str:
    """Render total tokens plus ``uncached_in / cached_in / out`` when available."""
    breakdown = extract_token_breakdown(details, fallback_total=fallback_total)
    total_str = format_token_count(breakdown.total_tokens, unit=unit)
    if not breakdown.has_cache_breakdown:
        return total_str
    uncached_str = format_token_count(breakdown.uncached_input_tokens, unit=unit)
    cached_str = format_token_count(breakdown.cached_input_tokens, unit=unit)
    out_str = format_token_count(breakdown.output_tokens, unit=unit)
    rate = breakdown.cache_hit_rate
    rate_suffix = f" [{rate * 100:.1f}%]" if rate is not None else ""
    return (
        f"{total_str} "
        f"(uncached_in={uncached_str}, cached_in={cached_str}{rate_suffix}, out={out_str})"
    )


def parse_token_prices(spec: str) -> tuple[float, float, float]:
    """Parse ``IN,CACHE,OUT`` prices in USD per 1M tokens."""
    parts = [part.strip() for part in spec.split(",")]
    if len(parts) != 3:
        raise ValueError(
            f"Expected 3 comma-separated prices (IN,CACHE,OUT per 1M tokens), got: {spec!r}"
        )
    prices = tuple(float(part) for part in parts)
    if any(price < 0 for price in prices):
        raise ValueError(f"Token prices must be non-negative, got: {spec!r}")
    return prices  # type: ignore[return-value]


def estimate_cost(
    breakdown: TokenBreakdown,
    prices_per_1m: tuple[float, float, float],
) -> float | None:
    """Estimate USD cost from ``(uncached_in, cached_in, out)`` prices per 1M tokens."""
    if not breakdown.has_cache_breakdown:
        return None
    p_in, p_cache, p_out = prices_per_1m
    assert breakdown.uncached_input_tokens is not None
    assert breakdown.cached_input_tokens is not None
    assert breakdown.output_tokens is not None
    return (
        breakdown.uncached_input_tokens * p_in
        + breakdown.cached_input_tokens * p_cache
        + breakdown.output_tokens * p_out
    ) / 1_000_000.0


def _field(value: object, name: str):
    if isinstance(value, Mapping):
        return value.get(name)
    return getattr(value, name, None)


def instance_cost(instance: object) -> float:
    """Return a recorded instance cost, defaulting to zero when unavailable."""
    payload = getattr(instance, "payload_json", None)
    value = payload.get("cost") if isinstance(payload, dict) else None
    if value is None:
        value = getattr(instance, "cost", None)
    if value is None:
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


@dataclass(frozen=True)
class TokenUsage:
    """Aggregate reported counts, preserving unavailable fields as ``None``.

    A default instance describes no calls (zero consumption). Missing fields
    in an actual response remain unknown, including when adding more calls.
    Cached input and reasoning output must never be added to ``total_tokens``.
    """

    input_tokens: int | None = 0
    output_tokens: int | None = 0
    total_tokens: int | None = 0
    cached_input_tokens: int | None = 0
    reasoning_output_tokens: int | None = 0

    def __add__(self, other: TokenUsage) -> TokenUsage:
        values = {}
        for item in fields(self):
            left, right = getattr(self, item.name), getattr(other, item.name)
            values[item.name] = None if left is None or right is None else left + right
        return TokenUsage(**values)

    def to_dict(self) -> dict[str, int | None]:
        return asdict(self)

    @classmethod
    def from_responses(cls, usage: object) -> TokenUsage:
        return cls(
            input_tokens=_field(usage, "input_tokens"),
            output_tokens=_field(usage, "output_tokens"),
            total_tokens=_field(usage, "total_tokens"),
            cached_input_tokens=_field(
                _field(usage, "input_tokens_details"), "cached_tokens"
            ),
            reasoning_output_tokens=_field(
                _field(usage, "output_tokens_details"), "reasoning_tokens"
            ),
        )

    @classmethod
    def from_chat(cls, usage: object) -> TokenUsage:
        return cls(
            input_tokens=_field(usage, "prompt_tokens"),
            output_tokens=_field(usage, "completion_tokens"),
            total_tokens=_field(usage, "total_tokens"),
            cached_input_tokens=_field(
                _field(usage, "prompt_tokens_details"), "cached_tokens"
            ),
            reasoning_output_tokens=_field(
                _field(usage, "completion_tokens_details"), "reasoning_tokens"
            ),
        )

    @classmethod
    def from_agno(cls, usage: object) -> TokenUsage:
        """Map Agno metrics; cached and reasoning counts are subsets of totals."""
        input_tokens = _field(usage, "input_tokens")
        output_tokens = _field(usage, "output_tokens")
        total = (
            None
            if input_tokens is None or output_tokens is None
            else input_tokens + output_tokens
        )
        return cls(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total,
            cached_input_tokens=_field(usage, "cache_read_tokens"),
            reasoning_output_tokens=_field(usage, "reasoning_tokens"),
        )


def collect_swe_usage(
    messages: list[dict], *, api_calls: int | None = None
) -> TokenUsage:
    """Read native Responses and chat/format-error messages exactly once each."""
    total = TokenUsage()
    recorded_calls = 0
    for message in messages:
        if message.get("object") == "response":
            total += TokenUsage.from_responses(message.get("usage"))
            recorded_calls += 1
        elif response := message.get("extra", {}).get("response"):
            recorded_calls += 1
            if not isinstance(response, Mapping):
                total += TokenUsage.from_responses(None)
            elif response.get("object") == "response":
                total += TokenUsage.from_responses(response.get("usage"))
            else:
                total += TokenUsage.from_chat(response.get("usage"))
    if api_calls is not None and recorded_calls < api_calls:
        # A request without a saved response has unknown consumption.
        total += TokenUsage.from_responses(None)
    return total
