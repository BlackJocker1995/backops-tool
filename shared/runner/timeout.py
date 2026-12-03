"""Instance execution wall-time limit and deadline enforcement."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import contextvars
import os
import time


DEFAULT_INSTANCE_TIMEOUT_SECONDS: float = 1800.0  # 30 minutes


class InstanceTimeoutError(TimeoutError):
    """Raised when an instance exceeds its configured wall-time limit."""


_CURRENT_DEADLINE: contextvars.ContextVar[float | None] = contextvars.ContextVar(
    "current_instance_deadline", default=None
)
_CURRENT_TIMEOUT: contextvars.ContextVar[float | None] = contextvars.ContextVar(
    "current_instance_timeout", default=None
)


def get_configured_instance_timeout() -> float:
    """Read the configured instance timeout in seconds from the environment."""
    raw = os.getenv("BACKOPS_INSTANCE_TIMEOUT", "").strip()
    if not raw:
        return DEFAULT_INSTANCE_TIMEOUT_SECONDS
    try:
        val = float(raw)
        return val if val > 0 else 0.0
    except ValueError:
        return DEFAULT_INSTANCE_TIMEOUT_SECONDS


@contextmanager
def instance_timeout_scope(
    timeout_seconds: float | None = None,
) -> Iterator[float | None]:
    """Establish an instance wall-time deadline for the current context.

    A value <= 0 disables timeout checking within the scope.
    """
    if timeout_seconds is None:
        timeout_seconds = get_configured_instance_timeout()

    if timeout_seconds <= 0:
        token_d = _CURRENT_DEADLINE.set(None)
        token_t = _CURRENT_TIMEOUT.set(None)
        try:
            yield None
        finally:
            _CURRENT_DEADLINE.reset(token_d)
            _CURRENT_TIMEOUT.reset(token_t)
        return

    deadline = time.monotonic() + timeout_seconds
    token_d = _CURRENT_DEADLINE.set(deadline)
    token_t = _CURRENT_TIMEOUT.set(timeout_seconds)
    try:
        yield deadline
    finally:
        _CURRENT_DEADLINE.reset(token_d)
        _CURRENT_TIMEOUT.reset(token_t)


DEFAULT_GROUP_REPAIR_BUDGET_SECONDS: float = (
    300.0  # 87% of committed repairs finish within this
)


def get_group_repair_budget() -> float:
    """Active local-work budget in seconds for one OperatorAdapter group repair; <= 0 disables."""
    raw = os.getenv("BACKOPS_GROUP_REPAIR_BUDGET", "").strip()
    if not raw:
        return DEFAULT_GROUP_REPAIR_BUDGET_SECONDS
    try:
        val = float(raw)
        return val if val > 0 else 0.0
    except ValueError:
        return DEFAULT_GROUP_REPAIR_BUDGET_SECONDS


def get_configured_scope_timeout() -> float | None:
    """Active ``instance_timeout_scope`` duration in seconds, or ``None``."""
    return _CURRENT_TIMEOUT.get()


def get_remaining_instance_timeout() -> float | None:
    """Remaining seconds in the active ``instance_timeout_scope``, or ``None``."""
    deadline = _CURRENT_DEADLINE.get()
    if deadline is None:
        return None
    return max(0.0, deadline - time.monotonic())


class GroupRepairBudget:
    """Group repair budget that excludes LLM wait time from the active timer.

    Combines an active local-work budget (paused while waiting on LLM API
    responses) with an optional outer wall-clock deadline (typically derived
    from the enclosing instance timeout reserve).
    """

    def __init__(
        self,
        *,
        active_budget_seconds: float = 0.0,
        wall_deadline: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._active_budget_seconds = max(0.0, float(active_budget_seconds))
        self._wall_deadline = wall_deadline
        self._clock = clock
        self._started = clock()
        self._paused_total = 0.0
        self._pause_started: float | None = None
        self._pause_depth = 0

    def active_elapsed(self) -> float:
        """Seconds spent outside ``pause_for_llm`` scopes."""
        now = self._clock()
        paused = self._paused_total
        if self._pause_started is not None:
            paused += max(0.0, now - self._pause_started)
        return max(0.0, (now - self._started) - paused)

    def remaining_active_seconds(self) -> float | None:
        """Remaining active local seconds, or ``None`` if unbounded."""
        if self._active_budget_seconds <= 0:
            return None
        return max(0.0, self._active_budget_seconds - self.active_elapsed())

    def remaining_wall_seconds(self) -> float | None:
        """Remaining outer wall-clock seconds, or ``None`` if unbounded."""
        if self._wall_deadline is None:
            return None
        return max(0.0, self._wall_deadline - self._clock())

    def remaining_request_timeout(self, cap: float | None = None) -> float | None:
        """Tightest remaining bound for the next LLM HTTP request."""
        if self.expired():
            return 0.0
        bounds = [
            value
            for value in (
                cap,
                self.remaining_wall_seconds(),
                get_remaining_instance_timeout(),
            )
            if value is not None
        ]
        if not bounds:
            return None
        return max(0.0, min(bounds))

    @contextmanager
    def pause_for_llm(self) -> Iterator[None]:
        """Exclude time spent waiting on an LLM response from active time."""
        self._pause_depth += 1
        if self._pause_depth == 1:
            self._pause_started = self._clock()
        try:
            yield
        finally:
            self._pause_depth -= 1
            if self._pause_depth == 0 and self._pause_started is not None:
                self._paused_total += max(0.0, self._clock() - self._pause_started)
                self._pause_started = None

    def expired(self) -> bool:
        """Whether either the active budget or outer wall deadline has expired."""
        if (
            self._active_budget_seconds > 0
            and self.active_elapsed() > self._active_budget_seconds
        ):
            return True
        if self._wall_deadline is not None and self._clock() > self._wall_deadline:
            return True
        return False


def check_instance_timeout(stage_or_action: str = "") -> None:
    """Raise InstanceTimeoutError if the active instance deadline has expired."""
    deadline = _CURRENT_DEADLINE.get()
    if deadline is not None and time.monotonic() > deadline:
        timeout = _CURRENT_TIMEOUT.get() or DEFAULT_INSTANCE_TIMEOUT_SECONDS
        msg = f"Instance exceeded {timeout:.0f}s wall-time limit"
        if stage_or_action:
            msg += f" during {stage_or_action}"
        raise InstanceTimeoutError(msg)
