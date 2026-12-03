"""Separate Agno debug files selected by the current instance context."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from threading import Lock

from agno.utils import log as agno_log

_file_handler: ContextVar[logging.FileHandler | None] = ContextVar(
    "agno_file_handler", default=None
)
_configuration_lock = Lock()
_configured = False


class _ContextHandler(logging.Handler):
    def __init__(self, fallback: logging.Logger) -> None:
        super().__init__()
        self.fallback = fallback

    def emit(self, record: logging.LogRecord) -> None:
        handler = _file_handler.get()
        if handler is not None:
            handler.handle(record)
        else:
            self.fallback.handle(record)


def _configure_logging() -> None:
    global _configured
    with _configuration_lock:
        if _configured:
            return
        agent_logger = logging.Logger("agno", level=logging.DEBUG)
        agent_logger.propagate = False
        agent_logger.addHandler(_ContextHandler(agno_log.agent_logger))
        agno_log.configure_agno_logging(
            custom_default_logger=agent_logger,
            custom_agent_logger=agent_logger,
        )
        _configured = True


@contextmanager
def instance_agno_log(log_path: Path | str) -> Iterator[Path]:
    """Capture Agno output beside a project log; close it even on failure.

    Context-local dispatch isolates concurrent threads and async tasks without
    changing process-wide handlers on instance entry or exit. Unscoped calls
    retain Agno's original console logging.
    """
    _configure_logging()
    path = Path(log_path).with_suffix(".agno.log")
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(path, mode="w", encoding="utf-8")
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s.%(msecs)03d %(levelname)-7s %(message)s",
            "%Y-%m-%d %H:%M:%S",
        )
    )
    token = _file_handler.set(handler)
    try:
        yield path
    finally:
        _file_handler.reset(token)
        handler.close()
