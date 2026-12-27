"""Structured JSON logging for the AGML-RIS application."""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import TextIO

_LOGGER_NAME = "agml_ris"
_STANDARD_RECORD_KEYS = frozenset(logging.makeLogRecord({}).__dict__) | {
    "asctime",
    "message",
}
_HANDLER_MARKER = "_agml_ris_structured_handler"


class JsonFormatter(logging.Formatter):
    """Serialize log records as one JSON object per line."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(
                record.created,
                tz=UTC,
            ).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        context = {
            key: value
            for key, value in record.__dict__.items()
            if key not in _STANDARD_RECORD_KEYS and not key.startswith("_")
        }
        if context:
            payload["context"] = context

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        if record.stack_info:
            payload["stack"] = self.formatStack(record.stack_info)

        return json.dumps(payload, ensure_ascii=False, default=str)


def _resolve_level(level: str | int) -> int:
    if isinstance(level, bool):
        raise TypeError("Logging level must be a level name or integer.")
    if isinstance(level, int):
        if level < 0:
            raise ValueError("Logging level must be non-negative.")
        return level
    if isinstance(level, str):
        resolved = getattr(logging, level.strip().upper(), None)
        if isinstance(resolved, int):
            return resolved
    raise ValueError(f"Unknown logging level: {level!r}")


def configure_logging(
    level: str | int = "INFO",
    *,
    stream: TextIO | None = None,
) -> logging.Logger:
    """Configure the application logger and return it.

    Repeated calls replace only this package's handler, leaving handlers
    installed by the hosting process untouched.
    """
    logger = logging.getLogger(_LOGGER_NAME)
    logger.setLevel(_resolve_level(level))
    logger.propagate = False

    for handler in logger.handlers[:]:
        if getattr(handler, _HANDLER_MARKER, False):
            logger.removeHandler(handler)
            handler.close()

    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    handler.setFormatter(JsonFormatter())
    setattr(handler, _HANDLER_MARKER, True)
    logger.addHandler(handler)
    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a logger in the application namespace."""
    if not name:
        return logging.getLogger(_LOGGER_NAME)
    return logging.getLogger(f"{_LOGGER_NAME}.{name}")
