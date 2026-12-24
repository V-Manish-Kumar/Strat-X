"""Centralized standard-library logging setup for STRAT-X."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any, TextIO

from stratx.core.config import Settings, load_settings


class _JsonFormatter(logging.Formatter):
    """Render structured logs without serializing application configuration."""

    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.fromtimestamp(record.created, tz=UTC).isoformat(
            timespec="milliseconds"
        )
        entry: dict[str, Any] = {
            "timestamp": timestamp,
            "level": record.levelname,
            "module": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False)


class _StratXStreamHandler(logging.StreamHandler[TextIO]):
    """Mark the handler owned by STRAT-X for idempotent configuration."""


def configure_logging(settings: Settings | None = None) -> logging.Logger:
    """Configure one STRAT-X stream handler and return its package logger."""
    configuration = settings or load_settings()
    logger = logging.getLogger("stratx")
    logger.setLevel(configuration.log_level)
    logger.propagate = False

    formatter: logging.Formatter
    if configuration.log_json:
        formatter = _JsonFormatter()
    else:
        formatter = logging.Formatter(
            fmt="%(asctime)s %(levelname)s %(name)s: %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S%z",
        )

    handler = next(
        (item for item in logger.handlers if isinstance(item, _StratXStreamHandler)),
        None,
    )
    if handler is None:
        handler = _StratXStreamHandler()
        logger.addHandler(handler)
    handler.setLevel(configuration.log_level)
    handler.setFormatter(formatter)
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger for a STRAT-X module."""
    return logging.getLogger(f"stratx.{name}")
