"""Logging configuration for aido — structlog + stdlib.

Structlog as the developer-facing API with stdlib as the transport layer.
LangGraph's own stdlib logs flow through the same formatter.

Default terminal level: WARNING (quiet by default in CC sessions).
JSON FileHandler: ~/.aido/events.jsonl always at DEBUG level.
"""

import logging
import logging.handlers
import os
import sys
from pathlib import Path

import structlog


def configure_logging(level: int = logging.WARNING) -> None:
    """Configure structlog + stdlib logging for aido.

    Args:
        level: Terminal log level. Defaults to WARNING.
               Use logging.DEBUG for --verbose, logging.ERROR for --quiet.
    """
    # Shared processors used by both the structlog pipeline and the stdlib formatter.
    shared_processors: list = [
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
    ]

    # Configure structlog to use stdlib as the backend.
    structlog.configure(
        processors=shared_processors
        + [
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    # stdlib root logger — structlog routes through it.
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)  # capture all; handlers filter by level

    # Remove any pre-existing handlers to avoid duplicates on re-configure.
    for h in root_logger.handlers[:]:
        root_logger.removeHandler(h)

    # Terminal handler — console renderer, WARNING by default.
    console_formatter = structlog.stdlib.ProcessorFormatter(
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            structlog.dev.ConsoleRenderer(colors=sys.stderr.isatty()),
        ],
        foreign_pre_chain=shared_processors,
    )
    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setFormatter(console_formatter)
    console_handler.setLevel(level)
    root_logger.addHandler(console_handler)

    # JSON FileHandler — ~/.aido/events.jsonl, always DEBUG.
    events_path = Path(os.environ.get("AIDO_DATA_DIR", Path.home() / ".aido")) / "events.jsonl"
    events_path.parent.mkdir(parents=True, exist_ok=True)

    json_formatter = structlog.stdlib.ProcessorFormatter(
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            structlog.processors.dict_tracebacks,
            structlog.processors.JSONRenderer(),
        ],
        foreign_pre_chain=shared_processors,
    )
    file_handler = logging.handlers.RotatingFileHandler(
        events_path,
        maxBytes=10 * 1024 * 1024,  # 10 MB
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setFormatter(json_formatter)
    file_handler.setLevel(logging.DEBUG)
    root_logger.addHandler(file_handler)

    # Silence noisy third-party loggers at WARNING by default.
    for noisy in ("langsmith.client", "langsmith.utils", "httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.ERROR)


def get_console_handler_level(logger_name: str = "") -> int | None:
    """Return the current terminal handler level, or None if no console handler."""
    root = logging.getLogger(logger_name)
    for h in root.handlers:
        if isinstance(h, logging.StreamHandler) and h.stream is sys.stderr:
            return h.level
    return None
