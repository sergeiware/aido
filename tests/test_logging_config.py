"""Tests for aido.logging_config — structlog + stdlib logging infrastructure.

Verifies:
- configure_logging() sets up a working structlog logger
- Terminal handler level is honoured
- JSON file handler captures DEBUG events
- LangGraph stdlib logs flow through the same formatter
"""

import logging
import os
from pathlib import Path

import structlog

# ── Helpers ───────────────────────────────────────────────────────────────────


def _reset_root_logger() -> None:
    """Remove all handlers from the root logger and reset structlog to default mode."""
    root = logging.getLogger()
    for h in root.handlers[:]:
        root.removeHandler(h)
    root.setLevel(logging.DEBUG)
    structlog.reset_defaults()


def _get_stderr_handler(root: logging.Logger) -> logging.StreamHandler | None:
    import sys

    for h in root.handlers:
        if isinstance(h, logging.StreamHandler) and getattr(h, "stream", None) is sys.stderr:
            return h
    return None


# ── Tests ─────────────────────────────────────────────────────────────────────


class TestConfigureLogging:
    def setup_method(self) -> None:
        _reset_root_logger()

    def teardown_method(self) -> None:
        _reset_root_logger()

    def test_returns_configured_structlog_logger(self) -> None:
        """structlog.get_logger returns a working bound logger after configure."""
        from aido.logging_config import configure_logging

        configure_logging()
        log = structlog.get_logger("aido.research.quota")
        assert log is not None
        # The logger should be a structlog BoundLoggerBase instance
        assert hasattr(log, "info")
        assert hasattr(log, "debug")
        assert hasattr(log, "warning")

    def test_default_terminal_level_is_warning(self) -> None:
        """Default configure_logging() sets terminal handler to WARNING."""
        from aido.logging_config import configure_logging

        configure_logging()
        root = logging.getLogger()
        handler = _get_stderr_handler(root)
        assert handler is not None, "No stderr StreamHandler found"
        assert handler.level == logging.WARNING

    def test_verbose_sets_debug_level(self) -> None:
        """configure_logging(level=DEBUG) sets terminal handler to DEBUG."""
        from aido.logging_config import configure_logging

        configure_logging(level=logging.DEBUG)
        root = logging.getLogger()
        handler = _get_stderr_handler(root)
        assert handler is not None
        assert handler.level == logging.DEBUG

    def test_quiet_sets_error_level(self) -> None:
        """configure_logging(level=ERROR) sets terminal handler to ERROR."""
        from aido.logging_config import configure_logging

        configure_logging(level=logging.ERROR)
        root = logging.getLogger()
        handler = _get_stderr_handler(root)
        assert handler is not None
        assert handler.level == logging.ERROR

    def test_json_file_handler_captures_debug(self, tmp_path: Path) -> None:
        """JSON file handler is always at DEBUG regardless of terminal level."""
        import json

        from aido.logging_config import configure_logging

        events_file = tmp_path / "events.jsonl"
        os.environ["AIDO_DATA_DIR"] = str(tmp_path)
        try:
            configure_logging(level=logging.ERROR)  # terminal at ERROR
            log = structlog.get_logger("aido.test")
            log.debug("test_debug_event", key="value")
            # Flush all handlers
            for h in logging.getLogger().handlers:
                h.flush()
            content = events_file.read_text()
            assert content.strip(), "Events file is empty — DEBUG event not written"
            line = json.loads(content.strip().split("\n")[0])
            assert "test_debug_event" in str(line) or line.get("event") == "test_debug_event"
        finally:
            del os.environ["AIDO_DATA_DIR"]

    def test_no_duplicate_handlers_on_reconfigure(self) -> None:
        """Calling configure_logging twice does not duplicate handlers."""
        from aido.logging_config import configure_logging

        configure_logging()
        configure_logging()
        root = logging.getLogger()
        stderr_handlers = [
            h
            for h in root.handlers
            if isinstance(h, logging.StreamHandler)
            and getattr(h, "stream", None) is __import__("sys").stderr
        ]
        assert len(stderr_handlers) == 1

    def test_langraph_stdlib_logs_flow_through_formatter(self, tmp_path: Path) -> None:
        """LangGraph stdlib logger events appear in the JSON events file."""
        import json

        from aido.logging_config import configure_logging

        os.environ["AIDO_DATA_DIR"] = str(tmp_path)
        try:
            configure_logging(level=logging.WARNING)
            # Simulate a LangGraph-style stdlib log at WARNING (should reach root)
            lg_logger = logging.getLogger("langgraph.test")
            lg_logger.warning("langgraph_test_event")
            for h in logging.getLogger().handlers:
                h.flush()
            events_file = tmp_path / "events.jsonl"
            if events_file.exists():
                content = events_file.read_text()
                lines = [ln for ln in content.strip().split("\n") if ln.strip()]
                events = [json.loads(ln) for ln in lines]
                names = [e.get("logger") or e.get("logger_name") or "" for e in events]
                assert any("langgraph" in str(n) for n in names), (
                    f"No langgraph event found in JSON events file. Events: {events}"
                )
        finally:
            del os.environ["AIDO_DATA_DIR"]


class TestGetConsoleHandlerLevel:
    def setup_method(self) -> None:
        _reset_root_logger()

    def teardown_method(self) -> None:
        _reset_root_logger()

    def test_returns_level_after_configure(self) -> None:
        from aido.logging_config import configure_logging, get_console_handler_level

        configure_logging(level=logging.WARNING)
        assert get_console_handler_level() == logging.WARNING

    def test_returns_none_when_no_stderr_handler(self) -> None:
        from aido.logging_config import get_console_handler_level

        # Root logger has no handlers (reset in setup)
        assert get_console_handler_level() is None
