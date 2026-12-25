"""Web-fetch summarization retry + raw fallback resilience tests."""

from __future__ import annotations

import argparse
from unittest.mock import MagicMock, patch

import pytest
import structlog.testing

from aido import cmd_web


class _StatusError(RuntimeError):
    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


def _mock_httpx_response(text: str, status_code: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.text = text
    resp.status_code = status_code
    resp.raise_for_status = MagicMock()
    return resp


def _mock_text_response(text: str) -> MagicMock:
    resp = MagicMock()
    block = MagicMock()
    block.type = "text"
    block.text = text
    resp.content = [block]
    return resp


def _make_args(**kwargs) -> argparse.Namespace:
    defaults = {
        "url": "https://example.com/large-doc",
        "no_summarize": False,
        "max_chars": 8000,
        "summarize_retries": 2,
    }
    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


@pytest.fixture(autouse=True)
def _configured_billing_policy(configured_machine_profiles):
    """Ensure billing policy is explicitly configured for cmd_webfetch tests."""


def test_given_persistent_foundry_403_when_webfetch_runs_then_retries_with_backoff_and_falls_back_to_raw(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", "test-key")
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://foundry.example.com/anthropic")
    monkeypatch.setenv("CLAUDE_CODE_USE_FOUNDRY", "1")
    monkeypatch.setenv("AIDO_MACHINE_ID", "metered-1.example.test")

    large = "RAW-PAYLOAD-" + ("Z" * 12000)
    sleeps: list[float] = []
    monkeypatch.setattr(cmd_web.time, "sleep", sleeps.append)

    with (
        patch("httpx.get", return_value=_mock_httpx_response(large)),
        patch("anthropic.Anthropic") as mock_cls,
        structlog.testing.capture_logs() as logs,
    ):
        mock_client = MagicMock()
        mock_cls.return_value = mock_client
        mock_client.messages.create.side_effect = _StatusError(
            "Error code: 403 - Forbidden by APIM", status_code=403
        )

        cmd_web.cmd_webfetch(_make_args(max_chars=500, summarize_retries=2))

    out = capsys.readouterr().out
    assert out.strip() == large[:500]
    assert mock_client.messages.create.call_count == 3
    assert sleeps == [1.0, 2.0]
    fallback_events = [row for row in logs if row.get("event") == "summarize_fallback_raw"]
    assert len(fallback_events) == 1
    assert fallback_events[0]["attempts"] == 3
    assert fallback_events[0]["retryable"] is True


def test_given_transient_foundry_403_then_success_when_webfetch_runs_then_returns_summary(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", "test-key")
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://foundry.example.com/anthropic")
    monkeypatch.setenv("CLAUDE_CODE_USE_FOUNDRY", "1")
    monkeypatch.setenv("AIDO_MACHINE_ID", "metered-1.example.test")

    large = "M" * 12000
    sleeps: list[float] = []
    monkeypatch.setattr(cmd_web.time, "sleep", sleeps.append)

    with (
        patch("httpx.get", return_value=_mock_httpx_response(large)),
        patch("anthropic.Anthropic") as mock_cls,
        structlog.testing.capture_logs() as logs,
    ):
        mock_client = MagicMock()
        mock_cls.return_value = mock_client
        mock_client.messages.create.side_effect = [
            _StatusError("Error code: 403 - transient APIM block", status_code=403),
            _mock_text_response("Recovered summary after backoff."),
        ]

        cmd_web.cmd_webfetch(_make_args(max_chars=500, summarize_retries=2))

    out = capsys.readouterr().out
    assert "Recovered summary after backoff." in out
    assert mock_client.messages.create.call_count == 2
    assert sleeps == [1.0]
    assert not any(row.get("event") == "summarize_fallback_raw" for row in logs)


def test_given_non_retryable_summarizer_error_when_webfetch_runs_then_falls_back_without_sleeping(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", "test-key")
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://foundry.example.com/anthropic")
    monkeypatch.setenv("CLAUDE_CODE_USE_FOUNDRY", "1")
    monkeypatch.setenv("AIDO_MACHINE_ID", "metered-1.example.test")

    large = "N" * 12000
    sleeps: list[float] = []
    monkeypatch.setattr(cmd_web.time, "sleep", sleeps.append)

    with (
        patch("httpx.get", return_value=_mock_httpx_response(large)),
        patch("anthropic.Anthropic") as mock_cls,
        structlog.testing.capture_logs() as logs,
    ):
        mock_client = MagicMock()
        mock_cls.return_value = mock_client
        mock_client.messages.create.side_effect = _StatusError(
            "Error code: 400 - bad request", status_code=400
        )

        cmd_web.cmd_webfetch(_make_args(max_chars=400, summarize_retries=2))

    out = capsys.readouterr().out
    assert out.strip() == large[:400]
    assert mock_client.messages.create.call_count == 1
    assert sleeps == []
    fallback_events = [row for row in logs if row.get("event") == "summarize_fallback_raw"]
    assert len(fallback_events) == 1
    assert fallback_events[0]["attempts"] == 1
    assert fallback_events[0]["retryable"] is False


def test_given_auth_failure_during_summarize_setup_when_webfetch_runs_then_falls_back_to_raw(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", "test-key")
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://foundry.example.com/anthropic")
    monkeypatch.setenv("CLAUDE_CODE_USE_FOUNDRY", "1")
    monkeypatch.setenv("AIDO_MACHINE_ID", "metered-1.example.test")

    large = "K" * 12000

    with (
        patch("httpx.get", return_value=_mock_httpx_response(large)),
        patch("aido.auth.resolve_auth", side_effect=RuntimeError("403 token denied")),
        structlog.testing.capture_logs() as logs,
    ):
        cmd_web.cmd_webfetch(_make_args(max_chars=300, summarize_retries=0))

    out = capsys.readouterr().out
    assert out.strip() == large[:300]
    assert any(row.get("event") == "summarize_fallback_raw" for row in logs)


def test_summarize_with_raw_fallback_helper_supports_5xx_and_empty_summary() -> None:
    sleeps: list[float] = []
    calls = 0

    def flaky_503(_text: str) -> str | None:
        nonlocal calls
        calls += 1
        raise _StatusError("503 Service Unavailable", status_code=503)

    with structlog.testing.capture_logs() as logs:
        output, summarized = cmd_web.summarize_with_raw_fallback(
            "abcdef",
            max_chars=4,
            summarize_fn=flaky_503,
            url="https://example.com/503",
            backoff_schedule=(0.5, 1.0),
            sleep_fn=sleeps.append,
        )

    assert output == "abcd"
    assert summarized is False
    assert calls == 3
    assert sleeps == [0.5, 1.0]
    assert any(row.get("event") == "summarize_fallback_raw" for row in logs)

    with structlog.testing.capture_logs() as empty_logs:
        empty_output, empty_summarized = cmd_web.summarize_with_raw_fallback(
            "abcdef",
            max_chars=4,
            summarize_fn=lambda _text: "",
            url="https://example.com/empty",
            backoff_schedule=(0.5,),
            sleep_fn=lambda _s: None,
        )

    assert empty_output == "abcd"
    assert empty_summarized is False
    assert any(row.get("event") == "summarize_fallback_raw" for row in empty_logs)


def test_cli_webfetch_parses_summarize_retries_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    from aido import cli

    captured: list[argparse.Namespace] = []
    monkeypatch.setattr(cmd_web, "cmd_webfetch", captured.append)
    monkeypatch.setattr(
        "sys.argv", ["aido", "webfetch", "https://example.com", "--summarize-retries", "4"]
    )
    cli.main()
    monkeypatch.setattr("sys.argv", ["aido", "webfetch", "https://example.com"])
    cli.main()

    assert [args.summarize_retries for args in captured] == [4, 2]
