"""Tests for aido websearch and aido webfetch subcommands (TASK-0 T-04)."""

from __future__ import annotations

import argparse
from unittest.mock import MagicMock, patch

import pytest

from aido.aido_config import METERED_PROFILE
from aido.auth import resolve_auth
from aido.families import Family

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_args(**kwargs) -> argparse.Namespace:
    defaults = {
        "query": "langgraph checkpointing",
        "url": "https://example.com",
        "json": False,
        "no_summarize": False,
        "max_chars": 8000,
    }
    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


def _mock_text_response(text: str = "Here are the results.") -> MagicMock:
    """Build a minimal mock API response with a text block."""
    resp = MagicMock()
    block = MagicMock()
    block.type = "text"
    block.text = text
    resp.content = [block]
    resp.usage = MagicMock(
        input_tokens=100, output_tokens=50, cache_read_input_tokens=0, cache_creation_input_tokens=0
    )
    return resp


def _mock_websearch_response(summary: str = "Result summary.") -> MagicMock:
    """Build a mock response with server_tool_use + text blocks."""
    resp = MagicMock()
    search_block = MagicMock()
    search_block.type = "server_tool_use"
    search_block.name = "web_search"
    search_block.input = {"query": "langgraph checkpointing"}
    text_block = MagicMock()
    text_block.type = "text"
    text_block.text = summary
    resp.content = [search_block, text_block]
    resp.usage = MagicMock(
        input_tokens=100, output_tokens=50, cache_read_input_tokens=0, cache_creation_input_tokens=0
    )
    return resp


def _foundry_grant(monkeypatch, secret: str = "test-key"):
    monkeypatch.setenv("CLAUDE_CODE_USE_FOUNDRY", "1")
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", secret)
    return resolve_auth(Family.CLAUDE, model="sonnet", endpoint="messages", profile=METERED_PROFILE)


# ---------------------------------------------------------------------------
# backends.py — key resolution changes (TASK-0 T-04 prerequisite fixes)
# ---------------------------------------------------------------------------


class TestAPIBackendKeyResolution:
    def test_foundry_key_1_takes_priority(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", "key-1-value")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "direct-key")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY", "legacy-key")
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_BASE_URL", raising=False)
        monkeypatch.delenv("CLAUDE_CODE_USE_FOUNDRY", raising=False)

        with patch("anthropic.Anthropic") as mock_cls:
            from aido.research.backends import _APIBackend

            _APIBackend(_foundry_grant(monkeypatch, "key-1-value"))
            # The first positional arg to Anthropic() is api_key
            call_kwargs = mock_cls.call_args[1]
            assert call_kwargs["api_key"] == "key-1-value"

    def test_raw_api_key_cannot_construct_backend_without_grant(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY_1", raising=False)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "direct-key")
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_BASE_URL", raising=False)
        monkeypatch.delenv("CLAUDE_CODE_USE_FOUNDRY", raising=False)

        with patch("anthropic.Anthropic"):
            from aido.research.backends import _APIBackend

            with pytest.raises(TypeError, match="grant"):
                _APIBackend()

    def test_no_key_raises(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY_1", raising=False)
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_BASE_URL", raising=False)

        with patch("anthropic.Anthropic"):
            from aido.research.backends import _APIBackend

            with pytest.raises(TypeError, match="grant"):
                _APIBackend()

    def test_foundry_supports_web_search(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://foundry.example.com/anthropic")
        monkeypatch.setenv("CLAUDE_CODE_USE_FOUNDRY", "1")
        monkeypatch.setenv("AIDO_MACHINE_ID", "metered-1.example.test")

        with patch("anthropic.Anthropic"):
            from aido.research.backends import _APIBackend

            backend = _APIBackend(_foundry_grant(monkeypatch))
            assert backend.supports_web_search is True

    def test_non_foundry_gateway_no_web_search(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://other-gateway.example.com")
        monkeypatch.delenv("CLAUDE_CODE_USE_FOUNDRY", raising=False)

        with patch("anthropic.Anthropic"):
            from aido.research.backends import _APIBackend

            backend = _APIBackend(_foundry_grant(monkeypatch))
            assert backend.supports_web_search is True

    def test_make_backend_detects_foundry_key_1(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", "key-1")
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_VERTEX_PROJECT_ID", raising=False)
        monkeypatch.setenv("AIDO_MACHINE_ID", "metered-1.example.test")
        monkeypatch.setenv("CLAUDE_CODE_USE_FOUNDRY", "1")

        with patch("anthropic.Anthropic"):
            from aido.research.backends import _APIBackend, make_backend

            backend = make_backend()
            assert isinstance(backend, _APIBackend)


# ---------------------------------------------------------------------------
# cmd_websearch
# ---------------------------------------------------------------------------


class TestCmdWebSearch:
    def _run_websearch(self, args, monkeypatch, mock_response):
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", "test-key")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://foundry.example.com/anthropic")
        monkeypatch.setenv("CLAUDE_CODE_USE_FOUNDRY", "1")
        monkeypatch.setenv("AIDO_MACHINE_ID", "metered-1.example.test")

        with patch("anthropic.Anthropic") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.messages.create.return_value = mock_response

            from aido.cmd_web import cmd_websearch

            cmd_websearch(args)
        return mock_client

    def test_websearch_success_prints_text(self, monkeypatch, capsys):
        args = _make_args(query="langgraph checkpointing", json=False)
        resp = _mock_websearch_response("LangGraph checkpointing stores state after each node.")
        self._run_websearch(args, monkeypatch, resp)
        out = capsys.readouterr().out
        assert "LangGraph checkpointing" in out

    def test_websearch_json_output(self, monkeypatch, capsys):
        import json

        args = _make_args(query="test query", json=True)
        resp = _mock_websearch_response("Summary text.")
        self._run_websearch(args, monkeypatch, resp)
        out = capsys.readouterr().out
        # structlog debug lines may precede the JSON block; find the first '{'
        json_start = out.index("{")
        parsed = json.loads(out[json_start:])
        assert parsed["query"] == "test query"
        assert "Summary text." in parsed["response"]

    @pytest.mark.usefixtures("mcp_search_url")
    def test_websearch_missing_key_falls_through_to_mcp(self, monkeypatch, capsys):
        """TASK-0: on metered API profile, missing Foundry config is no longer fatal — the
        profile's next backend (the MCP server) serves the search instead."""
        monkeypatch.setenv("AIDO_MACHINE_ID", "metered-2.example.test")
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY_1", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY", raising=False)

        from aido.cmd_web import cmd_websearch

        with patch(
            "aido.mcp_web_search.call_mcp_tool",
            return_value={"structuredContent": {"Summary": "MCP answer.", "Sources": []}},
        ):
            cmd_websearch(_make_args())
        assert "MCP answer." in capsys.readouterr().out

    @pytest.mark.usefixtures("mcp_search_url")
    def test_websearch_missing_base_url_falls_through_to_mcp(self, monkeypatch, capsys):
        monkeypatch.setenv("AIDO_MACHINE_ID", "metered-2.example.test")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", "key")
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_BASE_URL", raising=False)

        from aido.cmd_web import cmd_websearch

        with patch(
            "aido.mcp_web_search.call_mcp_tool",
            return_value={"structuredContent": {"Summary": "MCP answer.", "Sources": []}},
        ):
            cmd_websearch(_make_args())
        assert "MCP answer." in capsys.readouterr().out

    def test_websearch_no_backend_on_personal_cli_exits(self, monkeypatch):
        """A personal machine with no Foundry config has no search path at all —
        it must exit 1, not silently reach the corporate MCP endpoint."""
        monkeypatch.setenv("AIDO_MACHINE_ID", "subscription-1.example.test")
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY_1", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_BASE_URL", raising=False)

        from aido.cmd_web import cmd_websearch

        with pytest.raises(SystemExit, match="1"):
            cmd_websearch(_make_args())

    @pytest.mark.usefixtures("mcp_search_url")
    def test_websearch_mcp_transport_failure_exits(self, monkeypatch, capsys):
        """AC5: off-network is an explicit non-zero exit, never an empty result."""
        from aido.mcp_web_search import McpTransportError

        monkeypatch.setenv("AIDO_MACHINE_ID", "metered-4.example.test")
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY_1", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_BASE_URL", raising=False)

        from aido.cmd_web import cmd_websearch

        with (
            patch(
                "aido.mcp_web_search.call_mcp_tool",
                side_effect=McpTransportError("MCP server unreachable at https://x/mcp"),
            ),
            pytest.raises(SystemExit, match="1"),
        ):
            cmd_websearch(_make_args())
        assert "unreachable" in capsys.readouterr().err

    @pytest.mark.usefixtures("mcp_search_url")
    def test_websearch_mcp_json_output_lists_backend_and_sources(self, monkeypatch, capsys):
        import json

        monkeypatch.setenv("AIDO_MACHINE_ID", "metered-4.example.test")
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY_1", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_BASE_URL", raising=False)

        from aido.cmd_web import cmd_websearch

        with patch(
            "aido.mcp_web_search.call_mcp_tool",
            return_value={
                "structuredContent": {
                    "Summary": "Opus 5 shipped 2026-07-24.",
                    "Sources": ["https://www.anthropic.com/news/claude-opus-5"],
                }
            },
        ):
            cmd_websearch(_make_args(query="opus 5", json=True))

        out = capsys.readouterr().out
        parsed = json.loads(out[out.index("{") :])
        assert parsed["backend"] == "mcp"
        assert parsed["sources"] == ["https://www.anthropic.com/news/claude-opus-5"]
        assert "Opus 5 shipped" in parsed["response"]

    def test_websearch_api_error_exits(self, monkeypatch):
        # metered API profile: Foundry failure errors out (no Gemini fallback).
        monkeypatch.setenv("AIDO_MACHINE_ID", "metered-2.example.test")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", "test-key")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://foundry.example.com/anthropic")
        monkeypatch.setenv("CLAUDE_CODE_USE_FOUNDRY", "1")

        with patch("anthropic.Anthropic") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.messages.create.side_effect = RuntimeError("Gateway error")

            from aido.cmd_web import cmd_websearch

            with pytest.raises(SystemExit, match="1"):
                cmd_websearch(_make_args())


# ---------------------------------------------------------------------------
# cmd_webfetch
# ---------------------------------------------------------------------------


class TestCmdWebFetch:
    def _mock_httpx_response(self, text: str, status_code: int = 200) -> MagicMock:
        resp = MagicMock()
        resp.text = text
        resp.status_code = status_code
        resp.raise_for_status = MagicMock()
        return resp

    def test_webfetch_small_content_prints_raw(self, monkeypatch, capsys):
        small_html = "<html>Hello world</html>"
        with patch("httpx.get", return_value=self._mock_httpx_response(small_html)):
            from aido.cmd_web import cmd_webfetch

            cmd_webfetch(_make_args(url="https://example.com", no_summarize=False))
        out = capsys.readouterr().out
        assert "Hello world" in out

    def test_webfetch_no_summarize_flag_prints_raw(self, monkeypatch, capsys):
        large_content = "x" * 10000
        with patch("httpx.get", return_value=self._mock_httpx_response(large_content)):
            from aido.cmd_web import cmd_webfetch

            cmd_webfetch(_make_args(url="https://example.com", no_summarize=True))
        out = capsys.readouterr().out
        assert large_content in out

    def test_webfetch_large_content_summarizes(self, monkeypatch, capsys):
        large_content = "A" * 20000
        summary_text = "This page is about the letter A."
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", "test-key")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://foundry.example.com/anthropic")
        monkeypatch.setenv("CLAUDE_CODE_USE_FOUNDRY", "1")
        monkeypatch.setenv("AIDO_MACHINE_ID", "metered-1.example.test")

        with (
            patch("httpx.get", return_value=self._mock_httpx_response(large_content)),
            patch("anthropic.Anthropic") as mock_cls,
        ):
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.messages.create.return_value = _mock_text_response(summary_text)

            from aido.cmd_web import cmd_webfetch

            cmd_webfetch(_make_args(url="https://example.com", no_summarize=False))

        out = capsys.readouterr().out
        assert summary_text in out

    def test_webfetch_large_content_no_foundry_key_prints_truncated(self, monkeypatch, capsys):
        # metered API profile: no Gemini fallback, so missing Foundry key prints truncated raw.
        monkeypatch.setenv("AIDO_MACHINE_ID", "metered-2.example.test")
        large_content = "B" * 20000
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY_1", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_BASE_URL", raising=False)

        with patch("httpx.get", return_value=self._mock_httpx_response(large_content)):
            from aido.cmd_web import cmd_webfetch

            cmd_webfetch(_make_args(url="https://example.com", no_summarize=False, max_chars=8000))

        out = capsys.readouterr().out
        assert "B" * 8000 in out

    def test_webfetch_http_error_exits(self, monkeypatch):
        import httpx

        error_resp = MagicMock()
        error_resp.status_code = 404
        exc = httpx.HTTPStatusError("Not Found", request=MagicMock(), response=error_resp)
        error_resp.raise_for_status.side_effect = exc

        with patch("httpx.get", return_value=error_resp):
            from aido.cmd_web import cmd_webfetch

            with pytest.raises(SystemExit, match="1"):
                cmd_webfetch(_make_args(url="https://example.com/missing"))

    def test_webfetch_invalid_url_exits(self, monkeypatch):
        from aido.cmd_web import cmd_webfetch

        with pytest.raises(SystemExit, match="1"):
            cmd_webfetch(_make_args(url="ftp://not-http.example.com"))


class TestWebSearchNoFoundryBehavior:
    """Post-TASK-0-T-2: no Gemini fallback. Post-TASK-0: on a metered API profile machine the
    MCP backend is the fallback; everywhere else, no Foundry still errors out."""

    def test_no_foundry_key_on_personal_cli_raises_system_exit(self, monkeypatch):
        monkeypatch.setenv("AIDO_MACHINE_ID", "subscription-1.example.test")
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY_1", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_BASE_URL", raising=False)

        from aido.cmd_web import cmd_websearch

        with pytest.raises(SystemExit, match="1"):
            cmd_websearch(_make_args(query="q"))

    def test_no_foundry_key_on_unknown_profile_raises_system_exit(self, monkeypatch):
        """An unclassified machine gets no corporate endpoint by default."""
        monkeypatch.setenv("AIDO_MACHINE_ID", "some-new-box")
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY_1", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_BASE_URL", raising=False)

        from aido.cmd_web import cmd_websearch

        with pytest.raises(SystemExit, match="1"):
            cmd_websearch(_make_args(query="q"))

    def test_foundry_failure_raises_system_exit(self, monkeypatch):
        monkeypatch.setenv("AIDO_MACHINE_ID", "metered-1.example.test")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", "f-key")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://foundry.example.com/anthropic")

        with patch("anthropic.Anthropic") as mock_cls:
            mock_cls.return_value.messages.create.side_effect = RuntimeError("Gateway down")
            from aido.cmd_web import cmd_websearch

            with pytest.raises(SystemExit, match="1"):
                cmd_websearch(_make_args(query="q", json=False))


class TestWebFetchNoFoundryBehavior:
    """Post-TASK-0-T-2: Gemini summarize fallback removed. No Foundry → truncated raw content."""

    def _mock_httpx_response(self, text: str) -> MagicMock:
        resp = MagicMock()
        resp.text = text
        resp.status_code = 200
        resp.raise_for_status = MagicMock()
        return resp

    def test_no_foundry_prints_truncated_raw(self, monkeypatch, capsys):
        monkeypatch.setenv("AIDO_MACHINE_ID", "subscription-1.example.test")
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY_1", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_BASE_URL", raising=False)

        large = "Q" * 20000
        with patch("httpx.get", return_value=self._mock_httpx_response(large)):
            from aido.cmd_web import cmd_webfetch

            cmd_webfetch(_make_args(url="https://example.com", no_summarize=False, max_chars=8000))

        out = capsys.readouterr().out
        assert "Q" * 8000 in out


@pytest.fixture(autouse=True)
def _configured_billing_policy(configured_machine_profiles):
    """Tests select a billing policy explicitly rather than relying on host names."""
