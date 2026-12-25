"""Tests for the decoupled web-search executor (TASK-0 T-03 / D2a, TASK-0).

The executor lets a reasoning model that cannot proxy ``web_search_20250305`` (a
Vertex-only model such as claude-opus-4-8, or any Bedrock-served model) perform web
search by delegating to whichever backend the machine profile resolves to and
injecting the result back. These tests pin:
  - the client-side tool spec is a *custom* tool (no server ``type``),
  - availability + model-support reporting follow the profile registry,
  - graceful error strings (never raises) so the research loop survives,
  - an unavailable provider is an *error*, never an empty success,
  - the happy path returns the search summary text with its source URLs.

Provider-specific behavior (transport, Foundry tool spec, model fail-fast) lives in
tests/test_web_search_backends.py and tests/test_mcp_web_search.py.
"""

from typing import ClassVar
from unittest.mock import MagicMock, patch

import pytest

from aido.research.web_search import (
    WEB_SEARCH_CLIENT_TOOL,
    execute_web_search,
    web_search_available,
    web_search_backend_accepts_model,
)
from aido.web_search_backends import SearchResult

_MCP_TARGET = "aido.mcp_web_search.call_mcp_tool"


def _mock_search_response(text: str = "Found: example.com says X"):
    resp = MagicMock()
    resp.content = [MagicMock(type="text", text=text)]
    return resp


def _no_foundry(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY_1", raising=False)
    monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_FOUNDRY_BASE_URL", raising=False)


class TestClientToolSpec:
    def test_client_tool_named_web_search(self):
        assert WEB_SEARCH_CLIENT_TOOL["name"] == "web_search"

    def test_client_tool_has_no_server_type(self):
        """Critical: a `type` key would make it the server-side tool and force the
        reasoning call onto a web_search-capable backend, defeating decoupling."""
        assert "type" not in WEB_SEARCH_CLIENT_TOOL

    def test_client_tool_requires_query(self):
        assert WEB_SEARCH_CLIENT_TOOL["input_schema"]["required"] == ["query"]


class TestWebSearchAvailable:
    def test_true_when_foundry_key_and_url_present(self, monkeypatch):
        monkeypatch.setenv("AIDO_MACHINE_ID", "subscription-1.example.test")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", "fk")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://gw.example")
        assert web_search_available() is True

    def test_false_when_url_missing(self, monkeypatch):
        monkeypatch.setenv("AIDO_MACHINE_ID", "subscription-1.example.test")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", "fk")
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_BASE_URL", raising=False)
        assert web_search_available() is False

    def test_false_when_key_missing(self, monkeypatch):
        monkeypatch.setenv("AIDO_MACHINE_ID", "subscription-1.example.test")
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY_1", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY", raising=False)
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://gw.example")
        assert web_search_available() is False

    def test_true_with_legacy_key_var(self, monkeypatch):
        monkeypatch.setenv("AIDO_MACHINE_ID", "subscription-1.example.test")
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY_1", raising=False)
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY", "legacy")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://gw.example")
        assert web_search_available() is True

    @pytest.mark.usefixtures("mcp_search_url")
    def test_true_on_metered_api_without_any_foundry_credentials(self, monkeypatch):
        """TASK-0: the MCP backend needs no credentials at all."""
        monkeypatch.setenv("AIDO_MACHINE_ID", "metered-4.example.test")
        _no_foundry(monkeypatch)
        assert web_search_available() is True


class TestWebSearchBackendAcceptsModel:
    def test_true_for_foundry(self, monkeypatch):
        monkeypatch.setenv("AIDO_MACHINE_ID", "subscription-1.example.test")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", "fk")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://gw.example")
        assert web_search_backend_accepts_model() is True

    @pytest.mark.usefixtures("mcp_search_url")
    def test_false_for_mcp(self, monkeypatch):
        """The MCP server's input schema is {query} — there is no model to pass."""
        monkeypatch.setenv("AIDO_MACHINE_ID", "metered-4.example.test")
        _no_foundry(monkeypatch)
        assert web_search_backend_accepts_model() is False

    def test_false_when_no_backend_available(self, monkeypatch):
        monkeypatch.setenv("AIDO_MACHINE_ID", "subscription-1.example.test")
        _no_foundry(monkeypatch)
        assert web_search_backend_accepts_model() is False


class TestExecuteWebSearch:
    def test_empty_query_returns_error_without_calling_backend(self):
        backend = MagicMock()
        result = execute_web_search("   ", backend=backend)
        assert result.startswith("[web_search error]")
        backend.create.assert_not_called()

    def test_happy_path_returns_summary_text(self):
        backend = MagicMock()
        backend.create.return_value = _mock_search_response("ACME Corp founded 1999 (acme.com)")
        result = execute_web_search(
            "when was ACME founded", model="claude-haiku-4-5", backend=backend
        )
        assert "ACME Corp founded 1999" in result
        backend.create.assert_called_once()

    def test_uses_server_side_web_search_tool_in_subcall(self):
        backend = MagicMock()
        backend.create.return_value = _mock_search_response()
        execute_web_search("q", model="claude-haiku-4-5", backend=backend)
        tools = backend.create.call_args.kwargs["tools"]
        assert any(t.get("type") == "web_search_20250305" for t in tools)

    def test_search_model_no_web_search_backend_raises_registry_fail_fast(self):
        """opus-4-8 is vertex-only; vertex has no web_search → registry refuses.
        Must return an error string before spending the backend call."""
        backend = MagicMock()
        result = execute_web_search("q", model="claude-opus-4-8", backend=backend)
        assert result.startswith("[web_search error]")
        assert "claude-opus-4-8" in result
        backend.create.assert_not_called()

    def test_backend_create_exception_returns_error_string(self):
        backend = MagicMock()
        backend.create.side_effect = RuntimeError("gateway 500")
        result = execute_web_search("q", model="claude-haiku-4-5", backend=backend)
        assert result.startswith("[web_search error]")
        assert "gateway 500" in result

    def test_no_backend_and_no_provider_available_returns_error(self, monkeypatch):
        monkeypatch.setenv("AIDO_MACHINE_ID", "subscription-1.example.test")
        _no_foundry(monkeypatch)
        result = execute_web_search("q", model="claude-haiku-4-5")
        assert result.startswith("[web_search error]")
        assert "No web-search backend is configured" in result

    def test_empty_response_returns_no_results_marker(self):
        backend = MagicMock()
        empty = MagicMock()
        empty.content = []
        backend.create.return_value = empty
        result = execute_web_search("q", model="claude-haiku-4-5", backend=backend)
        assert result == "[web_search] no results returned"

    def test_defaults_to_haiku_when_model_omitted(self):
        backend = MagicMock()
        backend.create.return_value = _mock_search_response()
        execute_web_search("q", backend=backend)
        assert "haiku" in backend.create.call_args.kwargs["model"]

    def test_falls_back_to_make_foundry_backend_when_no_backend_passed(self, monkeypatch):
        monkeypatch.setenv("AIDO_MACHINE_ID", "metered-1.example.test")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", "fk")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://gw.example")
        fake_backend = MagicMock()
        fake_backend.create.return_value = _mock_search_response("via factory")
        with patch("aido.research.backends.make_foundry_backend", return_value=fake_backend):
            result = execute_web_search("q", model="claude-haiku-4-5")
        assert "via factory" in result


@pytest.mark.usefixtures("mcp_search_url")
class TestExecuteWebSearchViaMcp:
    """TASK-0: on a metered API profile machine with no Foundry credentials, the profile
    resolves to the MCP backend and the summary carries its source URLs."""

    @pytest.fixture(autouse=True)
    def _mcp_no_foundry(self, monkeypatch):
        monkeypatch.setenv("AIDO_MACHINE_ID", "metered-4.example.test")
        _no_foundry(monkeypatch)

    _RESULT: ClassVar[dict] = {
        "content": [{"type": "text", "text": "{}"}],
        "structuredContent": {
            "Summary": "Claude Opus 5 was released on July 24, 2026.",
            "Sources": ["https://www.anthropic.com/news/claude-opus-5"],
        },
        "isError": False,
    }

    def test_returns_summary_with_source_urls(self):
        with patch(_MCP_TARGET, return_value=self._RESULT):
            result = execute_web_search("Claude Opus 5 release date")
        assert "released on July 24, 2026" in result
        # The URLs must remain in the text so _extract_summary_urls reaches the ledger.
        assert "https://www.anthropic.com/news/claude-opus-5" in result

    def test_transport_failure_returns_error_string_not_empty_success(self):
        """AC5: off-network must never look like a zero-result search."""
        from aido.mcp_web_search import McpTransportError

        with patch(_MCP_TARGET, side_effect=McpTransportError("unreachable at https://x/mcp")):
            result = execute_web_search("q")
        assert result.startswith("[web_search error]")
        assert "unreachable" in result

    def test_model_argument_is_refused_not_silently_ignored(self):
        with patch(_MCP_TARGET) as mock_call:
            result = execute_web_search("q", model="claude-haiku-4-5")
        mock_call.assert_not_called()
        assert result.startswith("[web_search error]")
        assert "takes no model" in result


@pytest.mark.usefixtures("mcp_search_url")
class TestExecuteWebSearchEmptyResultIsMarked:
    """An empty answer must be reported as such, not returned as blank content."""

    def test_empty_result_returns_no_results_marker(self, monkeypatch):
        monkeypatch.setenv("AIDO_MACHINE_ID", "metered-4.example.test")
        _no_foundry(monkeypatch)
        with patch(
            "aido.web_search_backends.McpSearchBackend.search",
            return_value=SearchResult(answer="", sources=[]),
        ):
            assert execute_web_search("q") == "[web_search] no results returned"


@pytest.fixture(autouse=True)
def _configured_billing_policy(configured_machine_profiles):
    """Tests select a billing policy explicitly rather than relying on host names."""
