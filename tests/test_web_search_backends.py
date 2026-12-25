"""TASK-0: profile-driven web-search backend registry.

Covers the ACs: profile-driven selection (never host-string sniffing at the call
site), personal profiles keeping the unchanged Foundry path, an explicit
unavailability error instead of a silent zero-result run, and a loud failure when a
model is handed to a backend that has no model parameter.

Unit tests mock at the MCP transport boundary (``aido.mcp_web_search.call_mcp_tool``)
and at the Foundry messages boundary (an injected ``MessagesBackend``).
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from aido.aido_config import METERED_PROFILE
from aido.mcp_web_search import McpTransportError
from aido.web_search_backends import (
    FoundrySearchBackend,
    McpSearchBackend,
    ModelNotSupportedError,
    SearchResult,
    WebSearchCallError,
    WebSearchUnavailableError,
    backend_order,
    require_search_backend,
    resolve_search_backend,
)

_MCP_TARGET = "aido.mcp_web_search.call_mcp_tool"

_LIVE_RESULT = {
    "content": [{"type": "text", "text": '{"Summary": "...", "Sources": []}'}],
    "structuredContent": {
        "Summary": "Claude Opus 5 was released on July 24, 2026.",
        "Sources": [
            "https://www.anthropic.com/news/claude-opus-5",
            "https://support.claude.com/en/articles/12138966-release-notes",
        ],
    },
    "isError": False,
}


@pytest.fixture(autouse=True)
def _no_foundry_env(monkeypatch):
    """Default every test to a machine with no Foundry credentials."""
    for var in (
        "ANTHROPIC_FOUNDRY_API_KEY_1",
        "ANTHROPIC_FOUNDRY_API_KEY",
        "ANTHROPIC_FOUNDRY_BASE_URL",
        "AIDO_MCP_SEARCH_TIMEOUT_S",
    ):
        monkeypatch.delenv(var, raising=False)


def _with_foundry(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", "fk")
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://gw.example/anthropic")


def _messages_backend(text: str = "Foundry says X (example.com)") -> MagicMock:
    backend = MagicMock()
    response = MagicMock()
    response.content = [MagicMock(type="text", text=text)]
    backend.create.return_value = response
    return backend


# ---------------------------------------------------------------------------
# Profile-driven selection
# ---------------------------------------------------------------------------


class TestBackendOrder:
    def test_given_personal_cli_when_ordered_then_foundry_only(self):
        """The corporate MCP endpoint must never be offered to a personal machine."""
        assert backend_order("personal-cli") == ("foundry",)

    def test_given_metered_api_when_ordered_then_foundry_first_then_mcp(self):
        """Foundry stays first so a Foundry-configured machine is unchanged."""
        assert backend_order(METERED_PROFILE) == ("foundry", "mcp")

    def test_given_unknown_profile_when_ordered_then_foundry_only(self):
        assert backend_order("unknown") == ("foundry",)


class TestResolveSearchBackend:
    def test_given_metered_profile_without_endpoints_when_resolved_then_none(self):
        assert resolve_search_backend(METERED_PROFILE) is None

    @pytest.mark.usefixtures("mcp_search_url")
    def test_given_metered_api_without_foundry_when_resolved_then_mcp(self, monkeypatch):
        monkeypatch.setenv("AIDO_MACHINE_ID", "metered-4.example.test")
        backend = resolve_search_backend()
        assert backend is not None
        assert backend.name == "mcp"

    @pytest.mark.usefixtures("mcp_search_url")
    def test_given_metered_api_with_foundry_when_resolved_then_foundry_wins(self, monkeypatch):
        monkeypatch.setenv("AIDO_MACHINE_ID", "metered-1.example.test")
        _with_foundry(monkeypatch)
        backend = resolve_search_backend()
        assert backend is not None
        assert backend.name == "foundry"

    def test_given_personal_cli_with_foundry_when_resolved_then_foundry(self, monkeypatch):
        monkeypatch.setenv("AIDO_MACHINE_ID", "subscription-1.example.test")
        _with_foundry(monkeypatch)
        backend = resolve_search_backend()
        assert backend is not None
        assert backend.name == "foundry"

    @pytest.mark.usefixtures("mcp_search_url")
    def test_given_personal_cli_without_foundry_when_resolved_then_none(self, monkeypatch):
        """A personal machine must NOT silently reach the corporate MCP server."""
        monkeypatch.setenv("AIDO_MACHINE_ID", "subscription-1.example.test")
        assert resolve_search_backend() is None

    @pytest.mark.usefixtures("mcp_search_url")
    def test_given_unknown_host_without_foundry_when_resolved_then_none(self, monkeypatch):
        monkeypatch.setenv("AIDO_MACHINE_ID", "not-a-fleet-machine")
        assert resolve_search_backend() is None

    @pytest.mark.usefixtures("mcp_search_url")
    def test_given_explicit_profile_when_resolved_then_env_host_ignored(self, monkeypatch):
        """Selection is by profile, not by reading AIDO_MACHINE_ID at the call site."""
        monkeypatch.setenv("AIDO_MACHINE_ID", "subscription-1.example.test")
        backend = resolve_search_backend(METERED_PROFILE)
        assert backend is not None
        assert backend.name == "mcp"


class TestRequireSearchBackend:
    def test_given_no_available_backend_when_required_then_raises_unavailable(self, monkeypatch):
        """AC5: never a silent zero-result run."""
        monkeypatch.setenv("AIDO_MACHINE_ID", "subscription-1.example.test")
        with pytest.raises(WebSearchUnavailableError) as exc:
            require_search_backend()
        assert "personal-cli" in str(exc.value)
        assert "foundry" in str(exc.value)

    @pytest.mark.usefixtures("mcp_search_url")
    def test_given_available_backend_when_required_then_returns_it(self, monkeypatch):
        monkeypatch.setenv("AIDO_MACHINE_ID", "metered-4.example.test")
        assert require_search_backend().name == "mcp"


# ---------------------------------------------------------------------------
# McpSearchBackend
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("mcp_search_url")
class TestMcpSearchBackend:
    def test_given_structured_content_when_searched_then_summary_and_sources(self):
        with patch(_MCP_TARGET, return_value=_LIVE_RESULT) as mock_call:
            result = McpSearchBackend().search("Claude Opus 5 release date")
        assert result.answer.startswith("Claude Opus 5 was released")
        assert result.sources == [
            "https://www.anthropic.com/news/claude-opus-5",
            "https://support.claude.com/en/articles/12138966-release-notes",
        ]
        assert mock_call.call_args.args[1] == "web_search"
        assert mock_call.call_args.args[2] == {"query": "Claude Opus 5 release date"}

    def test_given_missing_url_when_searched_then_rejects_without_a_request(self, monkeypatch):
        monkeypatch.delenv("AIDO_MCP_SEARCH_URL", raising=False)
        with (
            patch(_MCP_TARGET) as mock_call,
            pytest.raises(WebSearchCallError, match="AIDO_MCP_SEARCH_URL"),
        ):
            McpSearchBackend().search("q")
        mock_call.assert_not_called()

    def test_given_url_override_when_searched_then_uses_override(self, monkeypatch):
        monkeypatch.setenv("AIDO_MCP_SEARCH_URL", "https://staging.example/mcp")
        with patch(_MCP_TARGET, return_value=_LIVE_RESULT) as mock_call:
            McpSearchBackend().search("q")
        assert mock_call.call_args.args[0] == "https://staging.example/mcp"

    def test_given_timeout_override_when_searched_then_passed_through(self, monkeypatch):
        monkeypatch.setenv("AIDO_MCP_SEARCH_TIMEOUT_S", "5")
        with patch(_MCP_TARGET, return_value=_LIVE_RESULT) as mock_call:
            McpSearchBackend().search("q")
        assert mock_call.call_args.kwargs["timeout"] == 5.0

    def test_given_unparseable_timeout_when_searched_then_falls_back_to_default(self, monkeypatch):
        monkeypatch.setenv("AIDO_MCP_SEARCH_TIMEOUT_S", "soon")
        with patch(_MCP_TARGET, return_value=_LIVE_RESULT) as mock_call:
            McpSearchBackend().search("q")
        assert mock_call.call_args.kwargs["timeout"] == 60.0

    def test_given_structured_content_without_sources_key_when_searched_then_no_sources(self):
        """Measured live 2026-08-04: the server omits ``Sources`` entirely for some
        queries ("LangGraph checkpointing" returned only ``Summary``). That must yield
        an answer with an empty source list, not a KeyError."""
        without_sources = {
            "content": [{"type": "text", "text": "{}"}],
            "structuredContent": {"Summary": "LangGraph supports checkpointing."},
            "isError": False,
        }
        with patch(_MCP_TARGET, return_value=without_sources):
            result = McpSearchBackend().search("LangGraph checkpointing")
        assert result.answer == "LangGraph supports checkpointing."
        assert result.sources == []

    def test_given_non_list_sources_when_searched_then_no_sources(self):
        odd = {
            "structuredContent": {"Summary": "S.", "Sources": "not-a-list"},
            "isError": False,
        }
        with patch(_MCP_TARGET, return_value=odd):
            result = McpSearchBackend().search("q")
        assert result.sources == []

    def test_given_only_text_content_when_searched_then_falls_back_to_text(self):
        """A server build without structuredContent must still yield an answer."""
        result_without_structured = {
            "content": [{"type": "text", "text": "plain text answer"}],
            "isError": False,
        }
        with patch(_MCP_TARGET, return_value=result_without_structured):
            result = McpSearchBackend().search("q")
        assert result.answer == "plain text answer"
        assert result.sources == []

    def test_given_transport_failure_when_searched_then_raises_call_error(self):
        """AC5: off-network surfaces as an explicit error, not an empty result."""
        with (
            patch(_MCP_TARGET, side_effect=McpTransportError("MCP server unreachable at ...")),
            pytest.raises(WebSearchCallError, match="unreachable"),
        ):
            McpSearchBackend().search("q")

    def test_given_model_argument_when_searched_then_raises_model_not_supported(self):
        """The server's input schema is {query} only — never silently ignore a model."""
        with (
            patch(_MCP_TARGET) as mock_call,
            pytest.raises(ModelNotSupportedError, match="claude-haiku-4-5"),
        ):
            McpSearchBackend().search("q", model="claude-haiku-4-5")
        mock_call.assert_not_called()

    def test_given_backend_when_inspected_then_declares_no_model_support(self):
        assert McpSearchBackend().accepts_model is False

    def test_given_backend_when_availability_checked_then_true_without_network_call(self):
        with patch(_MCP_TARGET) as mock_call:
            assert McpSearchBackend().available() is True
        mock_call.assert_not_called()


# ---------------------------------------------------------------------------
# FoundrySearchBackend — parity with the pre-TASK-0 path
# ---------------------------------------------------------------------------


class TestFoundrySearchBackend:
    def test_given_key_and_url_when_availability_checked_then_true(self, monkeypatch):
        _with_foundry(monkeypatch)
        assert FoundrySearchBackend().available() is True

    def test_given_missing_url_when_availability_checked_then_false(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", "fk")
        assert FoundrySearchBackend().available() is False

    def test_given_missing_key_when_availability_checked_then_false(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://gw.example")
        assert FoundrySearchBackend().available() is False

    def test_given_legacy_key_var_when_availability_checked_then_true(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY", "legacy")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://gw.example")
        assert FoundrySearchBackend().available() is True

    def test_given_search_when_called_then_uses_server_side_web_search_tool(self):
        messages = _messages_backend()
        FoundrySearchBackend(messages).search("q", model="claude-haiku-4-5")
        tools = messages.create.call_args.kwargs["tools"]
        assert any(t.get("type") == "web_search_20250305" for t in tools)

    def test_given_no_model_when_searched_then_defaults_to_haiku(self):
        messages = _messages_backend()
        FoundrySearchBackend(messages).search("q")
        assert "haiku" in messages.create.call_args.kwargs["model"]

    def test_given_text_response_when_searched_then_answer_is_that_text(self):
        messages = _messages_backend("ACME Corp founded 1999 (acme.com)")
        result = FoundrySearchBackend(messages).search("when was ACME founded")
        assert "ACME Corp founded 1999" in result.answer

    def test_given_model_no_backend_serves_with_web_search_when_searched_then_fails_fast(self):
        """opus-4-8 is vertex-only; vertex has no web_search → refuse before the call."""
        messages = _messages_backend()
        with pytest.raises(WebSearchCallError, match="claude-opus-4-8"):
            FoundrySearchBackend(messages).search("q", model="claude-opus-4-8")
        messages.create.assert_not_called()

    def test_given_provider_exception_when_searched_then_raises_call_error(self):
        messages = MagicMock()
        messages.create.side_effect = RuntimeError("gateway 500")
        with pytest.raises(WebSearchCallError, match="gateway 500"):
            FoundrySearchBackend(messages).search("q")

    def test_given_injected_backend_when_availability_checked_then_true(self):
        assert FoundrySearchBackend(_messages_backend()).available() is True

    def test_given_backend_when_inspected_then_declares_model_support(self):
        assert FoundrySearchBackend().accepts_model is True


# ---------------------------------------------------------------------------
# SearchResult rendering
# ---------------------------------------------------------------------------


class TestSearchResultAsText:
    def test_given_sources_when_rendered_then_urls_are_extractable_lines(self):
        """The ledger population path scans the text for URLs (TASK-0 T-04)."""
        text = SearchResult(answer="Summary.", sources=["https://a.example"]).as_text()
        assert "https://a.example" in text
        assert text.startswith("Summary.")

    def test_given_no_sources_when_rendered_then_answer_unchanged(self):
        assert SearchResult(answer="Summary with inline https://a.example").as_text() == (
            "Summary with inline https://a.example"
        )


@pytest.fixture(autouse=True)
def _configured_billing_policy(configured_machine_profiles):
    """Tests select a billing policy explicitly rather than relying on host names."""
