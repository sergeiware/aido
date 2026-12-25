"""Tests for researcher_node decoupled web search (TASK-0 T-03 / D2a).

Pins the three web-search modes and the client-side web_search tool execution:
  - native:    default backend can run server-side web_search for the model.
  - decoupled: reasoning model can't, but Foundry is configured → client tool +
               Foundry sub-call.
  - none:      no web search available.
"""

from unittest.mock import MagicMock, patch

import pytest

from aido.nodes.researcher import (
    WEB_SEARCH_CLIENT_TOOL,
    _handle_tool_calls,
    _web_search_mode,
)


def _block(btype, **kw):
    b = MagicMock()
    b.type = btype
    for k, v in kw.items():
        setattr(b, k, v)
    return b


def _response(blocks):
    r = MagicMock()
    r.content = blocks
    return r


class TestWebSearchMode:
    def test_native_when_backend_supports_and_model_served(self):
        """sonnet is served by foundry (web_search-capable); a web_search-capable
        backend → native."""
        backend = MagicMock()
        backend.supports_web_search = True
        assert _web_search_mode(backend, "claude-sonnet-4-6") == "native"

    def test_decoupled_when_backend_supports_but_model_is_vertex_only(self, monkeypatch):
        """RoutingBackend reports web_search support, but opus-4-8 can't use the
        server tool (vertex-only) → decoupled (Foundry executes searches)."""
        monkeypatch.setattr("aido.nodes.researcher.web_search_available", lambda: True)
        backend = MagicMock()
        backend.supports_web_search = True
        assert _web_search_mode(backend, "claude-opus-4-8") == "decoupled"

    def test_decoupled_when_backend_lacks_web_search_but_foundry_configured(self, monkeypatch):
        monkeypatch.setattr("aido.nodes.researcher.web_search_available", lambda: True)
        backend = MagicMock()
        backend.supports_web_search = False
        assert _web_search_mode(backend, "claude-opus-4-8") == "decoupled"

    def test_none_when_no_web_search_and_no_foundry(self, monkeypatch):
        monkeypatch.setattr("aido.nodes.researcher.web_search_available", lambda: False)
        backend = MagicMock()
        backend.supports_web_search = False
        assert _web_search_mode(backend, "claude-opus-4-8") == "none"

    def test_opus_4_8_vertex_only_no_foundry_is_none(self, monkeypatch):
        monkeypatch.setattr("aido.nodes.researcher.web_search_available", lambda: False)
        backend = MagicMock()
        backend.supports_web_search = True  # e.g. some ws-capable backend, but not for this model
        assert _web_search_mode(backend, "claude-opus-4-8") == "none"


class TestHandleToolCalls:
    def test_client_web_search_block_executes_via_foundry(self):
        block = _block("tool_use", name="web_search", id="t1", input={"query": "ACME founding"})
        with patch(
            "aido.nodes.researcher.execute_web_search", return_value="search summary"
        ) as mock_exec:
            results = _handle_tool_calls(_response([block]), {}, "claude-haiku-4-5")
        mock_exec.assert_called_once_with("ACME founding", model="claude-haiku-4-5")
        assert results == [
            {"type": "tool_result", "tool_use_id": "t1", "content": "search summary"}
        ]

    def test_web_fetch_block_still_handled(self):
        block = _block("tool_use", name="web_fetch", id="t2", input={"url": "https://x.com"})
        # TASK-0: _handle_tool_calls now always uses _fetch_url_capture (the record
        # feeds the per-call retrieval_tool_call log line), even when captures is None.
        record = {
            "url": "https://x.com",
            "title": "X",
            "char_count": 9,
            "extractor_name": "trafilatura",
            "text": "page text",
            "extraction_ok": True,
            "failure_reason": "",
        }
        with patch(
            "aido.nodes.researcher._fetch_url_capture", return_value=("page text", record)
        ) as mock_fetch:
            results = _handle_tool_calls(_response([block]), {})
        mock_fetch.assert_called_once()
        assert results[0]["content"] == "page text"
        assert results[0]["tool_use_id"] == "t2"

    def test_server_tool_use_block_is_skipped(self):
        """Native-mode server-side web_search comes back as server_tool_use and
        must not be handled here."""
        block = _block("server_tool_use", name="web_search", id="t3", input={"query": "x"})
        with patch("aido.nodes.researcher.execute_web_search") as mock_exec:
            results = _handle_tool_calls(_response([block]), {}, "claude-haiku-4-5")
        mock_exec.assert_not_called()
        assert results == []

    def test_text_block_ignored(self):
        block = _block("text", text="just thinking out loud")
        results = _handle_tool_calls(_response([block]), {})
        assert results == []


class TestClientToolWiring:
    def test_client_tool_reexported_from_researcher(self):
        # researcher_node builds decoupled tools=[WEB_SEARCH_CLIENT_TOOL, _WEB_FETCH_TOOL]
        assert WEB_SEARCH_CLIENT_TOOL["name"] == "web_search"
        assert "type" not in WEB_SEARCH_CLIENT_TOOL


class TestResearcherNodeDecoupledIntegration:
    """End-to-end: researcher_node in decoupled mode must (1) offer the client-side
    web_search tool, (2) execute web_search calls via the Foundry sub-call, and
    (3) keep reasoning on the vertex-only model (opus-4-8) without raising."""

    def _state(self):
        return {
            "smoke_mode": False,
            "claude_search_prompt": "Research the founding of ACME Corp.",
            "research_config": {
                "researcher": {
                    "max_rounds": 5,
                    "effort": "high",
                    "model": ["claude-opus-4-8"],
                    # These tests control whether the model uses a retrieval tool.
                    # A text-only response is valid for the web-search-mode wiring
                    # assertions below, so it must not enter the separate
                    # silent-no-retrieval fallback flow.
                    "require_retrieval": False,
                },
                "backend": {"backend": "auto"},
            },
        }

    def test_decoupled_loop_executes_web_search_and_compiles(self, monkeypatch):
        # opus-4-8 is vertex-only; a web_search-capable default backend + Foundry
        # configured → decoupled mode via the Foundry search backend, which has a
        # model parameter (so web_search_model is resolved and passed).
        monkeypatch.setenv("AIDO_MACHINE_ID", "metered-1.example.test")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", "fk")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://gw.example/anthropic")

        backend = MagicMock()
        backend.supports_web_search = True
        backend.supports_thinking = True

        # Round 0: model calls the client-side web_search tool.
        tool_resp = _response(
            [
                _block(
                    "tool_use",
                    name="web_search",
                    id="ws1",
                    input={"query": "ACME Corp founding year"},
                )
            ]
        )
        tool_resp.stop_reason = "tool_use"
        # Round 1: model emits the final draft and ends.
        final_text = "ACME Corp was founded in 1999 in Palo Alto. " * 60  # > 1500 chars
        final_resp = _response([_block("text", text=final_text)])
        final_resp.stop_reason = "end_turn"
        backend.create.side_effect = [tool_resp, final_resp]

        with (
            patch("aido.nodes.researcher.make_backend", return_value=backend),
            patch(
                "aido.nodes.researcher.execute_web_search",
                return_value="SEARCH: ACME founded 1999 (acme.com)",
            ) as mock_search,
        ):
            from aido.nodes.researcher import researcher_node

            result = researcher_node(self._state())

        # (1) the FIRST create() offered the client-side web_search tool (no server type)
        first_tools = backend.create.call_args_list[0].kwargs["tools"]
        tool_names = [t.get("name") for t in first_tools]
        assert "web_search" in tool_names
        assert all(t.get("type") != "web_search_20250305" for t in first_tools)
        # (2) the web_search tool call was executed via the Foundry sub-call (haiku)
        mock_search.assert_called_once()
        assert mock_search.call_args.args[0] == "ACME Corp founding year"
        assert "haiku" in mock_search.call_args.kwargs["model"]
        # (3) reasoning ran on the vertex-only model without raising; draft compiled
        assert backend.create.call_args_list[0].kwargs["model"] == "claude-opus-4-8"
        assert "ACME Corp was founded in 1999" in result["researcher_draft"]

    @pytest.mark.usefixtures("mcp_search_url")
    def test_decoupled_via_mcp_passes_no_search_model(self, monkeypatch):
        """TASK-0: on a metered API profile machine with no Foundry credentials, the search
        backend is the MCP server, whose input schema is {query} only. A
        configured `web_search_model` must NOT be passed — that would raise, so the
        researcher must resolve it to None instead of silently sending one."""
        monkeypatch.setenv("AIDO_MACHINE_ID", "metered-4.example.test")
        for var in (
            "ANTHROPIC_FOUNDRY_API_KEY_1",
            "ANTHROPIC_FOUNDRY_API_KEY",
            "ANTHROPIC_FOUNDRY_BASE_URL",
        ):
            monkeypatch.delenv(var, raising=False)

        backend = MagicMock()
        backend.supports_web_search = False
        backend.supports_thinking = True

        tool_resp = _response(
            [_block("tool_use", name="web_search", id="ws1", input={"query": "opus 5 release"})]
        )
        tool_resp.stop_reason = "tool_use"
        final_text = "Opus 5 shipped on 2026-07-24. " * 60
        final_resp = _response([_block("text", text=final_text)])
        final_resp.stop_reason = "end_turn"
        backend.create.side_effect = [tool_resp, final_resp]

        state = self._state()
        state["research_config"]["researcher"]["web_search_model"] = "haiku"

        with (
            patch("aido.nodes.researcher.make_backend", return_value=backend),
            patch(
                "aido.nodes.researcher.execute_web_search",
                return_value="Opus 5 shipped 2026-07-24\n\nSources:\n- https://anthropic.com/x",
            ) as mock_search,
        ):
            from aido.nodes.researcher import researcher_node

            result = researcher_node(state)

        first_tools = backend.create.call_args_list[0].kwargs["tools"]
        assert "web_search" in [t.get("name") for t in first_tools]
        assert all(t.get("type") != "web_search_20250305" for t in first_tools)
        mock_search.assert_called_once()
        assert mock_search.call_args.kwargs["model"] is None
        assert "Opus 5 shipped" in result["researcher_draft"]

    def test_none_mode_offers_only_web_fetch(self, monkeypatch):
        monkeypatch.setattr("aido.nodes.researcher.web_search_available", lambda: False)
        backend = MagicMock()
        backend.supports_web_search = False
        backend.supports_thinking = True
        final_text = "Synthesis from training data only. " * 60
        final_resp = _response([_block("text", text=final_text)])
        final_resp.stop_reason = "end_turn"
        backend.create.side_effect = [final_resp]

        with (
            patch("aido.nodes.researcher.make_backend", return_value=backend),
            patch("aido.nodes.researcher._research_via_cc_agent") as mock_cc_agent,
        ):
            from aido.nodes.researcher import researcher_node

            result = researcher_node(self._state())

        tools = backend.create.call_args_list[0].kwargs["tools"]
        names = [t.get("name") for t in tools]
        assert names == ["web_fetch"]
        assert "Synthesis from training data only" in result["researcher_draft"]
        mock_cc_agent.assert_not_called()


@pytest.fixture(autouse=True)
def _configured_billing_policy(configured_machine_profiles):
    """Tests select a billing policy explicitly rather than relying on host names."""
