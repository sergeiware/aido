"""Tests for the MCP streamable-HTTP web-search client.

Mocks at the transport boundary (``httpx.post``) — the client's whole job is turning
an SSE-framed JSON-RPC response into a result object, or a loud error.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import httpx
import pytest

from aido.mcp_web_search import (
    McpToolError,
    McpTransportError,
    call_mcp_tool,
    list_mcp_tools,
    result_text,
)

_URL = "https://mcp.example.com/mcp"

# Verbatim shape of a real 2026-08-04 response, trimmed.
_LIVE_SEARCH_PAYLOAD = {
    "Summary": "Claude Opus 5 was released on July 24, 2026.",
    "Sources": ["https://www.anthropic.com/news/claude-opus-5"],
}


def _sse_response(message: dict, status: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status
    resp.text = f"event: message\ndata: {json.dumps(message)}\n\n"
    resp.raise_for_status = MagicMock()
    return resp


def _raw_response(text: str, status: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status
    resp.text = text
    resp.raise_for_status = MagicMock()
    return resp


def _tool_result(payload: dict, *, is_error: bool = False) -> dict:
    return {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {
            "content": [{"type": "text", "text": json.dumps(payload)}],
            "structuredContent": payload,
            "isError": is_error,
        },
    }


class TestCallMcpTool:
    def test_given_sse_framed_result_when_called_then_returns_result_object(self):
        with patch("httpx.post", return_value=_sse_response(_tool_result(_LIVE_SEARCH_PAYLOAD))):
            result = call_mcp_tool(_URL, "web_search", {"query": "q"})
        assert result["structuredContent"] == _LIVE_SEARCH_PAYLOAD

    def test_given_plain_json_body_when_called_then_still_parsed(self):
        """The server frames as SSE today; a plain application/json body must also work."""
        body = json.dumps(_tool_result(_LIVE_SEARCH_PAYLOAD))
        with patch("httpx.post", return_value=_raw_response(body)):
            result = call_mcp_tool(_URL, "web_search", {"query": "q"})
        assert result["structuredContent"]["Summary"].startswith("Claude Opus 5")

    def test_given_call_when_posted_then_sends_jsonrpc_tools_call_with_sse_accept(self):
        with patch(
            "httpx.post", return_value=_sse_response(_tool_result(_LIVE_SEARCH_PAYLOAD))
        ) as mock_post:
            call_mcp_tool(_URL, "web_search", {"query": "langgraph"}, timeout=12.0)
        kwargs = mock_post.call_args.kwargs
        assert mock_post.call_args.args[0] == _URL
        assert kwargs["json"] == {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "web_search", "arguments": {"query": "langgraph"}},
        }
        assert kwargs["headers"]["Accept"] == "application/json, text/event-stream"
        assert kwargs["timeout"] == 12.0

    def test_given_no_auth_configured_when_called_then_sends_no_auth_header(self):
        """The server authorizes by network position only — a token would be noise."""
        with patch(
            "httpx.post", return_value=_sse_response(_tool_result(_LIVE_SEARCH_PAYLOAD))
        ) as mock_post:
            call_mcp_tool(_URL, "web_search", {"query": "q"})
        headers = mock_post.call_args.kwargs["headers"]
        assert not any(h.lower() in ("authorization", "x-api-key") for h in headers)

    def test_given_network_failure_when_called_then_raises_transport_error(self):
        """Off-network is the expected failure mode and must be loud."""
        with (
            patch("httpx.post", side_effect=httpx.ConnectError("no route to host")),
            pytest.raises(McpTransportError, match="unreachable"),
        ):
            call_mcp_tool(_URL, "web_search", {"query": "q"})

    def test_given_http_503_when_called_then_raises_transport_error(self):
        resp = _raw_response("Service Unavailable", status=503)
        resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            "503", request=MagicMock(), response=resp
        )
        with (
            patch("httpx.post", return_value=resp),
            pytest.raises(McpTransportError, match="unreachable"),
        ):
            call_mcp_tool(_URL, "web_search", {"query": "q"})

    def test_given_html_proxy_page_when_called_then_raises_transport_error(self):
        """A captive proxy answering 200 with HTML must not read as a result."""
        with (
            patch("httpx.post", return_value=_raw_response("<html>blocked</html>")),
            pytest.raises(McpTransportError, match="not JSON"),
        ):
            call_mcp_tool(_URL, "web_search", {"query": "q"})

    def test_given_empty_body_when_called_then_raises_transport_error(self):
        with (
            patch("httpx.post", return_value=_raw_response("")),
            pytest.raises(McpTransportError, match="empty response"),
        ):
            call_mcp_tool(_URL, "web_search", {"query": "q"})

    def test_given_response_without_result_when_called_then_raises_transport_error(self):
        with (
            patch("httpx.post", return_value=_sse_response({"jsonrpc": "2.0", "id": 1})),
            pytest.raises(McpTransportError, match="no result object"),
        ):
            call_mcp_tool(_URL, "web_search", {"query": "q"})

    def test_given_jsonrpc_error_when_called_then_raises_tool_error(self):
        message = {
            "jsonrpc": "2.0",
            "id": 1,
            "error": {"code": -32602, "message": "Invalid params"},
        }
        with (
            patch("httpx.post", return_value=_sse_response(message)),
            pytest.raises(McpToolError, match="Invalid params"),
        ):
            call_mcp_tool(_URL, "web_search", {"query": "q"})

    def test_given_is_error_result_when_called_then_raises_tool_error_with_text(self):
        """Verbatim live shape for an unknown tool: 200, isError=true, text body."""
        message = {
            "jsonrpc": "2.0",
            "id": 1,
            "result": {
                "content": [{"type": "text", "text": "Unknown tool: nope"}],
                "isError": True,
            },
        }
        with (
            patch("httpx.post", return_value=_sse_response(message)),
            pytest.raises(McpToolError, match="Unknown tool: nope"),
        ):
            call_mcp_tool(_URL, "nope", {})

    def test_given_multiple_sse_frames_when_called_then_uses_last(self):
        first = json.dumps({"jsonrpc": "2.0", "id": 0, "result": {"content": []}})
        last = json.dumps(_tool_result(_LIVE_SEARCH_PAYLOAD))
        body = f"event: message\ndata: {first}\n\nevent: message\ndata: {last}\n\n"
        with patch("httpx.post", return_value=_raw_response(body)):
            result = call_mcp_tool(_URL, "web_search", {"query": "q"})
        assert result["structuredContent"] == _LIVE_SEARCH_PAYLOAD


class TestListMcpTools:
    def test_given_tools_result_when_listed_then_returns_descriptors(self):
        message = {
            "jsonrpc": "2.0",
            "id": 1,
            "result": {"tools": [{"name": "web_search"}, {"name": "get_url_summary"}]},
        }
        with patch("httpx.post", return_value=_sse_response(message)) as mock_post:
            tools = list_mcp_tools(_URL)
        assert [t["name"] for t in tools] == ["web_search", "get_url_summary"]
        assert mock_post.call_args.kwargs["json"]["method"] == "tools/list"

    def test_given_result_without_tools_when_listed_then_raises_transport_error(self):
        with (
            patch(
                "httpx.post", return_value=_sse_response({"jsonrpc": "2.0", "id": 1, "result": {}})
            ),
            pytest.raises(McpTransportError, match="no tools list"),
        ):
            list_mcp_tools(_URL)

    def test_given_network_failure_when_listed_then_raises_transport_error(self):
        with (
            patch("httpx.post", side_effect=httpx.ConnectError("no route")),
            pytest.raises(McpTransportError, match="unreachable"),
        ):
            list_mcp_tools(_URL)


class TestResultText:
    def test_given_text_blocks_when_extracted_then_joined(self):
        result = {"content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}
        assert result_text(result) == "a\nb"

    def test_given_non_text_blocks_when_extracted_then_skipped(self):
        result = {"content": [{"type": "image", "data": "..."}, {"type": "text", "text": "keep"}]}
        assert result_text(result) == "keep"

    def test_given_no_content_when_extracted_then_empty_string(self):
        assert result_text({}) == ""
