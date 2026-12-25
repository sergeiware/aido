"""Client for a stateless MCP web-search endpoint over streamable HTTP.

The endpoint accepts JSON-RPC POST requests for ``tools/list`` and ``tools/call``
without authentication or session initialization. Responses can be JSON or SSE.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import structlog

log = structlog.get_logger("aido.mcp_web_search")

_HEADERS = {
    "Content-Type": "application/json",
    "Accept": "application/json, text/event-stream",
}

_SSE_DATA_PREFIX = "data:"


class McpError(Exception):
    """Base class for MCP client failures."""


class McpTransportError(McpError):
    """The server could not be reached, or answered with something un-parseable.

    Off-network / server-down / proxy-interception all land here.
    """


class McpToolError(McpError):
    """The server was reached but the tool call itself failed."""


def call_mcp_tool(
    url: str,
    tool: str,
    arguments: dict[str, Any],
    *,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Call one MCP tool over streamable HTTP and return its ``result`` object.

    Raises:
        McpTransportError: the endpoint was unreachable or its response was not a
            parseable JSON-RPC message.
        McpToolError: the endpoint returned a JSON-RPC ``error``, or a result
            flagged ``isError``.
    """
    log.debug("mcp_tool_call", url=url, tool=tool)
    result = _request(
        url,
        "tools/call",
        {"name": tool, "arguments": arguments},
        timeout=timeout,
        what=f"tool {tool!r}",
    )
    if result.get("isError"):
        raise McpToolError(f"MCP tool {tool!r} failed: {result_text(result) or result!r}")
    return result


def list_mcp_tools(url: str, *, timeout: float = 60.0) -> list[dict[str, Any]]:
    """Return the server's advertised tool descriptors (name, description, schemas)."""
    result = _request(url, "tools/list", {}, timeout=timeout, what="tools/list")
    tools = result.get("tools")
    if not isinstance(tools, list):
        raise McpTransportError(f"MCP tools/list from {url} has no tools list: {result!r}")
    return tools


def _request(
    url: str,
    method: str,
    params: dict[str, Any],
    *,
    timeout: float,
    what: str,
) -> dict[str, Any]:
    """POST one JSON-RPC request and return its ``result`` object."""
    request = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    try:
        response = httpx.post(url, json=request, headers=_HEADERS, timeout=timeout)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise McpTransportError(f"MCP server unreachable at {url}: {exc}") from exc

    message = _parse_jsonrpc_message(response.text, url)

    error = message.get("error")
    if error is not None:
        raise McpToolError(f"MCP {what} returned an error: {error}")

    result = message.get("result")
    if not isinstance(result, dict):
        raise McpTransportError(f"MCP response from {url} has no result object: {message!r}")
    return result


def result_text(result: dict[str, Any]) -> str:
    """Concatenate the text blocks of an MCP tool result's ``content`` list."""
    blocks = result.get("content")
    if not isinstance(blocks, list):
        return ""
    parts = [
        block.get("text", "")
        for block in blocks
        if isinstance(block, dict) and block.get("type") == "text"
    ]
    return "\n".join(part for part in parts if part)


def _parse_jsonrpc_message(body: str, url: str) -> dict[str, Any]:
    """Extract the JSON-RPC message from an SSE-framed or plain-JSON response body."""
    frames = [
        line[len(_SSE_DATA_PREFIX) :].strip()
        for line in body.splitlines()
        if line.startswith(_SSE_DATA_PREFIX)
    ]
    raw = frames[-1] if frames else body.strip()
    if not raw:
        raise McpTransportError(f"MCP server at {url} returned an empty response body")
    try:
        message = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise McpTransportError(f"MCP response from {url} is not JSON: {raw[:200]!r}") from exc
    if not isinstance(message, dict):
        raise McpTransportError(f"MCP response from {url} is not a JSON object: {raw[:200]!r}")
    return message
