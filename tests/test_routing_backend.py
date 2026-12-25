"""Tests for RoutingBackend and registry-driven make_backend (TASK-0 T-05 / D1+D3).

RoutingBackend dispatches each call to Vertex or Foundry based on the model and
required capabilities, failing fast (D3a) when no backend serves the pair. These
tests pin:
  - server-side vs client-side web_search tool detection,
  - per-call routing (vertex for opus-4-8, foundry for server web_search),
  - fail-fast on opus-4-8 + server web_search,
  - make_backend returns RoutingBackend only when BOTH backends are configured.
"""

from unittest.mock import MagicMock, patch

import pytest

from aido.model_registry import BackendModelMismatchError
from aido.research.backends import (
    BackendConfig,
    RoutingBackend,
    _has_web_search_tool,
    _VertexBackend,
    make_backend,
)

_SERVER_WEB_SEARCH = {"type": "web_search_20250305", "name": "web_search"}
_CLIENT_WEB_SEARCH = {"name": "web_search", "input_schema": {"type": "object", "properties": {}}}
_WEB_FETCH = {"name": "web_fetch", "input_schema": {"type": "object", "properties": {}}}


class TestHasWebSearchTool:
    def test_detects_server_side_tool_by_type(self):
        assert _has_web_search_tool([_SERVER_WEB_SEARCH]) is True

    def test_ignores_client_side_tool_with_same_name(self):
        """The decoupled client tool is named web_search but has no server type —
        it must NOT be treated as requiring a web_search-capable backend."""
        assert _has_web_search_tool([_CLIENT_WEB_SEARCH]) is False

    def test_ignores_web_fetch(self):
        assert _has_web_search_tool([_WEB_FETCH]) is False

    def test_none_and_empty(self):
        assert _has_web_search_tool(None) is False
        assert _has_web_search_tool([]) is False

    def test_mixed_tools_with_server_search(self):
        assert _has_web_search_tool([_WEB_FETCH, _SERVER_WEB_SEARCH]) is True


def _routing_backend_with_mocks():
    """Build a RoutingBackend whose vertex/foundry instances are MagicMocks."""
    rb = RoutingBackend()
    rb._vertex = MagicMock(name="vertex")
    rb._foundry = MagicMock(name="foundry")
    return rb


class TestRoutingBackendPick:
    def test_opus_4_8_no_tools_routes_to_vertex(self):
        rb = _routing_backend_with_mocks()
        backend, name = rb._pick_backend("claude-opus-4-8", None)
        assert name == "vertex"
        assert backend is rb._vertex

    def test_opus_4_8_with_client_web_search_routes_to_vertex(self):
        """Decoupled mode: client tool must not force foundry — opus-4-8 stays on vertex."""
        rb = _routing_backend_with_mocks()
        _backend, name = rb._pick_backend("claude-opus-4-8", [_CLIENT_WEB_SEARCH, _WEB_FETCH])
        assert name == "vertex"

    def test_opus_4_8_with_server_web_search_raises(self):
        rb = _routing_backend_with_mocks()
        with pytest.raises(BackendModelMismatchError):
            rb._pick_backend("claude-opus-4-8", [_SERVER_WEB_SEARCH])

    def test_sonnet_with_server_web_search_routes_to_foundry(self):
        rb = _routing_backend_with_mocks()
        backend, name = rb._pick_backend("claude-sonnet-4-6", [_SERVER_WEB_SEARCH])
        assert name == "foundry"
        assert backend is rb._foundry

    def test_sonnet_no_tools_prefers_vertex(self):
        rb = _routing_backend_with_mocks()
        _, name = rb._pick_backend("claude-sonnet-4-6", None)
        assert name == "vertex"

    def test_haiku_routes_to_foundry(self):
        rb = _routing_backend_with_mocks()
        _, name = rb._pick_backend("claude-haiku-4-5-20251001", None)
        assert name == "foundry"


class TestRoutingBackendCreate:
    def test_create_dispatches_to_vertex_for_opus_4_8(self):
        rb = _routing_backend_with_mocks()
        rb._vertex.create.return_value = "vertex-resp"
        out = rb.create(
            model="claude-opus-4-8",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=10,
        )
        assert out == "vertex-resp"
        rb._vertex.create.assert_called_once()
        rb._foundry.create.assert_not_called()

    def test_create_dispatches_to_foundry_for_server_web_search(self):
        rb = _routing_backend_with_mocks()
        rb._foundry.create.return_value = "foundry-resp"
        out = rb.create(
            model="claude-sonnet-4-6",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=10,
            tools=[_SERVER_WEB_SEARCH],
        )
        assert out == "foundry-resp"
        rb._foundry.create.assert_called_once()

    def test_parse_routes_on_model_only(self):
        rb = _routing_backend_with_mocks()
        rb._vertex.parse.return_value = "parsed"
        out = rb.parse(
            model="claude-opus-4-8",
            messages=[{"role": "user", "content": "hi"}],
            response_format=dict,
        )
        assert out == "parsed"
        rb._vertex.parse.assert_called_once()

    def test_create_passes_model_through_to_selected_backend(self):
        # TASK-0: RoutingBackend no longer translates model names — it passes
        # the model id through unchanged; the selected backend translates to its
        # own deployment name at its boundary (_APIBackend._deployment_model). This
        # pins that pass-through contract (the foundry mock here does not translate).
        rb = _routing_backend_with_mocks()
        rb._foundry.create.return_value = "foundry-resp"
        rb.create(
            model="claude-haiku-4-5-20251001",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=10,
        )
        rb._foundry.create.assert_called_once()
        assert rb._foundry.create.call_args.kwargs["model"] == "claude-haiku-4-5-20251001"

    def test_parse_passes_model_through_to_selected_backend(self):
        rb = _routing_backend_with_mocks()
        rb._foundry.parse.return_value = "parsed"
        rb.parse(
            model="claude-haiku-4-5-20251001",
            messages=[{"role": "user", "content": "hi"}],
            response_format=dict,
        )
        rb._foundry.parse.assert_called_once()
        assert rb._foundry.parse.call_args.kwargs["model"] == "claude-haiku-4-5-20251001"


class TestRoutingBackendCapabilities:
    def test_supports_web_search_true_when_foundry_env(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", "fk")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://gw.example")
        assert RoutingBackend().supports_web_search is True

    def test_supports_web_search_false_without_foundry_env(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY_1", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_BASE_URL", raising=False)
        assert RoutingBackend().supports_web_search is False


class TestMakeBackendRouting:
    """make_backend returns RoutingBackend only when BOTH Vertex and Foundry are
    fully configured; otherwise the single-backend paths are preserved."""

    def _clean_env(self, monkeypatch):
        for var in (
            "AIDO_CLAUDE_BACKEND",
            "ANTHROPIC_FOUNDRY_API_KEY_1",
            "ANTHROPIC_FOUNDRY_API_KEY",
            "ANTHROPIC_FOUNDRY_BASE_URL",
            "ANTHROPIC_VERTEX_PROJECT_ID",
            "ANTHROPIC_API_KEY",
        ):
            monkeypatch.delenv(var, raising=False)

    def test_both_configured_auto_returns_routing_backend(self, monkeypatch):
        self._clean_env(monkeypatch)
        monkeypatch.setenv("ANTHROPIC_VERTEX_PROJECT_ID", "proj")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", "fk")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://gw.example")
        backend = make_backend(BackendConfig(backend="auto"))
        assert isinstance(backend, RoutingBackend)

    def test_both_configured_api_returns_routing_backend(self, monkeypatch):
        self._clean_env(monkeypatch)
        monkeypatch.setenv("ANTHROPIC_VERTEX_PROJECT_ID", "proj")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", "fk")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://gw.example")
        backend = make_backend(BackendConfig(backend="api"))
        assert isinstance(backend, RoutingBackend)

    def test_vertex_only_returns_vertex_backend(self, monkeypatch):
        self._clean_env(monkeypatch)
        monkeypatch.setenv("ANTHROPIC_VERTEX_PROJECT_ID", "proj")
        monkeypatch.setenv("CLAUDE_CODE_USE_VERTEX", "1")
        monkeypatch.setenv("AIDO_MACHINE_ID", "subscription-1.example.test")
        with patch("anthropic.AnthropicVertex", return_value=MagicMock()):
            backend = make_backend(BackendConfig(backend="auto"))
        assert isinstance(backend, _VertexBackend)

    def test_foundry_key_without_url_is_not_both_configured(self, monkeypatch):
        """Missing base_url means Foundry is not fully configured → no router."""
        self._clean_env(monkeypatch)
        monkeypatch.setenv("ANTHROPIC_VERTEX_PROJECT_ID", "proj")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", "fk")
        monkeypatch.setenv("CLAUDE_CODE_USE_VERTEX", "1")
        monkeypatch.setenv("AIDO_MACHINE_ID", "subscription-1.example.test")
        with patch("anthropic.AnthropicVertex", return_value=MagicMock()):
            backend = make_backend(BackendConfig(backend="auto"))
        assert isinstance(backend, _VertexBackend)
        assert not isinstance(backend, RoutingBackend)

    def test_explicit_vertex_override_bypasses_router(self, monkeypatch):
        self._clean_env(monkeypatch)
        monkeypatch.setenv("ANTHROPIC_VERTEX_PROJECT_ID", "proj")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", "fk")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://gw.example")
        monkeypatch.setenv("CLAUDE_CODE_USE_VERTEX", "1")
        monkeypatch.setenv("AIDO_MACHINE_ID", "metered-1.example.test")
        with patch("anthropic.AnthropicVertex", return_value=MagicMock()):
            backend = make_backend(BackendConfig(backend="vertex"))
        assert isinstance(backend, _VertexBackend)
        assert not isinstance(backend, RoutingBackend)


@pytest.fixture(autouse=True)
def _configured_billing_policy(configured_machine_profiles):
    """Tests select a billing policy explicitly rather than relying on host names."""
