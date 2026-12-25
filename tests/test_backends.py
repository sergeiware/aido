"""Tests for MessagesBackend ABC and factory (TASK-0 T-02)."""

import os
from unittest.mock import MagicMock, patch

import pytest

from aido.aido_config import METERED_PROFILE
from aido.auth import resolve_auth
from aido.families import Family
from aido.research.backends import (
    BackendConfig,
    CLIBridgeBackend,
    DisabledBackend,
    DisabledError,
    FallbackBackend,
    UnsupportedOperationError,
    _APIBackend,
    _VertexBackend,
    make_backend,
    resolve_claude_model,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mock_anthropic_message(text="response text", thinking_text=None):
    """Build a minimal mock anthropic Message."""
    msg = MagicMock()
    content_blocks = [MagicMock(type="text", text=text)]
    if thinking_text:
        block = MagicMock()
        block.type = "thinking"
        block.thinking = thinking_text
        content_blocks.append(block)
    msg.content = content_blocks
    msg.usage = MagicMock(
        input_tokens=100,
        output_tokens=50,
        cache_read_input_tokens=10,
        cache_creation_input_tokens=0,
    )
    return msg


def _test_grant(secret: str = "sk-test"):
    """Mint a provider grant without exposing a raw-key constructor to tests."""
    with patch.dict(
        os.environ,
        {
            "CLAUDE_CODE_USE_FOUNDRY": "1",
            "ANTHROPIC_FOUNDRY_API_KEY_1": secret,
        },
    ):
        return resolve_auth(
            Family.CLAUDE, model="sonnet", endpoint="messages", profile=METERED_PROFILE
        )


def _make_api_backend():
    """Build an _APIBackend with a mocked client."""
    with patch("anthropic.Anthropic") as mock_cls:
        mock_client = MagicMock()
        mock_cls.return_value = mock_client
        backend = _APIBackend(_test_grant())
        backend._client = mock_client
        return backend, mock_client


# ---------------------------------------------------------------------------
# _APIBackend capability properties
# ---------------------------------------------------------------------------


class TestAPIBackendCapabilities:
    def test_supports_thinking(self):
        backend, _ = _make_api_backend()
        assert backend.supports_thinking is True

    def test_supports_batch(self):
        backend, _ = _make_api_backend()
        assert backend.supports_batch is True

    def test_supports_web_search_direct(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_BASE_URL", raising=False)
        backend, _ = _make_api_backend()
        assert backend.supports_web_search is True

    def test_supports_web_search_on_authorized_gateway(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://gateway.example.com")
        with patch("anthropic.Anthropic"):
            backend = _APIBackend(_test_grant())
        assert backend.supports_web_search is True


# ---------------------------------------------------------------------------
# _APIBackend.create() — prompt caching + token tracking
# ---------------------------------------------------------------------------


class TestAPIBackendCreate:
    def test_create_calls_messages_create(self):
        backend, mock_client = _make_api_backend()
        mock_client.messages.create.return_value = _mock_anthropic_message()

        backend.create(
            model="claude-sonnet-4-6",
            messages=[{"role": "user", "content": "Hello"}],
            system="You are a helpful assistant.",
            max_tokens=256,
        )

        assert mock_client.messages.create.called

    def test_create_injects_cache_control_on_system(self):
        backend, mock_client = _make_api_backend()
        mock_client.messages.create.return_value = _mock_anthropic_message()

        backend.create(
            model="claude-sonnet-4-6",
            messages=[{"role": "user", "content": "Hi"}],
            system="sys prompt",
            max_tokens=100,
        )

        call_kwargs = mock_client.messages.create.call_args.kwargs
        system_arg = call_kwargs["system"]
        assert isinstance(system_arg, list)
        assert system_arg[0]["cache_control"] == {"type": "ephemeral"}
        assert system_arg[0]["text"] == "sys prompt"

    def test_create_adapts_enabled_thinking_to_adaptive(self):
        # Claude 4+ does not accept thinking.type=enabled — must be adaptive.
        backend, mock_client = _make_api_backend()
        mock_client.messages.create.return_value = _mock_anthropic_message()

        backend.create(
            model="claude-opus-4-7",
            messages=[{"role": "user", "content": "Think hard"}],
            system="sys",
            max_tokens=1000,
            thinking={"type": "enabled", "budget_tokens": 5000},
        )

        call_kwargs = mock_client.messages.create.call_args.kwargs
        # budget_tokens 5000 → effort "medium" (≥2000, <6000)
        assert call_kwargs["thinking"] == {"type": "adaptive"}
        assert call_kwargs.get("output_config", {}).get("effort") == "medium"

    def test_create_drops_thinking_for_thinking_unsupported_model(self):
        # Haiku 4.5 400s on ANY thinking block ("adaptive thinking is not
        # supported on this model"). _adapt_thinking must drop it rather than
        # translate to adaptive. Reproduces the #103 provenance_extraction 400.
        backend, mock_client = _make_api_backend()
        mock_client.messages.create.return_value = _mock_anthropic_message()

        backend.create(
            model="claude-haiku-4-5-20251001",
            messages=[{"role": "user", "content": "extract provenance"}],
            system="sys",
            max_tokens=1000,
            thinking={"type": "enabled", "budget_tokens": 5000},
        )

        call_kwargs = mock_client.messages.create.call_args.kwargs
        assert "thinking" not in call_kwargs  # dropped, not translated to adaptive
        assert "output_config" not in call_kwargs  # effort not set either

    def test_create_thinking_passthrough_when_already_adaptive(self):
        backend, mock_client = _make_api_backend()
        mock_client.messages.create.return_value = _mock_anthropic_message()

        backend.create(
            model="claude-opus-4-7",
            messages=[{"role": "user", "content": "Think"}],
            system="sys",
            max_tokens=1000,
            thinking={"type": "adaptive"},
        )

        call_kwargs = mock_client.messages.create.call_args.kwargs
        assert call_kwargs["thinking"] == {"type": "adaptive"}
        assert "output_config" not in call_kwargs

    def test_create_no_thinking_param_when_none(self):
        backend, mock_client = _make_api_backend()
        mock_client.messages.create.return_value = _mock_anthropic_message()

        backend.create(
            model="claude-sonnet-4-6",
            messages=[{"role": "user", "content": "No thinking"}],
            system="sys",
            max_tokens=100,
        )

        call_kwargs = mock_client.messages.create.call_args.kwargs
        assert "thinking" not in call_kwargs

    def test_create_thinking_budget_to_effort_mapping(self):
        backend, mock_client = _make_api_backend()
        mock_client.messages.create.return_value = _mock_anthropic_message()

        for budget, expected_effort in [
            (1024, "low"),
            (2000, "medium"),
            (6000, "high"),
            (10000, "xhigh"),
        ]:
            mock_client.messages.create.reset_mock()
            backend.create(
                model="claude-opus-4-7",
                messages=[{"role": "user", "content": ""}],
                system="sys",
                max_tokens=1000,
                thinking={"type": "enabled", "budget_tokens": budget},
            )
            kw = mock_client.messages.create.call_args.kwargs
            assert kw["thinking"] == {"type": "adaptive"}, f"budget={budget}"
            assert kw["output_config"]["effort"] == expected_effort, f"budget={budget}"

    def test_create_logs_token_usage(self, caplog):
        backend, mock_client = _make_api_backend()
        mock_client.messages.create.return_value = _mock_anthropic_message()

        with patch.object(backend, "_log_usage") as mock_log_usage:
            backend.create(
                model="claude-sonnet-4-6",
                messages=[{"role": "user", "content": "Hi"}],
                system="sys",
                max_tokens=100,
            )
            assert mock_log_usage.called

    def test_create_writes_thinking_blocks(self, tmp_path):
        backend, mock_client = _make_api_backend()
        mock_client.messages.create.return_value = _mock_anthropic_message(
            thinking_text="I think therefore I am"
        )

        with (
            patch.dict(os.environ, {"AIDO_RUN_ID": "test-run-001"}),
            patch("pathlib.Path.home", return_value=tmp_path),
        ):
            backend.create(
                model="claude-opus-4-7",
                messages=[{"role": "user", "content": "Think"}],
                system="sys",
                max_tokens=1000,
                thinking={"type": "enabled", "budget_tokens": 5000},
            )

        thinking_file = tmp_path / ".aido" / "runs" / "test-run-001" / "thinking.jsonl"
        assert thinking_file.exists()
        import json

        lines = [json.loads(line) for line in thinking_file.read_text().splitlines()]
        assert lines[0]["thinking_text"] == "I think therefore I am"
        assert lines[0]["run_id"] == "test-run-001"
        assert "timestamp" in lines[0]


# ---------------------------------------------------------------------------
# _APIBackend deployment-name translation
# ---------------------------------------------------------------------------


def _make_api_backend_with(base_url=None, model_name_map=None):
    """Build an _APIBackend with a mocked client + explicit base_url / name map."""
    with patch("anthropic.Anthropic") as mock_cls:
        mock_client = MagicMock()
        mock_cls.return_value = mock_client
        backend = _APIBackend(_test_grant(), base_url=base_url, model_name_map=model_name_map)
        backend._client = mock_client
        return backend, mock_client


def _tool_use_response():
    """A minimal Anthropic message carrying a structured_output tool_use block."""
    block = MagicMock()
    block.type = "tool_use"
    block.name = "structured_output"
    block.input = {}
    resp = MagicMock()
    resp.content = [block]
    resp.usage = None
    return resp


class TestAPIBackendDeploymentNameTranslation:
    """The single boundary that rewrites canonical model ids to a gateway's
    deployment names. The acute bug this guards: the dated Haiku snapshot
    (claude-haiku-4-5-20251001) 403s on the Foundry gateway, which serves only
    the un-dated claude-haiku-4-5."""

    def test_gateway_create_translates_dated_haiku_to_undated(self):
        # base_url present → gateway → FOUNDRY_MODEL_NAMES applied by default.
        backend, mock_client = _make_api_backend_with(base_url="https://foundry.example.com")
        mock_client.messages.create.return_value = _mock_anthropic_message()
        backend.create(
            model="claude-haiku-4-5-20251001",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=10,
        )
        assert mock_client.messages.create.call_args.kwargs["model"] == "claude-haiku-4-5"

    def test_gateway_parse_translates_dated_haiku_to_undated(self):
        backend, mock_client = _make_api_backend_with(base_url="https://foundry.example.com")
        mock_client.messages.create.return_value = _tool_use_response()
        backend.parse(
            model="claude-haiku-4-5-20251001",
            messages=[{"role": "user", "content": "hi"}],
            response_format=dict,
        )
        assert mock_client.messages.create.call_args.kwargs["model"] == "claude-haiku-4-5"

    def test_gateway_passes_unmapped_model_through_unchanged(self):
        # Only models in the map are rewritten; everything else is untouched.
        backend, mock_client = _make_api_backend_with(base_url="https://foundry.example.com")
        mock_client.messages.create.return_value = _mock_anthropic_message()
        backend.create(
            model="claude-sonnet-4-6",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=10,
        )
        assert mock_client.messages.create.call_args.kwargs["model"] == "claude-sonnet-4-6"

    def test_non_gateway_does_not_translate(self, monkeypatch):
        # Direct anthropic.com (no base_url) keeps the canonical dated id — the
        # direct Anthropic API serves the dated snapshot, not the un-dated alias.
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_BASE_URL", raising=False)
        backend, mock_client = _make_api_backend_with(base_url=None)
        assert backend._is_gateway is False
        mock_client.messages.create.return_value = _mock_anthropic_message()
        backend.create(
            model="claude-haiku-4-5-20251001",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=10,
        )
        assert mock_client.messages.create.call_args.kwargs["model"] == "claude-haiku-4-5-20251001"

    def test_explicit_model_name_map_overrides_default(self):
        backend, mock_client = _make_api_backend_with(
            base_url="https://foundry.example.com",
            model_name_map={"canonical-x": "deployment-y"},
        )
        mock_client.messages.create.return_value = _mock_anthropic_message()
        backend.create(
            model="canonical-x",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=10,
        )
        assert mock_client.messages.create.call_args.kwargs["model"] == "deployment-y"


# ---------------------------------------------------------------------------
# CLIBridgeBackend
# ---------------------------------------------------------------------------


class TestCCAgentBackendCapabilities:
    def test_supports_thinking_false(self):
        assert CLIBridgeBackend().supports_thinking is False

    def test_supports_batch_false(self):
        assert CLIBridgeBackend().supports_batch is False

    def test_supports_web_search_false(self):
        assert CLIBridgeBackend().supports_web_search is False

    def test_batch_create_raises_unsupported(self):
        with pytest.raises(UnsupportedOperationError):
            CLIBridgeBackend().batch_create([{"foo": "bar"}])

    def test_create_raises_unsupported_on_thinking(self):
        with pytest.raises(UnsupportedOperationError):
            CLIBridgeBackend().create(
                model="claude-sonnet-4-6",
                messages=[],
                system="",
                max_tokens=100,
                thinking={"type": "enabled", "budget_tokens": 5000},
            )


# ---------------------------------------------------------------------------
# FallbackBackend
# ---------------------------------------------------------------------------


class TestFallbackBackend:
    def _always_raise(self):
        b = MagicMock(spec=CLIBridgeBackend)
        b.create.side_effect = UnsupportedOperationError("no")
        b.parse.side_effect = UnsupportedOperationError("no")
        b.batch_create.side_effect = UnsupportedOperationError("no")
        b.supports_thinking = False
        b.supports_batch = False
        b.supports_web_search = False
        return b

    def _always_succeed(self):
        b = MagicMock()
        b.supports_thinking = True
        b.supports_batch = True
        b.supports_web_search = True
        return b

    def test_delegates_to_primary_when_no_error(self):
        primary = self._always_succeed()
        fallback = self._always_succeed()
        fb = FallbackBackend(primary, fallback)
        fb.create(model="m", messages=[], system="s", max_tokens=10)
        assert primary.create.called
        assert not fallback.create.called

    def test_falls_back_on_unsupported_operation_error(self):
        primary = self._always_raise()
        fallback = self._always_succeed()
        fb = FallbackBackend(primary, fallback)
        fb.create(model="m", messages=[], system="s", max_tokens=10)
        assert fallback.create.called

    def test_batch_create_falls_back(self):
        primary = self._always_raise()
        fallback = self._always_succeed()
        fb = FallbackBackend(primary, fallback)
        fb.batch_create([{}])
        assert fallback.batch_create.called

    def test_supports_thinking_is_union(self):
        primary = MagicMock()
        primary.supports_thinking = False
        fallback = MagicMock()
        fallback.supports_thinking = True
        fb = FallbackBackend(primary, fallback)
        assert fb.supports_thinking is True


# ---------------------------------------------------------------------------
# DisabledBackend
# ---------------------------------------------------------------------------


class TestDisabledBackend:
    def test_create_raises_disabled_error(self):
        with pytest.raises(DisabledError):
            DisabledBackend().create(model="m", messages=[], system="", max_tokens=10)

    def test_parse_raises_disabled_error(self):
        with pytest.raises(DisabledError):
            DisabledBackend().parse(model="m", messages=[], response_format=dict)

    def test_batch_create_raises_disabled_error(self):
        with pytest.raises(DisabledError):
            DisabledBackend().batch_create([])

    def test_all_supports_false(self):
        b = DisabledBackend()
        assert b.supports_thinking is False
        assert b.supports_batch is False
        assert b.supports_web_search is False


# ---------------------------------------------------------------------------
# make_backend factory
# ---------------------------------------------------------------------------


class TestMakeBackend:
    def test_auto_without_api_key_returns_cc_agent(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY_1", raising=False)
        monkeypatch.delenv("ANTHROPIC_VERTEX_PROJECT_ID", raising=False)
        monkeypatch.delenv("AIDO_CLAUDE_BACKEND", raising=False)
        backend = make_backend(BackendConfig(backend="auto"))
        assert isinstance(backend, CLIBridgeBackend)

    def test_auto_with_raw_api_key_is_refused(self, monkeypatch):
        from aido.auth import MeteredBillingHazardError

        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-key")
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_VERTEX_PROJECT_ID", raising=False)
        monkeypatch.delenv("AIDO_CLAUDE_BACKEND", raising=False)
        with pytest.raises(MeteredBillingHazardError):
            make_backend(BackendConfig(backend="auto"))

    def test_explicit_cc_agent(self, monkeypatch):
        monkeypatch.delenv("AIDO_CLAUDE_BACKEND", raising=False)
        backend = make_backend(BackendConfig(backend="cc_agent"))
        assert isinstance(backend, CLIBridgeBackend)

    def test_explicit_api(self, monkeypatch):
        from aido.auth import MeteredBillingHazardError

        monkeypatch.delenv("AIDO_CLAUDE_BACKEND", raising=False)
        monkeypatch.delenv("ANTHROPIC_VERTEX_PROJECT_ID", raising=False)
        monkeypatch.delenv("CLAUDE_CODE_USE_VERTEX", raising=False)
        monkeypatch.delenv("CLAUDE_CODE_USE_BEDROCK", raising=False)
        monkeypatch.delenv("CLAUDE_CODE_USE_FOUNDRY", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY_1", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY", raising=False)
        with pytest.raises(MeteredBillingHazardError):
            make_backend(BackendConfig(backend="api", api_key="sk-x"))

    def test_explicit_disabled(self, monkeypatch):
        monkeypatch.delenv("AIDO_CLAUDE_BACKEND", raising=False)
        backend = make_backend(BackendConfig(backend="disabled"))
        assert isinstance(backend, DisabledBackend)

    def test_api_with_cc_fallback_returns_fallback_backend(self, monkeypatch):
        monkeypatch.delenv("AIDO_CLAUDE_BACKEND", raising=False)
        # A Foundry provider route is only authorized on a metered API profile machine; declare the
        # profile rather than inheriting the developer's AIDO_MACHINE_ID (auth refuses every
        # metered route on profile="unknown").
        monkeypatch.setenv("AIDO_MACHINE_ID", "metered-1.example.test")
        monkeypatch.setenv("CLAUDE_CODE_USE_FOUNDRY", "1")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", "foundry-key")
        with patch("anthropic.Anthropic"):
            backend = make_backend(BackendConfig(backend="api_with_cc_fallback"))
        assert isinstance(backend, FallbackBackend)

    def test_env_var_overrides_config(self, monkeypatch):
        monkeypatch.setenv("AIDO_CLAUDE_BACKEND", "disabled")
        backend = make_backend(BackendConfig(backend="cc_agent"))
        assert isinstance(backend, DisabledBackend)

    def test_none_config_defaults_to_auto(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY_1", raising=False)
        monkeypatch.delenv("ANTHROPIC_VERTEX_PROJECT_ID", raising=False)
        monkeypatch.delenv("AIDO_CLAUDE_BACKEND", raising=False)
        backend = make_backend(None)
        assert isinstance(backend, CLIBridgeBackend)

    def test_api_backend_raises_on_missing_key(self, monkeypatch):
        monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "test-oauth-token")
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY_1", raising=False)
        monkeypatch.delenv("ANTHROPIC_VERTEX_PROJECT_ID", raising=False)
        monkeypatch.delenv("AIDO_CLAUDE_BACKEND", raising=False)
        with pytest.raises(TypeError, match="requires a Claude provider AuthGrant"):
            make_backend(BackendConfig(backend="api"))

    def test_auto_with_foundry_key_returns_api_backend(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY", "foundry-key")
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_BASE_URL", raising=False)
        monkeypatch.delenv("ANTHROPIC_VERTEX_PROJECT_ID", raising=False)
        monkeypatch.delenv("AIDO_CLAUDE_BACKEND", raising=False)
        monkeypatch.setenv("AIDO_MACHINE_ID", "metered-1.example.test")
        monkeypatch.setenv("CLAUDE_CODE_USE_FOUNDRY", "1")
        with patch("anthropic.Anthropic"):
            backend = make_backend(BackendConfig(backend="auto"))
        assert isinstance(backend, _APIBackend)

    def test_api_backend_uses_foundry_base_url(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        # ANTHROPIC_FOUNDRY_API_KEY_1 has higher precedence than the _KEY form; it
        # must be cleared or a leaked env value shadows the test's "foundry-key".
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY_1", raising=False)
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY", "foundry-key")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://foundry.example.com")
        with patch("anthropic.Anthropic") as mock_cls:
            _APIBackend(_test_grant("foundry-key"))
        mock_cls.assert_called_once_with(
            api_key="foundry-key", base_url="https://foundry.example.com"
        )

    def test_api_backend_no_base_url_when_absent(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        # Clear higher-precedence Foundry keys so resolved_key falls to sk-test,
        # and clear the gateway URL so no base_url is passed.
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY_1", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_BASE_URL", raising=False)
        with patch("anthropic.Anthropic") as mock_cls:
            _APIBackend(_test_grant("sk-test"))
        mock_cls.assert_called_once_with(api_key="sk-test")

    def test_auto_without_any_key_falls_back_to_cc_agent(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY_1", raising=False)
        monkeypatch.delenv("ANTHROPIC_VERTEX_PROJECT_ID", raising=False)
        monkeypatch.delenv("AIDO_CLAUDE_BACKEND", raising=False)
        backend = make_backend(BackendConfig(backend="auto"))
        assert isinstance(backend, CLIBridgeBackend)

    # --- TASK-0: Vertex preference tests ---

    def test_api_with_vertex_project_and_foundry_key_returns_vertex_backend(self, monkeypatch):
        # Regression guard: Vertex is preferred over Foundry when both are available
        # but NOT both *fully* configured (no foundry URL → not the RoutingBackend
        # path). Clear a leaked ANTHROPIC_FOUNDRY_BASE_URL so this stays the
        # vertex-preference case rather than upgrading to RoutingBackend.
        monkeypatch.setenv("ANTHROPIC_VERTEX_PROJECT_ID", "my-gcp-project")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", "foundry-key")
        monkeypatch.setenv("CLAUDE_CODE_USE_VERTEX", "1")
        monkeypatch.setenv("AIDO_MACHINE_ID", "subscription-1.example.test")
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_BASE_URL", raising=False)
        monkeypatch.delenv("AIDO_CLAUDE_BACKEND", raising=False)
        with patch("anthropic.AnthropicVertex"):
            backend = make_backend(BackendConfig(backend="api"))
        assert isinstance(backend, _VertexBackend)

    def test_api_without_vertex_project_and_foundry_key_returns_api_backend(self, monkeypatch):
        # No Vertex project → falls through to _APIBackend (unchanged behavior).
        monkeypatch.delenv("ANTHROPIC_VERTEX_PROJECT_ID", raising=False)
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", "foundry-key")
        monkeypatch.delenv("AIDO_CLAUDE_BACKEND", raising=False)
        monkeypatch.setenv("AIDO_MACHINE_ID", "metered-1.example.test")
        monkeypatch.setenv("CLAUDE_CODE_USE_FOUNDRY", "1")
        with patch("anthropic.Anthropic"):
            backend = make_backend(BackendConfig(backend="api"))
        assert isinstance(backend, _APIBackend)

    def test_explicit_vertex_backend_returns_vertex_backend(self, monkeypatch):
        # Explicit backend="vertex" still works independently of Foundry keys.
        monkeypatch.setenv("ANTHROPIC_VERTEX_PROJECT_ID", "my-gcp-project")
        monkeypatch.setenv("CLAUDE_CODE_USE_VERTEX", "1")
        monkeypatch.setenv("AIDO_MACHINE_ID", "subscription-1.example.test")
        monkeypatch.delenv("AIDO_CLAUDE_BACKEND", raising=False)
        with patch("anthropic.AnthropicVertex"):
            backend = make_backend(BackendConfig(backend="vertex"))
        assert isinstance(backend, _VertexBackend)

    def test_aido_claude_backend_env_override_wins_over_vertex_preference(self, monkeypatch):
        # AIDO_CLAUDE_BACKEND override takes precedence over Vertex preference.
        monkeypatch.setenv("AIDO_CLAUDE_BACKEND", "disabled")
        monkeypatch.setenv("ANTHROPIC_VERTEX_PROJECT_ID", "my-gcp-project")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", "foundry-key")
        backend = make_backend(BackendConfig(backend="api"))
        assert isinstance(backend, DisabledBackend)


# ---------------------------------------------------------------------------
# resolve_claude_model
# ---------------------------------------------------------------------------


class TestResolveClaudeModel:
    def test_full_model_id_passthrough(self):
        assert resolve_claude_model("claude-opus-4-7") == "claude-opus-4-7"

    def test_opus_alias_default(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_DEFAULT_OPUS_MODEL", raising=False)
        assert resolve_claude_model("opus") == "claude-opus-4-7"

    def test_sonnet_alias_default(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_DEFAULT_SONNET_MODEL", raising=False)
        assert resolve_claude_model("sonnet") == "claude-sonnet-4-6"

    def test_env_override_takes_precedence(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_DEFAULT_OPUS_MODEL", "claude-opus-4-6")
        assert resolve_claude_model("opus") == "claude-opus-4-6"

    def test_env_override_sonnet(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_DEFAULT_SONNET_MODEL", "claude-sonnet-4-5")
        assert resolve_claude_model("sonnet") == "claude-sonnet-4-5"

    def test_unknown_alias_returned_as_is(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_DEFAULT_OPUS_MODEL", raising=False)
        assert resolve_claude_model("unknown-model") == "unknown-model"

    # --- provider-aware tests ---

    def test_provider_none_with_generic_env_set_returns_generic(self, monkeypatch):
        # provider=None (primary/Vertex path) must honour the generic override.
        monkeypatch.setenv("ANTHROPIC_DEFAULT_OPUS_MODEL", "claude-opus-4-8")
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_DEFAULT_OPUS_MODEL", raising=False)
        assert resolve_claude_model("opus", provider=None) == "claude-opus-4-8"

    def test_provider_foundry_with_only_generic_env_returns_builtin_default(self, monkeypatch):
        # Regression guard: Foundry path must NOT fall back to the generic override
        # because that model may not be available on Foundry.
        monkeypatch.setenv("ANTHROPIC_DEFAULT_OPUS_MODEL", "claude-opus-4-8")
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_DEFAULT_OPUS_MODEL", raising=False)
        result = resolve_claude_model("opus", provider="foundry")
        assert result == "claude-opus-4-7"

    def test_provider_foundry_with_provider_specific_env_returns_that_value(self, monkeypatch):
        # Provider-specific override takes precedence over the built-in default.
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_DEFAULT_OPUS_MODEL", "claude-opus-4-5-foundry")
        monkeypatch.setenv("ANTHROPIC_DEFAULT_OPUS_MODEL", "claude-opus-4-8")
        assert resolve_claude_model("opus", provider="foundry") == "claude-opus-4-5-foundry"

    # --- Vertex publisher-id canonicalization (#106 root-cause fix) ---
    # resolve_claude_model promises a CANONICAL Anthropic id. An env override (or
    # full-id arg) pinned to a Vertex publisher id (<model>@<version>) must be
    # canonicalized to the dash form so the canonical id propagates to both
    # routing (select_backend) and per-backend deployment translation.

    def test_generic_env_override_vertex_at_form_is_canonicalized(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_DEFAULT_HAIKU_MODEL", "claude-haiku-4-5@20251001")
        assert resolve_claude_model("haiku") == "claude-haiku-4-5-20251001"

    def test_full_id_at_form_arg_is_canonicalized(self):
        assert resolve_claude_model("claude-haiku-4-5@20251001") == "claude-haiku-4-5-20251001"

    def test_provider_specific_env_at_form_is_canonicalized(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_DEFAULT_HAIKU_MODEL", "claude-haiku-4-5@20251001")
        assert resolve_claude_model("haiku", provider="foundry") == "claude-haiku-4-5-20251001"

    def test_provider_set_full_model_id_passthrough(self):
        # claude-* prefix always passes through unchanged, even with provider set.
        assert resolve_claude_model("claude-opus-4-7", provider="foundry") == "claude-opus-4-7"

    def test_provider_set_unknown_alias_passthrough(self, monkeypatch):
        # Unknown aliases with no built-in mapping pass through unchanged.
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_DEFAULT_MYSTERY_MODEL_MODEL", raising=False)
        assert resolve_claude_model("mystery-model", provider="foundry") == "mystery-model"

    def test_resolve_returns_canonical_dated_haiku_for_any_provider(self, monkeypatch):
        # TASK-0: resolve_claude_model returns the CANONICAL (dated) Haiku id
        # regardless of provider. Foundry's un-dated deployment name is NOT applied
        # here anymore — that translation moved to the backend boundary
        # (_APIBackend._deployment_model). Guards against re-introducing the
        # provider-special-case that scattered the foundry-naming knowledge.
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_DEFAULT_HAIKU_MODEL", raising=False)
        monkeypatch.delenv("ANTHROPIC_DEFAULT_HAIKU_MODEL", raising=False)
        assert resolve_claude_model("haiku", provider="foundry") == "claude-haiku-4-5-20251001"
        assert resolve_claude_model("haiku", provider=None) == "claude-haiku-4-5-20251001"

    def test_provider_foundry_haiku_env_override_wins(self, monkeypatch):
        # A provider-scoped env override still takes precedence over the built-in.
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_DEFAULT_HAIKU_MODEL", "claude-haiku-foundry-custom")
        assert resolve_claude_model("haiku", provider="foundry") == "claude-haiku-foundry-custom"

    # --- CC context-variant suffix normalization (TASK-0 root-cause fix) ---
    # The CC session sets ANTHROPIC_DEFAULT_OPUS_MODEL to a model SELECTOR
    # ("claude-opus-4-8[1m]" — the 1M-context variant), not a bare API id. That
    # bracketed suffix is CC-only notation; routing and the API call need the
    # canonical "claude-opus-4-8". resolve_claude_model must strip it so a run
    # launched from inside a CC session does not crash at the researcher node.

    def test_generic_env_override_context_variant_is_stripped(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_DEFAULT_OPUS_MODEL", "claude-opus-4-8[1m]")
        assert resolve_claude_model("opus") == "claude-opus-4-8"

    def test_full_id_context_variant_arg_is_stripped(self):
        assert resolve_claude_model("claude-opus-4-8[1m]") == "claude-opus-4-8"

    def test_provider_specific_env_context_variant_is_stripped(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_DEFAULT_SONNET_MODEL", "claude-sonnet-4-6[1m]")
        assert resolve_claude_model("sonnet", provider="foundry") == "claude-sonnet-4-6"


# ---------------------------------------------------------------------------
# _VertexBackend.create() — TASK-0 signature regression guard
# ---------------------------------------------------------------------------


class TestVertexBackendSignature:
    def test_constructor_requires_a_claude_provider_grant(self, monkeypatch):
        from aido.auth import resolve_auth
        from aido.families import Family

        monkeypatch.setenv("CLAUDE_CODE_USE_VERTEX", "1")
        grant = resolve_auth(
            Family.CLAUDE,
            model="sonnet",
            endpoint="messages",
            profile="personal-cli",
        )
        with patch("anthropic.AnthropicVertex"):
            backend = _VertexBackend(grant, project_id="test-project", region="us-east5")
        assert backend._client is not None

        with pytest.raises(TypeError, match="resolver-produced AuthGrant"):
            _VertexBackend(object(), project_id="test-project", region="us-east5")

        monkeypatch.delenv("CLAUDE_CODE_USE_VERTEX")
        monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "oauth")
        subscription_grant = resolve_auth(
            Family.CLAUDE,
            model="sonnet",
            endpoint="messages",
            profile="personal-cli",
        )
        with pytest.raises(TypeError, match="Claude provider AuthGrant"):
            _VertexBackend(subscription_grant, project_id="test-project", region="us-east5")

    def _make_vertex_backend(self):
        """Build a _VertexBackend with a mocked AnthropicVertex client."""
        with patch.dict(os.environ, {"CLAUDE_CODE_USE_VERTEX": "1"}):
            grant = resolve_auth(
                Family.CLAUDE,
                model="sonnet",
                endpoint="messages",
                profile="personal-cli",
            )
            with patch("anthropic.AnthropicVertex"):
                backend = _VertexBackend(grant, project_id="test-project", region="us-east5")
        backend._client = MagicMock()
        backend._client.messages.create.return_value = MagicMock(
            content=[MagicMock(type="text", text="ok")],
            usage=MagicMock(
                input_tokens=10,
                output_tokens=5,
                cache_read_input_tokens=0,
                cache_creation_input_tokens=0,
            ),
        )
        return backend

    def test_create_without_system_kwarg_does_not_raise(self):
        # Regression guard: _VertexBackend.create() must accept calls that omit
        # system= (same default "" as _APIBackend).
        backend = self._make_vertex_backend()
        backend.create(
            model="claude-sonnet-4-6",
            messages=[{"role": "user", "content": "hello"}],
            max_tokens=256,
        )
        assert backend._client.messages.create.called

    def test_create_with_empty_system_does_not_pass_system_to_sdk(self):
        # Empty system should be omitted from the SDK call (avoids cache_control
        # on empty text block rejection from the API).
        backend = self._make_vertex_backend()
        backend.create(
            model="claude-sonnet-4-6",
            messages=[{"role": "user", "content": "hello"}],
            system="",
            max_tokens=256,
        )
        call_kwargs = backend._client.messages.create.call_args.kwargs
        assert "system" not in call_kwargs

    def test_create_with_nonempty_system_injects_cache_control(self):
        backend = self._make_vertex_backend()
        backend.create(
            model="claude-sonnet-4-6",
            messages=[{"role": "user", "content": "hello"}],
            system="be helpful",
            max_tokens=256,
        )
        call_kwargs = backend._client.messages.create.call_args.kwargs
        assert "system" in call_kwargs
        assert call_kwargs["system"][0]["text"] == "be helpful"
        assert call_kwargs["system"][0]["cache_control"] == {"type": "ephemeral"}


@pytest.fixture(autouse=True)
def _configured_billing_policy(configured_machine_profiles):
    """Tests select a billing policy explicitly rather than relying on host names."""
