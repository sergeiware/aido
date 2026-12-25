"""Tests for the Bedrock backend, model-id translation, and auto-detection (TASK-0 B-2).

Acceptance covered:
  1. `aido doctor` reports Bedrock as a configured backend (backend_configured).
  3. The backend serves the registry models with correct `us.` prefixing, and is selected
     by make_backend() auto-detection from CLAUDE_CODE_USE_BEDROCK + AWS creds alone.
"""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest

from aido.auth import resolve_auth
from aido.families import Family
from aido.model_registry import (
    BEDROCK_MODEL_NAMES,
    MODEL_BACKEND_REGISTRY,
    BackendModelMismatchError,
    backend_supports,
    backends_for_model,
    bedrock_model_name,
    canonical_anthropic_id,
    select_backend,
)
from aido.research.backends import (
    BackendConfig,
    CLIBridgeBackend,
    UnsupportedOperationError,
    _APIBackend,
    _BedrockBackend,
    _resolve_bedrock_region,
    bedrock_configured,
    make_backend,
)


@pytest.fixture(autouse=True)
def _configured_billing_policy(configured_machine_profiles):
    """Tests select a billing policy explicitly rather than relying on host names."""


@pytest.fixture(autouse=True)
def _thinking_output_home(tmp_path):
    with patch("pathlib.Path.home", return_value=tmp_path):
        yield


def _bedrock_grant():
    """Mint a Claude PROVIDER grant the way a Bedrock machine does."""
    with patch.dict(
        os.environ,
        {"CLAUDE_CODE_USE_BEDROCK": "1", "AIDO_MACHINE_ID": "metered-4.example.test"},
        clear=False,
    ):
        return resolve_auth(Family.CLAUDE, model="sonnet", endpoint="messages")


def _make_bedrock_backend():
    """Build a _BedrockBackend with a mocked AnthropicBedrock client."""
    with patch("anthropic.AnthropicBedrock") as mock_cls:
        client = MagicMock()
        mock_cls.return_value = client
        backend = _BedrockBackend(_bedrock_grant(), region="us-east-1")
        backend._client = client
        return backend, client


def _mock_message(*block_specs):
    """A mock Message whose content blocks are (type, payload) pairs, in order."""
    msg = MagicMock()
    blocks = []
    for btype, payload in block_specs:
        block = MagicMock()
        block.type = btype
        if btype == "text":
            block.text = payload
        elif btype == "thinking":
            block.thinking = payload
        elif btype == "tool_use":
            block.name = "structured_output"
            block.input = payload
        blocks.append(block)
    msg.content = blocks
    msg.usage = MagicMock(
        input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0
    )
    return msg


class TestBedrockModelName:
    def test_dated_haiku_gets_prefix_and_version_suffix(self):
        """Bedrock's Haiku id carries BOTH the us. prefix and a -v1:0 suffix."""
        assert (
            bedrock_model_name("claude-haiku-4-5-20251001")
            == "us.anthropic.claude-haiku-4-5-20251001-v1:0"
        )

    def test_undated_haiku_alias_maps_to_the_dated_bedrock_id(self):
        """`us.anthropic.claude-haiku-4-5` is rejected as an invalid identifier."""
        assert (
            bedrock_model_name("claude-haiku-4-5") == "us.anthropic.claude-haiku-4-5-20251001-v1:0"
        )

    @pytest.mark.parametrize(
        ("canonical", "expected"),
        [
            ("claude-opus-5", "us.anthropic.claude-opus-5"),
            ("claude-opus-4-8", "us.anthropic.claude-opus-4-8"),
            ("claude-opus-4-7", "us.anthropic.claude-opus-4-7"),
            ("claude-sonnet-5", "us.anthropic.claude-sonnet-5"),
            ("claude-sonnet-4-6", "us.anthropic.claude-sonnet-4-6"),
        ],
    )
    def test_newer_models_get_only_the_prefix(self, canonical, expected):
        assert bedrock_model_name(canonical) == expected

    def test_every_translated_id_carries_the_inference_profile_prefix(self):
        """The bare `anthropic.` id 400s: on-demand throughput isn't supported."""
        for bedrock_id in BEDROCK_MODEL_NAMES.values():
            assert bedrock_id.startswith("us.anthropic."), bedrock_id

    def test_an_already_translated_id_passes_through_unchanged(self):
        assert (
            bedrock_model_name("us.anthropic.claude-sonnet-4-6") == "us.anthropic.claude-sonnet-4-6"
        )

    def test_a_non_claude_id_passes_through_unchanged(self):
        """Bedrock hosts other providers under their own names."""
        assert bedrock_model_name("meta.llama3-70b-instruct-v1:0") == (
            "meta.llama3-70b-instruct-v1:0"
        )

    def test_an_unknown_claude_model_fails_loudly(self):
        """Bedrock's own error for an untranslated id is opaque — name the real problem."""
        with pytest.raises(BackendModelMismatchError, match="no known Bedrock"):
            bedrock_model_name("claude-mystery-99")

    def test_the_failure_message_names_the_prefix_requirement(self):
        with pytest.raises(BackendModelMismatchError) as exc:
            bedrock_model_name("claude-mystery-99")
        assert "us." in str(exc.value)
        assert "BEDROCK_MODEL_NAMES" in str(exc.value)

    def test_every_registered_bedrock_model_is_translatable(self):
        """A registry entry with no translation would 400 at call time."""
        for model, served in MODEL_BACKEND_REGISTRY.items():
            if "bedrock" in served:
                assert bedrock_model_name(model).startswith("us.anthropic.")


class TestBedrockIdCanonicalization:
    def test_bedrock_id_canonicalizes_to_the_registry_key(self):
        """On a Bedrock box ANTHROPIC_DEFAULT_*_MODEL is pinned to the Bedrock id."""
        assert canonical_anthropic_id("us.anthropic.claude-opus-5") == "claude-opus-5"

    def test_bedrock_id_with_a_context_variant_suffix_canonicalizes(self):
        """A context-variant suffix must not change the canonical model ID."""
        assert canonical_anthropic_id("us.anthropic.claude-opus-5[1m]") == "claude-opus-5"

    def test_dated_bedrock_haiku_canonicalizes_to_the_dated_registry_key(self):
        assert (
            canonical_anthropic_id("us.anthropic.claude-haiku-4-5-20251001-v1:0")
            == "claude-haiku-4-5-20251001"
        )

    def test_a_canonicalized_bedrock_id_is_routable(self):
        """Without canonicalization select_backend rejects the pin as an unknown model."""
        assert backends_for_model(canonical_anthropic_id("us.anthropic.claude-opus-5")) == [
            "bedrock"
        ]

    def test_vertex_at_form_canonicalization_is_unaffected(self):
        assert canonical_anthropic_id("claude-haiku-4-5@20251001") == "claude-haiku-4-5-20251001"

    def test_every_bedrock_id_round_trips_to_a_registry_key(self):
        for bedrock_id in set(BEDROCK_MODEL_NAMES.values()):
            assert canonical_anthropic_id(bedrock_id) in MODEL_BACKEND_REGISTRY


class TestBedrockRegistryEntries:
    def test_bedrock_serves_opus_5(self):
        assert "bedrock" in backends_for_model("claude-opus-5")

    def test_bedrock_serves_haiku_which_vertex_does_not(self):
        assert "bedrock" in backends_for_model("claude-haiku-4-5-20251001")

    def test_select_backend_picks_bedrock_for_a_bedrock_only_model(self):
        assert select_backend("claude-opus-5") == "bedrock"

    def test_select_backend_still_prefers_vertex_when_both_serve(self):
        """Adding Bedrock must not change routing on Vertex machines."""
        assert select_backend("claude-sonnet-4-6") == "vertex"

    def test_bedrock_does_not_advertise_web_search(self):
        """Bedrock's tool-type allowlist has no web tool — probed 2026-08-04."""
        assert backend_supports("bedrock", "web_search") is False

    def test_web_search_never_routes_to_bedrock(self):
        """A web_search call must fail or pick Foundry, never silently hit Bedrock."""
        for model in ("claude-sonnet-4-6", "claude-haiku-4-5-20251001"):
            assert select_backend(model, capabilities={"web_search"}) == "foundry"

    def test_a_bedrock_only_model_cannot_satisfy_web_search(self):
        with pytest.raises(BackendModelMismatchError):
            select_backend("claude-opus-5", capabilities={"web_search"})


class TestBedrockBackendConstruction:
    def test_requires_a_claude_provider_grant(self):
        with pytest.raises(TypeError, match="requires a resolver-produced AuthGrant"):
            _BedrockBackend("not-a-grant")  # type: ignore[arg-type]

    def test_passes_the_resolved_region_to_the_client(self):
        with patch("anthropic.AnthropicBedrock") as mock_cls:
            _BedrockBackend(_bedrock_grant(), region="eu-west-1")
        mock_cls.assert_called_once_with(aws_region="eu-west-1")

    def test_needs_no_api_key(self):
        """AWS credentials come from the chain, so the grant carries no secret."""
        with patch("anthropic.AnthropicBedrock") as mock_cls:
            _BedrockBackend(_bedrock_grant())
        assert "api_key" not in mock_cls.call_args.kwargs


class TestBedrockRegionResolution:
    def test_prefers_the_bedrock_specific_var(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_BEDROCK_REGION", "us-west-2")
        monkeypatch.setenv("AWS_REGION", "eu-west-1")
        assert _resolve_bedrock_region() == "us-west-2"

    def test_falls_back_to_aws_region(self, monkeypatch):
        monkeypatch.setenv("AWS_REGION", "eu-west-1")
        assert _resolve_bedrock_region() == "eu-west-1"

    def test_falls_back_to_aws_default_region(self, monkeypatch):
        monkeypatch.setenv("AWS_DEFAULT_REGION", "ap-south-1")
        assert _resolve_bedrock_region() == "ap-south-1"

    def test_defaults_to_us_east_1(self):
        assert _resolve_bedrock_region() == "us-east-1"


class TestBedrockBackendCapabilities:
    def test_supports_thinking(self):
        backend, _ = _make_bedrock_backend()
        assert backend.supports_thinking is True

    def test_does_not_support_batch(self):
        """ "The Batch API is not supported in Bedrock yet"."""
        backend, _ = _make_bedrock_backend()
        assert backend.supports_batch is False

    def test_does_not_support_web_search(self):
        backend, _ = _make_bedrock_backend()
        assert backend.supports_web_search is False

    def test_batch_create_raises_unsupported(self):
        backend, _ = _make_bedrock_backend()
        with pytest.raises(UnsupportedOperationError):
            backend.batch_create([{"custom_id": "1"}])


class TestBedrockBackendCreate:
    def test_calls_the_client_with_the_translated_model_id(self):
        backend, client = _make_bedrock_backend()
        client.messages.create.return_value = _mock_message(("text", "ok"))
        backend.create(
            model="claude-sonnet-4-6",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=16,
        )
        assert client.messages.create.call_args.kwargs["model"] == "us.anthropic.claude-sonnet-4-6"

    def test_translates_the_dated_haiku_to_its_versioned_bedrock_id(self):
        backend, client = _make_bedrock_backend()
        client.messages.create.return_value = _mock_message(("text", "ok"))
        backend.create(
            model="claude-haiku-4-5-20251001",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=16,
        )
        assert (
            client.messages.create.call_args.kwargs["model"]
            == "us.anthropic.claude-haiku-4-5-20251001-v1:0"
        )

    def test_resolves_an_alias_from_the_bedrock_env_pin(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_BEDROCK_DEFAULT_SONNET_MODEL", "claude-sonnet-5")
        backend, client = _make_bedrock_backend()
        client.messages.create.return_value = _mock_message(("text", "ok"))
        backend.create(model="sonnet", messages=[{"role": "user", "content": "hi"}], max_tokens=16)
        assert client.messages.create.call_args.kwargs["model"] == "us.anthropic.claude-sonnet-5"

    def test_accepts_an_env_pin_already_written_in_bedrock_form(self, monkeypatch):
        """A configured Bedrock model ID must round-trip through routing."""
        monkeypatch.setenv("ANTHROPIC_BEDROCK_DEFAULT_OPUS_MODEL", "us.anthropic.claude-opus-5[1m]")
        backend, client = _make_bedrock_backend()
        client.messages.create.return_value = _mock_message(("text", "ok"))
        backend.create(model="opus", messages=[{"role": "user", "content": "hi"}], max_tokens=16)
        assert client.messages.create.call_args.kwargs["model"] == "us.anthropic.claude-opus-5"

    def test_omits_the_system_parameter_when_empty(self):
        """The API rejects cache_control on an empty text block."""
        backend, client = _make_bedrock_backend()
        client.messages.create.return_value = _mock_message(("text", "ok"))
        backend.create(
            model="claude-sonnet-4-6",
            messages=[{"role": "user", "content": "hi"}],
            system="   ",
            max_tokens=16,
        )
        assert "system" not in client.messages.create.call_args.kwargs

    def test_caches_a_non_empty_system_prompt(self):
        backend, client = _make_bedrock_backend()
        client.messages.create.return_value = _mock_message(("text", "ok"))
        backend.create(
            model="claude-sonnet-4-6",
            messages=[{"role": "user", "content": "hi"}],
            system="Be terse.",
            max_tokens=16,
        )
        system = client.messages.create.call_args.kwargs["system"]
        assert system[0]["cache_control"] == {"type": "ephemeral"}

    def test_translates_enabled_thinking_to_adaptive(self):
        backend, client = _make_bedrock_backend()
        client.messages.create.return_value = _mock_message(("thinking", "hmm"), ("text", "ok"))
        backend.create(
            model="claude-sonnet-4-6",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=2048,
            thinking={"type": "enabled", "budget_tokens": 8000},
        )
        kwargs = client.messages.create.call_args.kwargs
        assert kwargs["thinking"] == {"type": "adaptive"}
        assert kwargs["output_config"]["effort"] == "high"

    def test_drops_thinking_for_a_model_that_rejects_it(self):
        """Haiku 400s on any thinking block.

        The capability lookup is keyed by canonical id, so this also pins that the
        Bedrock profile id is not what gets checked.
        """
        backend, client = _make_bedrock_backend()
        client.messages.create.return_value = _mock_message(("text", "ok"))
        backend.create(
            model="claude-haiku-4-5-20251001",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=64,
            thinking={"type": "enabled", "budget_tokens": 2000},
        )
        assert "thinking" not in client.messages.create.call_args.kwargs

    def test_returns_the_response_unchanged(self):
        backend, client = _make_bedrock_backend()
        response = _mock_message(("text", "ok"))
        client.messages.create.return_value = response
        assert (
            backend.create(
                model="claude-sonnet-4-6",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=16,
            )
            is response
        )

    def test_an_unknown_model_fails_before_the_call(self):
        backend, client = _make_bedrock_backend()
        with pytest.raises(BackendModelMismatchError):
            backend.create(
                model="claude-mystery-99",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=16,
            )
        client.messages.create.assert_not_called()


class TestBedrockBackendParse:
    def test_finds_the_tool_use_block_after_a_leading_thinking_block(self):
        """Bedrock returns ThinkingBlock FIRST, so content[0] is not the payload."""
        backend, client = _make_bedrock_backend()
        client.messages.create.return_value = _mock_message(
            ("thinking", "reasoning"), ("tool_use", {"value": 7})
        )

        class _Schema:
            def __init__(self, value):
                self.value = value

            @staticmethod
            def model_json_schema():
                return {"type": "object"}

        assert (
            backend.parse(
                model="claude-sonnet-4-6",
                messages=[{"role": "user", "content": "hi"}],
                response_format=_Schema,
            ).value
            == 7
        )

    def test_raises_when_no_structured_output_block_is_present(self):
        backend, client = _make_bedrock_backend()
        client.messages.create.return_value = _mock_message(("thinking", "x"), ("text", "prose"))
        with pytest.raises(ValueError, match="no structured_output"):
            backend.parse(
                model="claude-sonnet-4-6",
                messages=[{"role": "user", "content": "hi"}],
                response_format=MagicMock(model_json_schema=dict),
            )

    def test_uses_the_translated_model_id(self):
        backend, client = _make_bedrock_backend()
        client.messages.create.return_value = _mock_message(("tool_use", {}))
        backend.parse(
            model="claude-sonnet-4-6",
            messages=[{"role": "user", "content": "hi"}],
            response_format=MagicMock(model_json_schema=dict),
        )
        assert client.messages.create.call_args.kwargs["model"] == "us.anthropic.claude-sonnet-4-6"


class TestBedrockConfigured:
    def test_requires_both_the_flag_and_credentials(self, monkeypatch):
        monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
        with patch("aido.research.backends._aws_credentials_available", return_value=True):
            assert bedrock_configured() is True

    def test_flag_without_credentials_is_not_configured(self, monkeypatch):
        monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
        with patch("aido.research.backends._aws_credentials_available", return_value=False):
            assert bedrock_configured() is False

    def test_credentials_without_the_flag_are_not_configured(self, monkeypatch):
        """Ambient AWS access must never authorize a metered route on its own."""
        monkeypatch.delenv("CLAUDE_CODE_USE_BEDROCK", raising=False)
        with patch("aido.research.backends._aws_credentials_available", return_value=True):
            assert bedrock_configured() is False

    def test_a_falsy_flag_value_is_not_configured(self, monkeypatch):
        monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "0")
        with patch("aido.research.backends._aws_credentials_available", return_value=True):
            assert bedrock_configured() is False

    def test_doctor_reports_bedrock_as_configured(self, monkeypatch):
        """Acceptance 1: `aido doctor` must stop being silent about Bedrock."""
        from aido.cmd_validate_backends import backend_configured as cfg

        monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
        with patch("aido.research.backends._aws_credentials_available", return_value=True):
            assert cfg("bedrock") is True

    def test_doctor_reports_bedrock_missing_without_credentials(self, monkeypatch):
        from aido.cmd_validate_backends import backend_configured as cfg

        monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
        with patch("aido.research.backends._aws_credentials_available", return_value=False):
            assert cfg("bedrock") is False

    def test_doctor_lists_bedrock_among_the_backends_it_reports(self, capsys):
        """A hardcoded vertex/foundry pair is how Bedrock stayed invisible."""
        from aido.cmd_doctor import _print_backend_config

        _print_backend_config()
        assert "bedrock" in capsys.readouterr().out


class TestBedrockAutoDetection:
    def test_auto_selects_bedrock_from_the_flag_and_credentials_alone(self, monkeypatch):
        """Acceptance 3: no API key, no Vertex project — Bedrock must still be chosen."""
        monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
        monkeypatch.setenv("AIDO_MACHINE_ID", "metered-4.example.test")
        with (
            patch("aido.research.backends._aws_credentials_available", return_value=True),
            patch("anthropic.AnthropicBedrock"),
        ):
            backend = make_backend(BackendConfig(backend="auto"))
        assert isinstance(backend, _BedrockBackend)

    def test_api_backend_upgrades_to_bedrock_when_no_key_is_present(self, monkeypatch):
        """configs/research_quick_api.yaml sets `backend: api` — it must not fail here."""
        monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
        monkeypatch.setenv("AIDO_MACHINE_ID", "metered-4.example.test")
        with (
            patch("aido.research.backends._aws_credentials_available", return_value=True),
            patch("anthropic.AnthropicBedrock"),
        ):
            backend = make_backend(BackendConfig(backend="api"))
        assert isinstance(backend, _BedrockBackend)

    def test_explicit_bedrock_backend_name_is_honoured(self, monkeypatch):
        monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
        monkeypatch.setenv("AIDO_MACHINE_ID", "metered-4.example.test")
        with patch("anthropic.AnthropicBedrock"):
            backend = make_backend(BackendConfig(backend="bedrock"))
        assert isinstance(backend, _BedrockBackend)

    def test_env_var_selects_bedrock(self, monkeypatch):
        monkeypatch.setenv("AIDO_CLAUDE_BACKEND", "bedrock")
        monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
        monkeypatch.setenv("AIDO_MACHINE_ID", "metered-4.example.test")
        with patch("anthropic.AnthropicBedrock"):
            backend = make_backend(BackendConfig(backend="cc_agent"))
        assert isinstance(backend, _BedrockBackend)

    def test_auto_without_the_flag_does_not_select_bedrock(self, monkeypatch):
        monkeypatch.delenv("CLAUDE_CODE_USE_BEDROCK", raising=False)
        with patch("aido.research.backends._aws_credentials_available", return_value=True):
            backend = make_backend(BackendConfig(backend="auto"))
        assert isinstance(backend, CLIBridgeBackend)

    def test_auto_without_credentials_falls_through_to_the_cli_bridge(self, monkeypatch):
        monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
        with patch("aido.research.backends._aws_credentials_available", return_value=False):
            backend = make_backend(BackendConfig(backend="auto"))
        assert isinstance(backend, CLIBridgeBackend)

    def test_a_foundry_key_still_wins_over_bedrock(self, monkeypatch):
        """Existing key-based machines must keep their current selection."""
        monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
        monkeypatch.setenv("CLAUDE_CODE_USE_FOUNDRY", "1")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", "foundry-key")
        monkeypatch.setenv("AIDO_MACHINE_ID", "metered-4.example.test")
        with (
            patch("aido.research.backends._aws_credentials_available", return_value=True),
            patch("anthropic.Anthropic"),
        ):
            backend = make_backend(BackendConfig(backend="auto"))
        assert isinstance(backend, _APIBackend)

    def test_a_vertex_project_still_wins_over_bedrock(self, monkeypatch):
        from aido.research.backends import _VertexBackend

        monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
        monkeypatch.setenv("ANTHROPIC_VERTEX_PROJECT_ID", "gcp-project")
        monkeypatch.setenv("AIDO_MACHINE_ID", "metered-4.example.test")
        with (
            patch("aido.research.backends._aws_credentials_available", return_value=True),
            patch("anthropic.AnthropicVertex"),
        ):
            backend = make_backend(BackendConfig(backend="auto"))
        assert isinstance(backend, _VertexBackend)


class TestAwsCredentialsAvailable:
    def test_uses_the_credential_chain_not_env_vars(self, monkeypatch):
        """On SageMaker there is no AWS_ACCESS_KEY_ID — creds come from a container role.

        An env-var probe would report "unavailable" on exactly the machine Bedrock is for.
        """
        from aido.research.backends import _aws_credentials_available

        monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
        monkeypatch.delenv("AWS_SECRET_ACCESS_KEY", raising=False)
        with patch("botocore.session.get_session") as mock_get:
            mock_get.return_value.get_credentials.return_value = MagicMock()
            assert _aws_credentials_available() is True

    def test_returns_false_when_the_chain_is_empty(self):
        from aido.research.backends import _aws_credentials_available

        with patch("botocore.session.get_session") as mock_get:
            mock_get.return_value.get_credentials.return_value = None
            assert _aws_credentials_available() is False

    def test_returns_false_rather_than_raising_on_a_chain_error(self):
        """Auto-detection must be able to fall through to another backend."""
        from aido.research.backends import _aws_credentials_available

        with patch("botocore.session.get_session", side_effect=RuntimeError("no config")):
            assert _aws_credentials_available() is False


class TestBedrockIntrospection:
    def test_introspection_builds_a_bedrock_shell_without_a_client(self):
        from aido.research.backends import make_backend_introspection

        backend = make_backend_introspection("_BedrockBackend")
        assert isinstance(backend, _BedrockBackend)
        assert backend.supports_web_search is False

    def test_config_explain_resolves_the_bedrock_alias(self):
        from aido.cmd_config import _resolve_backend_instance

        assert isinstance(_resolve_backend_instance("bedrock"), _BedrockBackend)
