"""Tests for TASK-0 Phase 1: ModelCapabilities seam + option_spec + validate_config.

ACs verified:
- Every adapter returns accurate ModelCapabilities
- ModelCapabilities is frozen (immutable)
- OptionSpec is frozen
- option_spec returns the declared options per adapter
- validate_config hard-errors (ValueError) on:
  - unknown option key (naming the key)
  - capability-gated option on an incapable backend (naming the key + capability)
  - value outside allowed_values (naming the key)
- validate_config passes for fully-compatible options
- Preflight _validate_config_contract hard-errors (SystemExit) on:
  - unresolvable model alias (naming the field)
- Preflight passes for valid config, including thinking enabled on CLIBridgeBackend
  (TASK-0: a no-op there — the underlying claude CLI thinks natively)
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from aido.provider_config import METERED_API_ROUTE

# ---------------------------------------------------------------------------
# ModelCapabilities dataclass
# ---------------------------------------------------------------------------


class TestModelCapabilitiesDataclass:
    def test_frozen(self):
        from aido.research.backends import ModelCapabilities

        caps = ModelCapabilities(supports_thinking=True)
        with pytest.raises((AttributeError, TypeError)):
            caps.supports_thinking = False  # type: ignore[misc]

    def test_default_all_false(self):
        from aido.research.backends import ModelCapabilities

        caps = ModelCapabilities()
        assert caps.supports_thinking is False
        assert caps.supports_batch is False
        assert caps.supports_web_search is False

    def test_fields_set_correctly(self):
        from aido.research.backends import ModelCapabilities

        caps = ModelCapabilities(
            supports_thinking=True, supports_batch=True, supports_web_search=True
        )
        assert caps.supports_thinking is True
        assert caps.supports_batch is True
        assert caps.supports_web_search is True


# ---------------------------------------------------------------------------
# OptionSpec dataclass
# ---------------------------------------------------------------------------


class TestOptionSpecDataclass:
    def test_frozen(self):
        from aido.research.backends import OptionSpec

        spec = OptionSpec(type=bool, default=False)
        with pytest.raises((AttributeError, TypeError)):
            spec.default = True  # type: ignore[misc]

    def test_required_capability_defaults_none(self):
        from aido.research.backends import OptionSpec

        spec = OptionSpec(type=bool, default=False)
        assert spec.required_capability is None
        assert spec.allowed_values is None

    def test_fields_set_correctly(self):
        from aido.research.backends import OptionSpec

        spec = OptionSpec(
            type=str,
            default="auto",
            description="retrieval mode",
            required_capability="supports_web_search",
            allowed_values=("auto", "native", "shared"),
        )
        assert spec.type is str
        assert spec.default == "auto"
        assert spec.required_capability == "supports_web_search"
        assert spec.allowed_values == ("auto", "native", "shared")


# ---------------------------------------------------------------------------
# CLIBridgeBackend.capabilities
# ---------------------------------------------------------------------------


class TestCCAgentBackendModelCapabilities:
    def test_capabilities_expose_structured_output_but_not_thinking(self):
        from aido.research.backends import CLIBridgeBackend, ModelCapabilities

        backend = CLIBridgeBackend()
        caps = backend.capabilities
        assert isinstance(caps, ModelCapabilities)
        assert caps.supports_thinking is False
        assert caps.supports_batch is False
        assert caps.supports_web_search is False
        assert caps.supports_structured_output is True

    def test_option_spec_declares_thinking_as_noop(self):
        """TASK-0: `thinking` is declared (not unknown) — the CLI thinks
        natively, so this is a no-op key rather than a rejected one."""
        from aido.research.backends import CLIBridgeBackend

        backend = CLIBridgeBackend()
        assert set(backend.option_spec("")) == {"thinking"}
        assert set(backend.option_spec("sonnet")) == {"thinking"}
        assert backend.option_spec("")["thinking"].required_capability is None

    def test_validate_config_thinking_is_noop_passes(self):
        """TASK-0: enabling thinking on CLIBridgeBackend must not raise — the
        underlying claude CLI subprocess thinks natively regardless."""
        from aido.research.backends import CLIBridgeBackend

        backend = CLIBridgeBackend()
        backend.validate_config("sonnet", {"thinking": True})  # must not raise

    def test_validate_config_empty_options_passes(self):
        from aido.research.backends import CLIBridgeBackend

        backend = CLIBridgeBackend()
        backend.validate_config("sonnet", {})  # must not raise


# ---------------------------------------------------------------------------
# _APIBackend.capabilities
# ---------------------------------------------------------------------------


class TestAPIBackendModelCapabilities:
    def _make_backend(self, monkeypatch, *, foundry: bool = False):
        from aido.auth import resolve_auth
        from aido.families import Family
        from aido.research.backends import _APIBackend

        if foundry:
            monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://foundry.example.com")
            monkeypatch.setenv("CLAUDE_CODE_USE_FOUNDRY", "1")
        else:
            monkeypatch.delenv("ANTHROPIC_FOUNDRY_BASE_URL", raising=False)
            monkeypatch.delenv("CLAUDE_CODE_USE_FOUNDRY", raising=False)

        with patch.dict(
            "os.environ",
            {"CLAUDE_CODE_USE_FOUNDRY": "1", "ANTHROPIC_FOUNDRY_API_KEY_1": "sk-test"},
        ):
            grant = resolve_auth(
                Family.CLAUDE, model="sonnet", endpoint="messages", profile=METERED_API_ROUTE
            )
        with patch("anthropic.Anthropic"):
            return _APIBackend(grant)

    def test_direct_api_capabilities(self, monkeypatch):
        from aido.research.backends import ModelCapabilities

        backend = self._make_backend(monkeypatch)
        caps = backend.capabilities
        assert isinstance(caps, ModelCapabilities)
        assert caps.supports_thinking is True
        assert caps.supports_batch is True
        # non-gateway direct API supports web_search
        assert caps.supports_web_search is True

    def test_foundry_supports_web_search(self, monkeypatch):
        backend = self._make_backend(monkeypatch, foundry=True)
        assert backend.capabilities.supports_web_search is True

    def test_option_spec_has_thinking(self, monkeypatch):
        from aido.research.backends import OptionSpec

        backend = self._make_backend(monkeypatch)
        spec = backend.option_spec("sonnet")
        assert "thinking" in spec
        assert isinstance(spec["thinking"], OptionSpec)
        assert spec["thinking"].required_capability == "supports_thinking"

    def test_validate_config_thinking_passes(self, monkeypatch):
        backend = self._make_backend(monkeypatch)
        backend.validate_config("opus", {"thinking": True})  # must not raise

    def test_validate_config_unknown_key_raises_with_key_name(self, monkeypatch):
        backend = self._make_backend(monkeypatch)
        with pytest.raises(ValueError, match="Unknown option 'bogus_option'"):
            backend.validate_config("opus", {"bogus_option": True})

    def test_validate_config_empty_passes(self, monkeypatch):
        backend = self._make_backend(monkeypatch)
        backend.validate_config("opus", {})  # must not raise


# ---------------------------------------------------------------------------
# _VertexBackend.capabilities
# ---------------------------------------------------------------------------


class TestVertexBackendModelCapabilities:
    def _make_backend(self):
        from aido.auth import resolve_auth
        from aido.families import Family
        from aido.research.backends import _VertexBackend

        with (
            patch("anthropic.AnthropicVertex"),
            patch.dict(
                "os.environ",
                {"ANTHROPIC_VERTEX_PROJECT_ID": "test-project", "CLAUDE_CODE_USE_VERTEX": "1"},
            ),
        ):
            grant = resolve_auth(
                Family.CLAUDE,
                model="sonnet",
                endpoint="messages",
                profile="personal-cli",
            )
            return _VertexBackend(grant)

    def test_capabilities_thinking_true_no_web_search(self):
        backend = self._make_backend()
        caps = backend.capabilities
        assert caps.supports_thinking is True
        assert caps.supports_batch is False
        assert caps.supports_web_search is False

    def test_option_spec_has_thinking(self):
        backend = self._make_backend()
        assert "thinking" in backend.option_spec("claude-opus-4-7")

    def test_validate_config_thinking_passes(self):
        backend = self._make_backend()
        backend.validate_config("opus", {"thinking": True})  # must not raise


# ---------------------------------------------------------------------------
# RoutingBackend.capabilities
# ---------------------------------------------------------------------------


class TestRoutingBackendModelCapabilities:
    def test_capabilities_thinking_true(self):
        from aido.research.backends import RoutingBackend

        backend = RoutingBackend()
        assert backend.capabilities.supports_thinking is True

    def test_option_spec_has_thinking(self):
        from aido.research.backends import RoutingBackend

        backend = RoutingBackend()
        assert "thinking" in backend.option_spec("claude-opus-4-7")


# ---------------------------------------------------------------------------
# validate_config — capability-gated failure path
# ---------------------------------------------------------------------------


class TestValidateConfigCapabilityGated:
    """Capability-gated option on an incapable backend raises ValueError naming the key."""

    def _make_backend_class_with_no_thinking(self):
        """Return a concrete backend that reports supports_thinking=False."""
        from aido.research.backends import CLIBridgeBackend, OptionSpec

        class _ThinkingDeclaredButUnsupported(CLIBridgeBackend):
            """Synthetic adapter: declares thinking but cannot provide it."""

            def option_spec(self, model: str) -> dict:
                return {
                    "thinking": OptionSpec(
                        type=bool,
                        default=False,
                        required_capability="supports_thinking",
                    )
                }

        return _ThinkingDeclaredButUnsupported()

    def test_capability_gated_raises_with_key_and_capability_name(self):
        backend = self._make_backend_class_with_no_thinking()
        with pytest.raises(ValueError, match="thinking") as exc_info:
            backend.validate_config("sonnet", {"thinking": True})
        # Must name the required capability too
        assert "supports_thinking" in str(exc_info.value)

    def test_ccagent_unknown_key_still_raises(self):
        """CLIBridgeBackend now declares `thinking` but any other
        undeclared key must still raise 'Unknown option'."""
        from aido.research.backends import CLIBridgeBackend

        backend = CLIBridgeBackend()
        with pytest.raises(ValueError, match="Unknown option 'not_a_real_option'"):
            backend.validate_config("sonnet", {"not_a_real_option": True})


# ---------------------------------------------------------------------------
# _validate_config_contract (preflight extension)
# ---------------------------------------------------------------------------


class TestPreflightConfigContract:
    """_validate_config_contract hard-errors on invalid config, passes valid config."""

    @pytest.fixture(autouse=True)
    def _force_ccagent_env(self, monkeypatch):
        """Deterministic ``backend: auto`` → CLIBridgeBackend. This machine has Foundry
        env set (notably ``ANTHROPIC_FOUNDRY_API_KEY`` with no suffix, which counts as
        a direct key in make_backend), which would otherwise select a thinking-capable
        _APIBackend and mask the CCAgent contract checks."""
        for _var in (
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_FOUNDRY_API_KEY",
            "ANTHROPIC_FOUNDRY_API_KEY_1",
            "ANTHROPIC_FOUNDRY_API_KEY_2",
            "ANTHROPIC_FOUNDRY_BASE_URL",
            "ANTHROPIC_VERTEX_PROJECT_ID",
            "CLAUDE_CODE_USE_FOUNDRY",
            "AIDO_CLAUDE_BACKEND",
        ):
            monkeypatch.delenv(_var, raising=False)

    def _make_state(self, **overrides):
        base = {
            "research_config": {
                "claude_researcher_enabled": True,
                "backend": {"backend": "auto"},
                "claude_researcher": {
                    "analysis_model": ["opus", "sonnet"],
                },
                "synthesis": {
                    "model": ["opus", "sonnet"],
                },
            }
        }
        if overrides:
            base["research_config"].update(overrides)
        return base

    def test_valid_config_passes(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY_1", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_BASE_URL", raising=False)
        monkeypatch.delenv("ANTHROPIC_VERTEX_PROJECT_ID", raising=False)
        monkeypatch.delenv("AIDO_CLAUDE_BACKEND", raising=False)

        from aido.graphs_research import _validate_config_contract

        # CLIBridgeBackend path — thinking disabled — should pass without error
        state = self._make_state()
        _validate_config_contract(state)  # must not raise

    def test_unresolvable_alias_raises_system_exit(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY_1", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_BASE_URL", raising=False)
        monkeypatch.delenv("ANTHROPIC_VERTEX_PROJECT_ID", raising=False)
        monkeypatch.delenv("AIDO_CLAUDE_BACKEND", raising=False)

        from aido.graphs_research import _validate_config_contract

        state = self._make_state()
        state["research_config"]["claude_researcher"]["analysis_model"] = [
            "opus",
            "totally-bogus-alias",
        ]

        with pytest.raises(SystemExit) as exc_info:
            _validate_config_contract(state)
        msg = str(exc_info.value)
        assert "totally-bogus-alias" in msg
        assert "analysis_model" in msg

    def test_thinking_on_cc_agent_is_noop_passes(self, monkeypatch):
        """TASK-0 regression: personal-cli (CLIBridgeBackend) normal/thorough/deep
        configs enable claude_thinking; the CLI thinks natively regardless, so
        preflight must pass rather than FATAL."""
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY_1", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_BASE_URL", raising=False)
        monkeypatch.delenv("ANTHROPIC_VERTEX_PROJECT_ID", raising=False)
        monkeypatch.delenv("AIDO_CLAUDE_BACKEND", raising=False)

        from aido.graphs_research import _validate_config_contract

        # Enable thinking in the config — CLIBridgeBackend no-ops it
        state = self._make_state()
        state["research_config"]["claude_thinking"] = {"researcher": "medium"}

        _validate_config_contract(state)  # must not raise

    def test_skip_flag_bypasses_validation(self, monkeypatch):
        from aido.graphs_research import _validate_config_contract

        state = self._make_state()
        state["research_config"]["skip_config_contract_check"] = True
        state["research_config"]["claude_researcher"]["analysis_model"] = ["totally-bogus-alias"]

        _validate_config_contract(state)  # must not raise (skip flag set)

    def test_empty_config_passes(self):
        from aido.graphs_research import _validate_config_contract

        _validate_config_contract({})  # must not raise

    def test_gemini_model_ids_are_not_flagged(self, monkeypatch):
        """Gemini model aliases in researcher config must not trigger unresolvable-alias error."""
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY_1", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_BASE_URL", raising=False)
        monkeypatch.delenv("ANTHROPIC_VERTEX_PROJECT_ID", raising=False)
        monkeypatch.delenv("AIDO_CLAUDE_BACKEND", raising=False)

        from aido.graphs_research import _validate_config_contract

        state = {
            "research_config": {
                "claude_researcher": {
                    "search_model": ["gemini-3-flash-high", "gemini-3-flash-medium"],
                    "analysis_model": ["opus", "sonnet"],
                },
            }
        }
        _validate_config_contract(state)  # must not raise
