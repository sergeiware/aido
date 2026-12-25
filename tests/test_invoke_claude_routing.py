"""Tests for invoke_claude registry-driven backend routing (TASK-0 T-04).

invoke_claude routes only registered Foundry-served models through the shared
transport registry.  The route is authorized before the Foundry transport is
constructed; unknown model names never receive a substring-based exception.
"""

from unittest.mock import patch

import pytest

from aido.auth import CallTarget, MeteredBillingHazardError, Operation
from aido.backends.turn import TurnResponse
from aido.cli_backends import invoke_claude
from aido.families import Family


def _successful_turn(model: str) -> TurnResponse:
    return TurnResponse("answer", model, Family.CLAUDE, "claude-code", True)


class TestInvokeClaudeRoutesToFoundry:
    def _configure_enterprise_foundry(self, monkeypatch):
        monkeypatch.setenv("AIDO_MACHINE_ID", "metered-1.example.test")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", "test-foundry-key")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://foundry.example.com")

    @patch("aido.cli_backends._authorized_invoke")
    def test_haiku_full_id_delegates_without_inline_foundry_routing(self, mock_invoke, monkeypatch):
        self._configure_enterprise_foundry(monkeypatch)
        mock_invoke.return_value = _successful_turn("claude-haiku-4-5-20251001")
        response = invoke_claude("hi", model="claude-haiku-4-5-20251001")
        assert response.success
        assert mock_invoke.call_args.args[0] == CallTarget(
            Family.CLAUDE,
            Operation.GENERAL,
            "claude-haiku-4-5-20251001",
            "messages",
        )

    @patch("aido.cli_backends._authorized_invoke")
    def test_haiku_short_id_delegates_without_inline_foundry_routing(
        self, mock_invoke, monkeypatch
    ):
        self._configure_enterprise_foundry(monkeypatch)
        mock_invoke.return_value = _successful_turn("claude-haiku-4-5")
        invoke_claude("hi", model="claude-haiku-4-5")
        assert mock_invoke.call_args.args[0] == CallTarget(
            Family.CLAUDE, Operation.GENERAL, "claude-haiku-4-5", "messages"
        )

    @patch("aido.cli_backends._authorized_invoke")
    def test_unknown_model_delegates_without_inline_route_selection(self, mock_invoke, monkeypatch):
        self._configure_enterprise_foundry(monkeypatch)
        mock_invoke.return_value = _successful_turn("claude-haiku-9-9-future")
        invoke_claude("hi", model="claude-haiku-9-9-future")
        assert mock_invoke.call_args.args[0] == CallTarget(
            Family.CLAUDE, Operation.GENERAL, "claude-haiku-9-9-future", "messages"
        )

    @patch("aido.cli_backends._authorized_invoke")
    def test_multi_turn_request_is_delegated_without_inline_foundry_selection(
        self, mock_invoke, monkeypatch
    ):
        self._configure_enterprise_foundry(monkeypatch)
        mock_invoke.return_value = _successful_turn("claude-haiku-4-5")
        invoke_claude("hi", model="claude-haiku-4-5", max_turns=2)
        assert mock_invoke.call_args.args[1].max_turns == 2

    def test_personal_cli_refuses_foundry_credentials(self, monkeypatch):
        monkeypatch.setenv("AIDO_MACHINE_ID", "subscription-1.example.test")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", "test-foundry-key")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://foundry.example.com")
        with pytest.raises(MeteredBillingHazardError):
            invoke_claude("hi", model="claude-haiku-4-5")


class TestInvokeClaudeDelegation:
    @patch("aido.cli_backends._authorized_invoke")
    def test_opus_4_8_delegates_to_authorized_invoke(self, mock_invoke):
        mock_invoke.return_value = _successful_turn("claude-opus-4-8")
        resp = invoke_claude("hi", model="claude-opus-4-8")
        assert resp.backend == "claude-code"
        assert mock_invoke.call_args.args[0] == CallTarget(
            Family.CLAUDE, Operation.GENERAL, "claude-opus-4-8", "messages"
        )

    @patch("aido.cli_backends._authorized_invoke")
    def test_sonnet_delegates_to_authorized_invoke(self, mock_invoke):
        mock_invoke.return_value = _successful_turn("claude-sonnet-4-6")
        invoke_claude("hi", model="claude-sonnet-4-6")
        assert mock_invoke.call_args.args[0] == CallTarget(
            Family.CLAUDE, Operation.GENERAL, "claude-sonnet-4-6", "messages"
        )

    @patch("aido.cli_backends._authorized_invoke")
    def test_haiku_delegates_to_authorized_invoke(self, mock_invoke):
        mock_invoke.return_value = _successful_turn("claude-haiku-4-5")
        invoke_claude("hi", model="claude-haiku-4-5")
        assert mock_invoke.call_args.args[0] == CallTarget(
            Family.CLAUDE, Operation.GENERAL, "claude-haiku-4-5", "messages"
        )

    @patch("aido.cli_backends._authorized_invoke")
    def test_default_model_delegates_to_authorized_invoke(self, mock_invoke):
        mock_invoke.return_value = _successful_turn("sonnet")
        invoke_claude("hi")
        assert mock_invoke.call_args.args[0] == CallTarget(
            Family.CLAUDE, Operation.GENERAL, "sonnet", "messages"
        )


@pytest.fixture(autouse=True)
def _configured_billing_policy(configured_machine_profiles):
    """Tests select a billing policy explicitly rather than relying on host names."""
