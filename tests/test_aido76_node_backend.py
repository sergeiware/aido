"""Tests for TASK-0: core research node make_backend() migration.

Verifies that _retry_claude_call routes to _APIBackend when backend.supports_thinking
is True, and falls through to CC Agent path otherwise.  Also tests the
_call_with_api_backend helper and resolve_claude_model alias resolution.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from aido.nodes.common import _EFFORT_TO_BUDGET, _call_with_api_backend, _retry_claude_call
from aido.research.backends import CLIBridgeBackend, resolve_claude_model


@pytest.fixture(autouse=True)
def _clear_model_alias_env(monkeypatch):
    """Hermetic alias resolution: this machine pins ANTHROPIC_DEFAULT_*_MODEL in the
    environment (e.g. sonnet→claude-sonnet-5), which would otherwise override the
    built-in aliases these tests assert. Tests that want an override set it themselves.
    """
    for _var in (
        "ANTHROPIC_DEFAULT_OPUS_MODEL",
        "ANTHROPIC_DEFAULT_SONNET_MODEL",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL",
    ):
        monkeypatch.delenv(_var, raising=False)


# ---------------------------------------------------------------------------
# resolve_claude_model
# ---------------------------------------------------------------------------


class TestResolveClaudeModel:
    def test_opus_resolves_to_api_id(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_DEFAULT_OPUS_MODEL", raising=False)
        assert resolve_claude_model("opus") == "claude-opus-4-7"

    def test_sonnet_resolves_to_api_id(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_DEFAULT_SONNET_MODEL", raising=False)
        assert resolve_claude_model("sonnet") == "claude-sonnet-4-6"

    def test_haiku_resolves_to_api_id(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_DEFAULT_HAIKU_MODEL", raising=False)
        assert resolve_claude_model("haiku") == "claude-haiku-4-5-20251001"

    def test_full_id_returned_unchanged(self):
        assert resolve_claude_model("claude-opus-4-7") == "claude-opus-4-7"

    def test_unknown_alias_returned_unchanged(self):
        assert resolve_claude_model("my-custom-model") == "my-custom-model"

    def test_case_insensitive(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_DEFAULT_OPUS_MODEL", raising=False)
        monkeypatch.delenv("ANTHROPIC_DEFAULT_SONNET_MODEL", raising=False)
        assert resolve_claude_model("Opus") == "claude-opus-4-7"
        assert resolve_claude_model("SONNET") == "claude-sonnet-4-6"


# ---------------------------------------------------------------------------
# _EFFORT_TO_BUDGET
# ---------------------------------------------------------------------------


class TestEffortToBudget:
    def test_low_budget(self):
        assert _EFFORT_TO_BUDGET["low"] == 1024

    def test_medium_budget(self):
        assert _EFFORT_TO_BUDGET["medium"] == 4096

    def test_high_budget(self):
        assert _EFFORT_TO_BUDGET["high"] == 8192

    def test_max_budget(self):
        assert _EFFORT_TO_BUDGET["max"] == 16384


# ---------------------------------------------------------------------------
# _call_with_api_backend
# ---------------------------------------------------------------------------


def _mock_api_message(text: str = "API response"):
    msg = MagicMock()
    block = MagicMock()
    block.type = "text"
    block.text = text
    msg.content = [block]
    msg.usage = MagicMock(
        input_tokens=100,
        output_tokens=50,
        cache_read_input_tokens=10,
        cache_creation_input_tokens=0,
    )
    return msg


class TestCallWithApiBackend:
    def _make_backend(self, text="hello"):
        backend = MagicMock()
        backend.supports_thinking = True
        backend.create.return_value = _mock_api_message(text)
        return backend

    def test_returns_success_response(self):
        backend = self._make_backend("result text")
        resp = _call_with_api_backend(backend, "opus", "prompt here")
        assert resp.success is True
        assert resp.content == "result text"
        assert resp.backend == "api"

    def test_resolves_model_alias(self):
        backend = self._make_backend()
        _call_with_api_backend(backend, "sonnet", "prompt")
        call_kwargs = backend.create.call_args.kwargs
        assert call_kwargs["model"] == "claude-sonnet-4-6"

    def test_converts_prompt_to_messages(self):
        backend = self._make_backend()
        _call_with_api_backend(backend, "opus", "my prompt")
        call_kwargs = backend.create.call_args.kwargs
        assert call_kwargs["messages"] == [{"role": "user", "content": "my prompt"}]

    def test_injects_thinking_for_medium_effort(self):
        backend = self._make_backend()
        _call_with_api_backend(backend, "opus", "prompt", effort="medium")
        call_kwargs = backend.create.call_args.kwargs
        assert call_kwargs["thinking"] == {"type": "enabled", "budget_tokens": 4096}

    def test_no_thinking_for_empty_effort(self):
        backend = self._make_backend()
        _call_with_api_backend(backend, "opus", "prompt", effort="")
        call_kwargs = backend.create.call_args.kwargs
        assert call_kwargs.get("thinking") is None

    def test_absorbs_max_turns_kwarg(self):
        backend = self._make_backend()
        # Should not raise even with CC Agent-specific kwargs
        resp = _call_with_api_backend(backend, "opus", "prompt", max_turns=4, timeout_s=60)
        assert resp.success is True

    def test_populates_usage_dict(self):
        backend = self._make_backend("text")
        resp = _call_with_api_backend(backend, "opus", "prompt")
        assert resp.usage is not None
        assert resp.usage["input_tokens"] == 100
        assert resp.usage["output_tokens"] == 50

    def test_returns_failure_on_exception(self):
        backend = MagicMock()
        backend.supports_thinking = True
        backend.create.side_effect = RuntimeError("API error")
        resp = _call_with_api_backend(backend, "opus", "prompt")
        assert resp.success is False
        assert "API error" in (resp.error or "")
        assert resp.content == ""

    def test_failure_on_empty_text(self):
        backend = self._make_backend("")  # empty response
        resp = _call_with_api_backend(backend, "opus", "prompt")
        assert resp.success is False


# ---------------------------------------------------------------------------
# _retry_claude_call — API backend path
# ---------------------------------------------------------------------------


class TestRetryClaudeCallApiPath:
    def _make_api_backend(self, text="ok"):
        backend = MagicMock()
        backend.supports_thinking = True
        backend.create.return_value = _mock_api_message(text)
        return backend

    def test_uses_api_path_when_backend_supports_thinking(self):
        backend = self._make_api_backend("api result")
        resp = _retry_claude_call(
            ["opus"],
            "prompt",
            node_name="test_node",
            retries=0,
            backend=backend,
        )
        assert resp.success is True
        assert resp.content == "api result"
        assert resp.backend == "api"

    def test_uses_first_model_in_list(self):
        backend = self._make_api_backend()
        _retry_claude_call(["sonnet", "haiku"], "p", node_name="n", retries=0, backend=backend)
        call_kwargs = backend.create.call_args.kwargs
        assert call_kwargs["model"] == "claude-sonnet-4-6"

    def test_retries_on_failure(self):
        backend = MagicMock()
        backend.supports_thinking = True
        fail_msg = _mock_api_message("")  # empty → failure
        success_msg = _mock_api_message("success on retry")
        backend.create.side_effect = [fail_msg, success_msg]
        resp = _retry_claude_call(["opus"], "p", node_name="n", retries=1, backend=backend)
        assert resp.success is True
        assert resp.content == "success on retry"
        assert backend.create.call_count == 2

    def test_returns_last_failure_after_all_retries(self):
        backend = MagicMock()
        backend.supports_thinking = True
        fail_msg = _mock_api_message("")
        backend.create.return_value = fail_msg
        resp = _retry_claude_call(["opus"], "p", node_name="n", retries=2, backend=backend)
        assert resp.success is False
        assert backend.create.call_count == 3


# ---------------------------------------------------------------------------
# _retry_claude_call — CC Agent fallthrough
# ---------------------------------------------------------------------------


class TestRetryClaudeCallCCAgentPath:
    def test_uses_cc_agent_when_backend_is_cc_agent(self):
        backend = CLIBridgeBackend()
        assert backend.supports_thinking is False

        with patch("aido.nodes.common._research_config.invoke_with_fallback") as mock_fallback:
            from aido.cli_backends import CLIResponse

            mock_fallback.return_value = CLIResponse(
                content="cc result", model="sonnet", backend="cc_agent", success=True
            )
            resp = _retry_claude_call(
                ["sonnet"], "prompt", node_name="n", retries=0, backend=backend
            )

        assert resp.content == "cc result"
        assert mock_fallback.called

    def test_uses_cc_agent_when_no_backend_provided(self):
        with patch("aido.nodes.common._research_config.invoke_with_fallback") as mock_fallback:
            from aido.cli_backends import CLIResponse

            mock_fallback.return_value = CLIResponse(
                content="cc result", model="sonnet", backend="cc_agent", success=True
            )
            resp = _retry_claude_call(["sonnet"], "prompt", node_name="n", retries=0)

        assert resp.content == "cc result"
        assert mock_fallback.called


# ---------------------------------------------------------------------------
# researcher_node — CLIBridgeBackend early-exit (TASK-0 T-1)
# ---------------------------------------------------------------------------


class TestResearcherNodeCCAgentRouting:
    """researcher_node must route to _research_via_cc_agent when CLIBridgeBackend
    is selected (personal-cli solo mode, no API key).  The API tool-use loop
    is skipped entirely — no retrieval mandate, no tool calls tracked."""

    def test_researcher_node_uses_cc_agent_path_when_no_api_key(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY_1", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_BASE_URL", raising=False)
        monkeypatch.delenv("ANTHROPIC_VERTEX_PROJECT_ID", raising=False)
        monkeypatch.delenv("AIDO_CLAUDE_BACKEND", raising=False)

        state = {
            "research_config": {
                "mode": "solo",
                "claude_researcher_enabled": True,
                "backend": {"backend": "auto"},
                "claude_researcher": {
                    "analysis_model": ["sonnet"],
                },
                "retries": {"researcher": 0},
                "timeouts": {"claude_call_s": 30},
            },
            "research_prompt": "test query",
        }

        cc_result = {
            "researcher_draft": "cc draft",
            "research_status_parsed": {},
            "claude_findings": "cc draft",
        }
        with patch(
            "aido.nodes.researcher._research_via_cc_agent", return_value=cc_result
        ) as mock_cc:
            from aido.nodes.researcher import researcher_node

            result = researcher_node(state)

        assert mock_cc.called, "Should have called _research_via_cc_agent for CLIBridgeBackend"
        assert result == cc_result
