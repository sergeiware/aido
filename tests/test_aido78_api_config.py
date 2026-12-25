"""Tests for TASK-0: claude_api YAML config block.

Verifies ClaudeApiThinkingConfig, ClaudeApiConfig dataclasses,
api_budget_tokens/api_max_tokens threading through _call_with_api_backend
and _retry_claude_call, and YAML deserialization via load_research_config.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from aido.nodes.common import _EFFORT_TO_BUDGET, _call_with_api_backend, _retry_claude_call
from aido.research_config import (
    ClaudeApiConfig,
    ClaudeApiThinkingConfig,
    ResearchConfig,
    load_research_config,
)

# ---------------------------------------------------------------------------
# Helper: mock Anthropic API message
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


def _make_api_backend(text="ok"):
    backend = MagicMock()
    backend.supports_thinking = True
    backend.create.return_value = _mock_api_message(text)
    return backend


# ---------------------------------------------------------------------------
# TestClaudeApiThinkingConfig
# ---------------------------------------------------------------------------


class TestClaudeApiThinkingConfig:
    def test_given_defaults_when_constructed_then_all_zero(self):
        cfg = ClaudeApiThinkingConfig()
        assert cfg.craft_prompt == 0
        assert cfg.search_prompt == 0
        assert cfg.researcher == 0
        assert cfg.synthesis == 0
        assert cfg.gap_analysis == 0
        assert cfg.summarize_history == 0

    def test_given_explicit_values_when_constructed_then_fields_set(self):
        cfg = ClaudeApiThinkingConfig(researcher=8000, synthesis=10000)
        assert cfg.researcher == 8000
        assert cfg.synthesis == 10000
        assert cfg.craft_prompt == 0


# ---------------------------------------------------------------------------
# TestClaudeApiConfig
# ---------------------------------------------------------------------------


class TestClaudeApiConfig:
    def test_given_defaults_when_constructed_then_max_tokens_zero_and_thinking_all_zero(self):
        cfg = ClaudeApiConfig()
        assert cfg.max_tokens == 0
        assert cfg.thinking.researcher == 0
        assert cfg.thinking.synthesis == 0

    def test_given_dict_when_deserialized_then_fields_match(self):
        raw = {"max_tokens": 16000, "thinking": {"researcher": 8000, "synthesis": 10000}}
        cfg = ClaudeApiConfig(
            max_tokens=raw["max_tokens"],
            thinking=ClaudeApiThinkingConfig(**raw["thinking"]),
        )
        assert cfg.max_tokens == 16000
        assert cfg.thinking.researcher == 8000
        assert cfg.thinking.synthesis == 10000
        assert cfg.thinking.craft_prompt == 0


# ---------------------------------------------------------------------------
# TestCallWithApiBackendApiConfig
# ---------------------------------------------------------------------------


class TestCallWithApiBackendApiConfig:
    def test_given_api_budget_tokens_when_effort_empty_then_budget_is_api_value(self):
        backend = _make_api_backend("result")
        _call_with_api_backend(backend, "opus", "prompt", api_budget_tokens=8000, effort="")
        call_kwargs = backend.create.call_args.kwargs
        assert call_kwargs["thinking"] == {"type": "enabled", "budget_tokens": 8000}

    def test_given_api_budget_tokens_when_effort_medium_then_api_wins(self):
        backend = _make_api_backend("result")
        _call_with_api_backend(backend, "opus", "prompt", api_budget_tokens=8000, effort="medium")
        call_kwargs = backend.create.call_args.kwargs
        assert call_kwargs["thinking"]["budget_tokens"] == 8000
        assert call_kwargs["thinking"]["budget_tokens"] != _EFFORT_TO_BUDGET["medium"]

    def test_given_api_budget_zero_when_effort_medium_then_falls_back_to_effort(self):
        backend = _make_api_backend("result")
        _call_with_api_backend(backend, "opus", "prompt", api_budget_tokens=0, effort="medium")
        call_kwargs = backend.create.call_args.kwargs
        assert call_kwargs["thinking"]["budget_tokens"] == _EFFORT_TO_BUDGET["medium"]

    def test_given_api_max_tokens_when_set_then_backend_receives_it(self):
        backend = _make_api_backend("result")
        _call_with_api_backend(backend, "opus", "prompt", api_max_tokens=16000)
        call_kwargs = backend.create.call_args.kwargs
        assert call_kwargs["max_tokens"] == 16000

    def test_given_api_max_tokens_zero_when_default_then_uses_8192(self):
        backend = _make_api_backend("result")
        _call_with_api_backend(backend, "opus", "prompt", api_max_tokens=0)
        call_kwargs = backend.create.call_args.kwargs
        assert call_kwargs["max_tokens"] == 8192


# ---------------------------------------------------------------------------
# TestRetryClaudeCallApiConfigThread
# ---------------------------------------------------------------------------


class TestRetryClaudeCallApiConfigThread:
    def test_given_api_params_when_api_backend_then_threaded_to_create(self):
        backend = _make_api_backend("threaded result")
        resp = _retry_claude_call(
            ["opus"],
            "prompt",
            node_name="test_thread",
            retries=0,
            backend=backend,
            api_budget_tokens=12000,
            api_max_tokens=20000,
        )
        assert resp.success is True
        call_kwargs = backend.create.call_args.kwargs
        assert call_kwargs["thinking"]["budget_tokens"] == 12000
        assert call_kwargs["max_tokens"] == 20000

    def test_given_api_params_when_cc_agent_then_silently_ignored(self):
        with patch("aido.nodes.common._research_config.invoke_with_fallback") as mock_fallback:
            from aido.cli_backends import CLIResponse

            mock_fallback.return_value = CLIResponse(
                content="cc result", model="sonnet", backend="cc_agent", success=True
            )
            resp = _retry_claude_call(
                ["sonnet"],
                "prompt",
                node_name="test_cc",
                retries=0,
                api_budget_tokens=8000,
                api_max_tokens=16000,
            )
        assert resp.success is True
        assert resp.content == "cc result"
        assert mock_fallback.called


# ---------------------------------------------------------------------------
# TestResearchConfigClaudeApi
# ---------------------------------------------------------------------------


class TestResearchConfigClaudeApi:
    def test_given_thorough_yaml_when_loaded_then_max_tokens_correct(self):
        cfg = load_research_config("configs/research_thorough.yaml")
        assert cfg.claude_api.max_tokens == 16000

    def test_given_thorough_yaml_when_loaded_then_researcher_budget_correct(self):
        cfg = load_research_config("configs/research_thorough.yaml")
        assert cfg.claude_api.thinking.researcher == 8000

    def test_given_no_claude_api_block_when_loaded_then_all_zeros(self):
        cfg = load_research_config("configs/research_normal.yaml")
        assert cfg.claude_api.max_tokens == 0
        assert cfg.claude_api.thinking.researcher == 0
        assert cfg.claude_api.thinking.synthesis == 0

    def test_given_from_dict_with_claude_api_when_deserialized_then_round_trips(self):
        original = ResearchConfig()
        original.claude_api = ClaudeApiConfig(
            max_tokens=24000,
            thinking=ClaudeApiThinkingConfig(researcher=14000, synthesis=18000),
        )
        d = original.to_dict()
        restored = ResearchConfig.from_dict(d)
        assert restored.claude_api.max_tokens == 24000
        assert restored.claude_api.thinking.researcher == 14000
        assert restored.claude_api.thinking.synthesis == 18000

    def test_given_from_dict_without_claude_api_when_deserialized_then_defaults(self):
        d = {"mode": "solo"}
        cfg = ResearchConfig.from_dict(d)
        assert cfg.claude_api.max_tokens == 0
        assert cfg.claude_api.thinking.craft_prompt == 0
