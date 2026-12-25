"""Tests for research config loading, overrides, and invoke_with_fallback."""

import os
from unittest.mock import MagicMock, patch

import pytest

from aido.quota_tracker import cli_quota_tracker
from aido.research_config import (
    ClaudeResearcherConfig,
    ContextConfig,
    GeminiResearcherConfig,
    PromptStyleConfig,
    ResearchConfig,
    RetryConfig,
    SynthesisConfig,
    TimeoutConfig,
    _is_model_error,
    _is_quota_error,
    _is_timeout_error,
    invoke_with_fallback,
    load_research_config,
)


@pytest.fixture(autouse=True)
def _reset_quota_tracker():
    """Reset global CLI quota tracker before each test."""
    cli_quota_tracker.reset()
    yield
    cli_quota_tracker.reset()


class TestLoadResearchConfig:
    """Tests for loading research config from YAML."""

    def test_default_config_is_valid(self):
        """Default config loads and has correct structure (not hardcoded values)."""
        cfg = load_research_config()
        assert cfg.mode in ("dual", "solo")
        assert isinstance(cfg.claude_researcher.search_prompt_model, list)
        assert len(cfg.claude_researcher.search_prompt_model) >= 1
        assert isinstance(cfg.claude_researcher.initial_queries, int)
        assert cfg.claude_researcher.initial_queries >= 1
        assert isinstance(cfg.gemini_researcher.model, list)
        assert cfg.gemini_researcher.max_external_iterations >= 0

    def test_all_configs_load_without_error(self, preset_dir):
        """Every research YAML in configs/ must parse into a valid ResearchConfig."""
        for fname in os.listdir(preset_dir):
            if fname.startswith("research_") and fname.endswith(".yaml"):
                cfg = load_research_config(os.path.join(preset_dir, fname))
                assert cfg.mode in ("dual", "solo"), f"{fname}: invalid mode"
                assert cfg.timeouts.claude_call_s > 0, f"{fname}: invalid timeout"
                assert cfg.timeouts.gemini_call_s > 0, f"{fname}: invalid timeout"
                assert cfg.prompt_style.detail_level in ("brief", "standard", "thorough"), fname
                assert cfg.prompt_style.source_format in (
                    "minimal",
                    "structured",
                    "detailed",
                ), fname
                assert cfg.prompt_style.search_breadth in ("narrow", "balanced", "broad"), fname
                assert cfg.prompt_style.citation_mode in (
                    "off",
                    "minimal",
                    "standard",
                    "strict",
                ), fname

    def test_test_fixture_config_has_known_values(self, test_config):
        """Test fixture config has exact values tests depend on."""
        assert test_config.mode == "dual"
        assert test_config.claude_researcher.initial_queries == 2
        assert test_config.claude_researcher.search_model == ["gemini-3-flash-low", "gemini-3-pro"]
        assert test_config.gemini_researcher.model == ["gemini-3-flash-low", "gemini-3-pro"]
        assert test_config.gemini_researcher.max_external_iterations == 1
        assert test_config.timeouts.claude_call_s == 30
        assert test_config.timeouts.total_run_s == 120
        assert test_config.synthesis.model == ["sonnet"]

    def test_deep_config_more_aggressive_than_default(self, preset_dir):
        """Deep config should have higher iteration limits than default."""
        default = load_research_config()
        deep = load_research_config(os.path.join(preset_dir, "research_deep.yaml"))
        assert deep.claude_researcher.initial_queries > default.claude_researcher.initial_queries
        assert (
            deep.gemini_researcher.max_external_iterations
            >= default.gemini_researcher.max_external_iterations
        )

    def test_quick_config_is_mcp_graph(self, preset_dir):
        """Quick config is a 4-node MCP graph, not a multi-agent research loop."""
        import yaml

        path = os.path.join(preset_dir, "research_quick.yaml")
        with open(path) as f:
            raw = yaml.safe_load(f)
        assert raw.get("graph_type") == "quick"
        assert "quick" in raw  # has quick: section
        assert raw["quick"].get("model")  # model is specified

    @pytest.mark.parametrize(
        "config_name",
        [
            "research_normal.yaml",
            "research_deep.yaml",
        ],
    )
    def test_non_smoke_configs_have_gemini_fallback_chains(self, preset_dir, config_name):
        """Non-smoke multi-agent configs should have multiple models in Gemini chains."""
        cfg = load_research_config(os.path.join(preset_dir, config_name))
        assert len(cfg.claude_researcher.search_model) >= 2, (
            f"{config_name} search_model needs fallbacks"
        )
        assert len(cfg.gemini_researcher.model) >= 2, (
            f"{config_name} gemini_researcher.model needs fallbacks"
        )

    def test_missing_custom_config_raises_error(self):
        with pytest.raises(FileNotFoundError):
            load_research_config("/nonexistent/config.yaml")

    def test_relative_path_resolves_from_orchestrator_dir(self, preset_dir):
        """Relative paths like 'configs/research_quick.yaml' should resolve
        from the orchestrator directory, not just CWD."""
        # This simulates running aido from a different directory
        cfg = load_research_config("configs/research_quick.yaml")
        assert cfg.mode in ("solo", "dual")

    def test_relative_path_missing_raises_error(self):
        """A relative path that doesn't exist anywhere should still raise."""
        with pytest.raises(FileNotFoundError):
            load_research_config("configs/nonexistent_config.yaml")

    def test_dataclass_defaults_without_yaml(self):
        """R3: ResearchConfig() without YAML defaults to solo mode."""
        cfg = ResearchConfig()
        assert cfg.mode == "solo"
        assert len(cfg.claude_researcher.search_prompt_model) >= 1
        assert cfg.timeouts.claude_call_s > 0

    def test_all_model_fields_are_lists(self):
        """Every model field across all configs should be a list."""
        cfg = load_research_config()
        assert isinstance(cfg.claude_researcher.search_prompt_model, list)
        assert isinstance(cfg.claude_researcher.search_model, list)
        assert isinstance(cfg.claude_researcher.analysis_model, list)
        assert isinstance(cfg.claude_researcher.compile_model, list)
        assert isinstance(cfg.gemini_researcher.model, list)
        assert isinstance(cfg.synthesis.model, list)


class TestResearchConfigSerialization:
    """Tests for config round-trip through dict (for state storage)."""

    def test_round_trip(self):
        original = ResearchConfig(
            mode="solo",
            claude_researcher=ClaudeResearcherConfig(initial_queries=8),
            gemini_researcher=GeminiResearcherConfig(max_external_iterations=5),
            synthesis=SynthesisConfig(model=["sonnet"]),
            context=ContextConfig(primary=10000),
        )
        d = original.to_dict()
        restored = ResearchConfig.from_dict(d)
        assert restored.mode == "solo"
        assert restored.claude_researcher.initial_queries == 8
        assert restored.gemini_researcher.max_external_iterations == 5
        assert restored.synthesis.model == ["sonnet"]
        assert restored.context.primary == 10000

    def test_from_empty_dict_uses_dataclass_defaults(self):
        cfg = ResearchConfig.from_dict({})
        assert cfg.mode == "solo"
        assert cfg.claude_researcher.initial_queries == 4  # dataclass default, not YAML

    def test_round_trip_preserves_all_fields(self, test_config):
        """Round-trip the test fixture config and verify nothing is lost."""
        d = test_config.to_dict()
        restored = ResearchConfig.from_dict(d)
        assert restored.mode == test_config.mode
        assert (
            restored.claude_researcher.initial_queries
            == test_config.claude_researcher.initial_queries
        )
        assert restored.timeouts.total_run_s == test_config.timeouts.total_run_s
        assert restored.prompt_style.detail_level == test_config.prompt_style.detail_level

    def test_claude_thinking_round_trip(self):
        """ClaudeThinkingConfig round-trips through dict serialization."""
        from aido.research_config import ClaudeThinkingConfig

        cfg = ResearchConfig(
            claude_thinking=ClaudeThinkingConfig(
                synthesis="max",
                researcher="high",
                gap_analysis="medium",
            ),
        )
        d = cfg.to_dict()
        restored = ResearchConfig.from_dict(d)
        assert restored.claude_thinking.synthesis == "max"
        assert restored.claude_thinking.researcher == "high"
        assert restored.claude_thinking.gap_analysis == "medium"
        assert restored.claude_thinking.craft_prompt == "low"  # default

    def test_claude_thinking_defaults(self):
        """ClaudeThinkingConfig has sensible defaults."""
        from aido.research_config import ClaudeThinkingConfig

        ct = ClaudeThinkingConfig()
        assert ct.craft_prompt == "low"
        assert ct.search_prompt == "low"
        assert ct.researcher == "medium"
        assert ct.synthesis == "high"
        assert ct.gap_analysis == "medium"
        assert ct.summarize_history == "low"


class TestInvokeWithFallback:
    """Tests for the model fallback chain."""

    def test_first_model_succeeds(self, make_cli_response):
        resp = make_cli_response(content="good result here with enough content", model="model-a")
        mock_fn = MagicMock(return_value=resp)
        result = invoke_with_fallback(["model-a", "model-b"], mock_fn, "prompt")
        assert result.success
        assert result.model == "model-a"
        mock_fn.assert_called_once()

    @patch("aido.cli_backends.invoke_interactions_api")
    def test_falls_back_on_failure(self, mock_api, make_cli_response):
        """Non-model error tries API for same model, then next model."""
        mock_api.return_value = make_cli_response(
            content="",
            success=False,
            error="api also failed",
        )
        responses = [
            make_cli_response(content="", success=False, error="connection reset"),
            make_cli_response(content="good result from fallback model", model="model-b"),
        ]
        mock_fn = MagicMock(side_effect=responses)
        result = invoke_with_fallback(["model-a", "model-b"], mock_fn, "prompt")
        assert result.success
        assert result.model == "model-b"

    @patch("aido.cli_backends.invoke_interactions_api")
    def test_falls_back_on_empty_response(self, mock_api, make_cli_response):
        """Empty response tries API, then next model."""
        mock_api.return_value = make_cli_response(content="", success=False, error="api empty")
        responses = [
            make_cli_response(content=""),  # empty — tries API, then next model
            make_cli_response(content="good result from fallback model", model="model-b"),
        ]
        mock_fn = MagicMock(side_effect=responses)
        result = invoke_with_fallback(["model-a", "model-b"], mock_fn, "prompt")
        assert result.success
        assert result.model == "model-b"

    @patch("aido.cli_backends.invoke_interactions_api")
    def test_all_models_exhausted(self, mock_api, make_cli_response):
        mock_api.return_value = make_cli_response(
            content="",
            success=False,
            error="api fail",
        )
        mock_fn = MagicMock(
            return_value=make_cli_response(
                content="",
                success=False,
                error="fail",
            )
        )
        result = invoke_with_fallback(["a", "b", "c"], mock_fn, "prompt")
        assert not result.success
        assert "exhausted" in result.error.lower()

    @patch("aido.cli_backends.invoke_interactions_api")
    def test_quota_error_activates_breaker_then_api_fallback(self, mock_api, make_cli_response):
        """Quota error activates circuit breaker; API fallback fires for same model."""
        mock_api.return_value = make_cli_response(
            content="ok result from the API fallback",
            model="api:gemini-3.1-pro-medium",
        )
        responses = [
            make_cli_response(content="", success=False, error="TerminalQuotaError"),
        ]
        mock_fn = MagicMock(side_effect=responses)
        result = invoke_with_fallback(
            ["gemini-3.1-pro-medium", "gemini-3-flash-medium", "api:gemini-3-flash-medium"],
            mock_fn,
            "prompt",
        )
        assert result.success
        # API fallback fires for the first model (gemini-3.1-pro-medium) after CLI quota error
        assert result.model == "api:gemini-3.1-pro-medium"
        assert mock_fn.call_count == 1
        mock_api.assert_called_once()

    @patch("aido.cli_backends.invoke_interactions_api")
    def test_retries_on_timeout_then_api(self, mock_api, make_cli_response):
        """Timeout with partial output → retry CLI → try API → success."""
        mock_api.return_value = make_cli_response(
            content="ok from API with enough content", model="a"
        )
        responses = [
            make_cli_response(content="partial output", success=False, error="timeout"),
            make_cli_response(content="more partial", success=False, error="timeout again"),
        ]
        mock_fn = MagicMock(side_effect=responses)
        result = invoke_with_fallback(
            ["a", "b"], mock_fn, "prompt", cli_retries=1, try_api_fallback=True
        )
        assert result.success
        assert result.model == "api:a"
        assert mock_fn.call_count == 2  # initial + 1 retry
        mock_api.assert_called_once()

    def test_timeout_retry_succeeds_on_cli(self, make_cli_response):
        """Timeout with partial output → CLI retry succeeds without hitting API."""
        responses = [
            make_cli_response(content="partial output", success=False, error="timeout"),
            make_cli_response(content="ok after retry with enough chars", model="a"),
        ]
        mock_fn = MagicMock(side_effect=responses)
        result = invoke_with_fallback(["a", "b"], mock_fn, "prompt", cli_retries=1)
        assert result.success
        assert result.model == "a"
        assert mock_fn.call_count == 2

    @patch("aido.cli_backends.invoke_interactions_api")
    def test_min_content_length(self, mock_api, make_cli_response):
        mock_api.return_value = make_cli_response(
            content="",
            success=False,
            error="api fail",
        )
        responses = [
            make_cli_response(content="short", model="a"),  # too short — next model
            make_cli_response(content="this is a sufficiently long response", model="b"),
        ]
        mock_fn = MagicMock(side_effect=responses)
        result = invoke_with_fallback(
            ["a", "b"],
            mock_fn,
            "prompt",
            min_content_length=20,
        )
        assert result.success
        assert result.model == "b"

    def test_passes_timeout_to_invoke_fn(self, make_cli_response):
        mock_fn = MagicMock(
            return_value=make_cli_response(content="response with enough content for test")
        )
        invoke_with_fallback(["model-a"], mock_fn, "prompt", timeout_s=45)
        _, kwargs = mock_fn.call_args
        assert kwargs["timeout_s"] == 45

    @patch("aido.cli_backends.invoke_interactions_api")
    def test_skip_api_fallback(self, mock_api, make_cli_response):
        """try_api_fallback=False skips REST API and goes straight to next model."""
        responses = [
            make_cli_response(content="", success=False, error="some error"),
            make_cli_response(content="ok from second model with content", model="b"),
        ]
        mock_fn = MagicMock(side_effect=responses)
        result = invoke_with_fallback(
            ["a", "b"],
            mock_fn,
            "prompt",
            try_api_fallback=False,
        )
        assert result.success
        assert result.model == "b"
        mock_api.assert_not_called()

    @patch("aido.cli_backends.invoke_interactions_api")
    def test_multiple_cli_retries(self, mock_api, make_cli_response):
        """cli_retries=2 retries CLI twice before API (with partial output so guard doesn't skip)."""
        mock_api.return_value = make_cli_response(
            content="api result with sufficient content", model="a"
        )
        responses = [
            make_cli_response(content="partial output", success=False, error="timeout"),
            make_cli_response(content="more partial", success=False, error="timeout"),
            make_cli_response(content="still partial", success=False, error="timeout"),
        ]
        mock_fn = MagicMock(side_effect=responses)
        result = invoke_with_fallback(
            ["a"], mock_fn, "prompt", cli_retries=2, try_api_fallback=True
        )
        assert result.success
        assert result.model == "api:a"
        assert mock_fn.call_count == 3  # initial + 2 retries

    @patch("aido.cli_backends.invoke_interactions_api")
    def test_api_prefix_routes_to_rest_api(self, mock_api, make_cli_response):
        """Models prefixed with api: should use the interactions API helper."""
        cli_resp = make_cli_response(content="", success=False, error="quota exhausted")
        api_resp = make_cli_response(
            content="result from REST API fallback", model="gemini-3-flash-low"
        )
        mock_cli = MagicMock(return_value=cli_resp)
        mock_api.return_value = api_resp

        result = invoke_with_fallback(
            ["gemini-3-flash-low", "api:gemini-3-flash-low"],
            mock_cli,
            "prompt",
        )
        assert result.success
        assert result.model == "api:gemini-3-flash-low"
        mock_cli.assert_called_once()
        mock_api.assert_called_once_with("prompt", model="gemini-3-flash-low")

    @patch("aido.cli_backends.invoke_interactions_api")
    def test_api_prefix_strips_prefix_for_model(self, mock_api, make_cli_response):
        """api: prefix is stripped before passing a model to the interactions API helper."""
        mock_api.return_value = make_cli_response(
            content="result with sufficient length", model="gemini-2.5-flash"
        )
        mock_cli = MagicMock()

        result = invoke_with_fallback(
            ["api:gemini-2.5-flash"],
            mock_cli,
            "prompt",
        )
        assert result.success
        mock_cli.assert_not_called()
        mock_api.assert_called_once()
        call_kwargs = mock_api.call_args
        assert (
            call_kwargs.kwargs.get("model") == "gemini-2.5-flash"
            or call_kwargs[1].get("model") == "gemini-2.5-flash"
        )

    @patch("aido.cli_backends.invoke_interactions_api")
    def test_zero_output_timeout_skips_cli_retries(self, mock_api, make_cli_response):
        """Timeout with 0 output should skip CLI retries (process was stuck)."""
        mock_api.return_value = make_cli_response(
            content="api result with sufficient content", model="a"
        )
        responses = [
            make_cli_response(content="", success=False, error="timeout"),
        ]
        mock_fn = MagicMock(side_effect=responses)
        result = invoke_with_fallback(
            ["a"], mock_fn, "prompt", cli_retries=2, try_api_fallback=True
        )
        # Should NOT retry CLI — 0 output means stuck, go straight to API
        assert mock_fn.call_count == 1
        assert result.success
        assert result.model == "api:a"

    def test_partial_output_timeout_retries_cli(self, make_cli_response):
        """Timeout with partial output should retry CLI (process was slow, not stuck)."""
        responses = [
            make_cli_response(content="started generating...", success=False, error="timeout"),
            make_cli_response(content="full result with enough content here", model="a"),
        ]
        mock_fn = MagicMock(side_effect=responses)
        result = invoke_with_fallback(["a"], mock_fn, "prompt", cli_retries=1)
        assert result.success
        assert mock_fn.call_count == 2  # initial + 1 retry


class TestErrorDetection:
    """Tests for quota/model/timeout error detection."""

    def test_detects_quota_error(self):
        assert _is_quota_error("TerminalQuotaError: rate limit exceeded")
        assert _is_quota_error("429 Too Many Requests")
        assert _is_quota_error("Resource exhausted")

    def test_detects_model_error(self):
        assert _is_model_error("Model not found: gemini-99")
        assert _is_model_error("invalid model specified")

    def test_detects_timeout_error(self):
        assert _is_timeout_error("TimeoutExpired: command timed out")
        assert _is_timeout_error("connection timed out")
        assert _is_timeout_error("deadline exceeded")
        assert _is_timeout_error("timeout after 300s")

    def test_no_false_positives(self):
        assert not _is_quota_error("connection timeout")
        assert not _is_model_error("connection timeout")
        assert not _is_timeout_error("quota exhausted")
        assert not _is_quota_error(None)
        assert not _is_model_error(None)
        assert not _is_timeout_error(None)


class TestTimeoutConfig:
    """Tests for timeout configuration."""

    def test_dataclass_default_timeouts(self):
        cfg = ResearchConfig()
        assert cfg.timeouts.claude_call_s == 120
        assert cfg.timeouts.gemini_call_s == 180
        assert cfg.timeouts.total_run_s == 3600

    def test_test_fixture_timeouts(self, test_config):
        assert test_config.timeouts.claude_call_s == 30
        assert test_config.timeouts.gemini_call_s == 30
        assert test_config.timeouts.total_run_s == 120

    def test_all_configs_have_positive_timeouts(self, preset_dir):
        """Every research config must have positive timeout values."""
        for fname in os.listdir(preset_dir):
            if fname.startswith("research_") and fname.endswith(".yaml"):
                cfg = load_research_config(os.path.join(preset_dir, fname))
                assert cfg.timeouts.claude_call_s > 0, f"{fname}: claude timeout"
                assert cfg.timeouts.gemini_call_s > 0, f"{fname}: gemini timeout"
                assert cfg.timeouts.total_run_s >= 0, f"{fname}: total timeout"

    def test_timeout_round_trip(self):
        original = ResearchConfig(
            timeouts=TimeoutConfig(claude_call_s=60, gemini_call_s=90, total_run_s=300),
        )
        d = original.to_dict()
        restored = ResearchConfig.from_dict(d)
        assert restored.timeouts.claude_call_s == 60
        assert restored.timeouts.gemini_call_s == 90
        assert restored.timeouts.total_run_s == 300


class TestPromptStyleConfig:
    """Tests for prompt style configuration."""

    def test_dataclass_default_prompt_style(self):
        cfg = ResearchConfig()
        assert cfg.prompt_style.craft_prompt == "standard"
        assert cfg.prompt_style.detail_level == "standard"
        assert cfg.prompt_style.source_format == "structured"
        assert cfg.prompt_style.search_breadth == "balanced"
        assert cfg.prompt_style.citation_mode == "standard"

    def test_test_fixture_prompt_style(self, test_config):
        assert test_config.prompt_style.craft_prompt == "standard"
        assert test_config.prompt_style.detail_level == "brief"
        assert test_config.prompt_style.source_format == "minimal"
        assert test_config.prompt_style.search_breadth == "narrow"
        assert test_config.prompt_style.citation_mode == "strict"

    def test_craft_prompt_field_in_all_configs(self, preset_dir):
        """Every research config should have a valid craft_prompt value."""
        for fname in os.listdir(preset_dir):
            if fname.startswith("research_") and fname.endswith(".yaml"):
                cfg = load_research_config(os.path.join(preset_dir, fname))
                assert cfg.prompt_style.craft_prompt in (
                    "none",
                    "brief",
                    "standard",
                    "thorough",
                    "dual",
                    "solo",
                ), fname

    def test_citation_mode_in_all_configs(self, preset_dir):
        """Every research config should have a valid citation_mode value."""
        for fname in os.listdir(preset_dir):
            if fname.startswith("research_") and fname.endswith(".yaml"):
                cfg = load_research_config(os.path.join(preset_dir, fname))
                assert cfg.prompt_style.citation_mode in (
                    "off",
                    "minimal",
                    "standard",
                    "strict",
                ), fname

    def test_prompt_style_round_trip(self):
        original = ResearchConfig(
            prompt_style=PromptStyleConfig(
                detail_level="brief",
                source_format="minimal",
                search_breadth="narrow",
                citation_mode="strict",
            ),
        )
        d = original.to_dict()
        restored = ResearchConfig.from_dict(d)
        assert restored.prompt_style.detail_level == "brief"
        assert restored.prompt_style.source_format == "minimal"
        assert restored.prompt_style.citation_mode == "strict"

    def test_retry_config_defaults(self):
        cfg = ResearchConfig()
        assert cfg.retries.cli_timeout_retries == 1
        assert cfg.retries.claude_craft_prompt == 1
        assert cfg.retries.claude_search_prompt == 1
        assert cfg.retries.claude_analysis == 1
        assert cfg.retries.claude_compile == 1
        assert cfg.retries.claude_synthesize_prompts == 1
        assert cfg.retries.claude_synthesis == 1
        assert cfg.retries.claude_gap_analysis == 1
        assert cfg.retries.researcher == 2
        assert cfg.retries.craft_prompt == 1
        assert cfg.retries.synthesis == 1

    def test_retry_config_from_yaml(self):
        from aido.research_config import load_research_config

        cfg = load_research_config("configs/research_quick.yaml")
        assert cfg.retries.cli_timeout_retries >= 0
        assert cfg.retries.researcher >= 0

    def test_retry_config_round_trip(self):
        original = ResearchConfig(
            retries=RetryConfig(
                cli_timeout_retries=2,
                claude_craft_prompt=3,
                claude_synthesis=2,
                researcher=3,
                craft_prompt=2,
                synthesis=2,
            )
        )
        d = original.to_dict()
        restored = ResearchConfig.from_dict(d)
        assert restored.retries.cli_timeout_retries == 2
        assert restored.retries.claude_craft_prompt == 3
        assert restored.retries.claude_synthesis == 2
        assert restored.retries.researcher == 3
        assert restored.retries.craft_prompt == 2
        assert restored.retries.synthesis == 2

    def test_retry_config_missing_in_yaml_uses_defaults(self):
        """Configs without retries section should use defaults."""
        cfg = ResearchConfig.from_dict({"mode": "solo"})
        assert cfg.retries.researcher == 2  # default
        assert cfg.retries.cli_timeout_retries == 1  # default
        assert cfg.retries.claude_craft_prompt == 1  # default


class TestConfigValidation:
    """Config validation catches contradictory settings at load time."""

    def test_dual_mode_with_zero_gemini_iterations_raises(self, tmp_path):
        """mode: dual + max_external_iterations: 0 is a config error."""
        from aido.research_config import ConfigValidationError

        bad_config = tmp_path / "bad.yaml"
        bad_config.write_text("mode: dual\ngemini_researcher:\n  max_external_iterations: 0\n")
        with pytest.raises(ConfigValidationError, match="max_external_iterations"):
            load_research_config(str(bad_config))

    def test_dual_mode_with_positive_iterations_passes(self, tmp_path):
        """mode: dual + max_external_iterations >= 1 is valid."""
        ok_config = tmp_path / "ok.yaml"
        ok_config.write_text("mode: dual\ngemini_researcher:\n  max_external_iterations: 1\n")
        cfg = load_research_config(str(ok_config))
        assert cfg.mode == "dual"

    def test_solo_mode_with_zero_iterations_passes(self, tmp_path):
        """mode: solo + max_external_iterations: 0 is fine."""
        ok_config = tmp_path / "ok.yaml"
        ok_config.write_text("mode: solo\ngemini_researcher:\n  max_external_iterations: 0\n")
        cfg = load_research_config(str(ok_config))
        assert cfg.mode == "solo"

    def test_all_shipped_configs_pass_validation(self, preset_dir):
        """Every research config in configs/ must pass validation."""
        for name in os.listdir(preset_dir):
            if name.startswith("research_") and name.endswith(".yaml"):
                load_research_config(os.path.join(preset_dir, name))


class TestAllConfigsNoNoneValues:
    """Verify shipped YAML configs produce no None values in any field."""

    def _collect_yaml_paths(self, preset_dir):
        """Recursively find all research YAML files under configs/."""
        paths = []
        for root, _, files in os.walk(preset_dir):
            for f in files:
                if f.startswith("research_") and f.endswith(".yaml"):
                    paths.append(os.path.join(root, f))
        return sorted(paths)

    def test_all_yaml_configs_have_no_none_values(self, preset_dir):
        """Every shipped YAML config must have no None values after loading.

        None values indicate missing fields that dataclass defaults should fill.
        If a None slips through, the `or [fallback]` pattern would silently
        mask config corruption.
        """
        from dataclasses import fields as dc_fields

        yaml_paths = self._collect_yaml_paths(preset_dir)
        assert len(yaml_paths) > 0, "No YAML configs found"

        for path in yaml_paths:
            cfg = load_research_config(path)
            rel = os.path.relpath(path, preset_dir)

            # Check top-level fields
            # Skip Optional fields (type annotation contains "None") — e.g. deliberation_model
            for f in dc_fields(cfg):
                type_str = str(f.type)
                if "None" in type_str or "Optional" in type_str:
                    continue  # Optional by design — None is expected default
                val = getattr(cfg, f.name)
                assert val is not None, f"{rel}: top-level field '{f.name}' is None"

                # Check nested dataclass fields
                # Skip Optional fields (type annotation contains "None") — e.g. BackendConfig.api_key
                if hasattr(val, "__dataclass_fields__"):
                    for nf in dc_fields(val):
                        nval = getattr(val, nf.name)
                        ntype_str = str(nf.type)
                        if "None" in ntype_str or "Optional" in ntype_str:
                            continue  # Optional by design — None is expected default
                        assert nval is not None, f"{rel}: field '{f.name}.{nf.name}' is None"


class TestCircuitBreaker:
    """Tests for CLI quota circuit breaker in invoke_with_fallback."""

    def test_quota_error_activates_circuit_breaker(self, make_cli_response):
        """First quota error should activate circuit breaker for subsequent Gemini CLI models."""
        responses = [
            make_cli_response(content="", success=False, error="TerminalQuotaError"),
            # gemini-3-flash-low should never be called — circuit breaker skips it
        ]
        mock_fn = MagicMock(side_effect=responses)
        result = invoke_with_fallback(
            ["gemini-3-flash-medium", "gemini-3-flash-low"],
            mock_fn,
            "prompt",
            try_api_fallback=False,
        )
        assert not result.success
        # Only first model tried via CLI; second was circuit-breaker-skipped
        assert mock_fn.call_count == 1
        assert cli_quota_tracker.is_exhausted()

    def test_circuit_breaker_skips_to_api_model(self, make_cli_response):
        """Circuit breaker skips Gemini CLI models; API fallback fires for first model."""
        api_resp = make_cli_response(
            content="good result from API fallback", model="api:gemini-3.1-pro-medium"
        )
        cli_resp = make_cli_response(content="", success=False, error="TerminalQuotaError")
        mock_fn = MagicMock(side_effect=[cli_resp])

        with patch("aido.cli_backends.invoke_interactions_api", return_value=api_resp):
            result = invoke_with_fallback(
                ["gemini-3.1-pro-medium", "gemini-3-flash-medium", "api:gemini-3-flash-medium"],
                mock_fn,
                "prompt",
            )
        assert result.success
        # API fallback fires for first model after CLI quota error
        assert result.model == "api:gemini-3.1-pro-medium"
        assert mock_fn.call_count == 1

    def test_circuit_breaker_does_not_skip_claude(self, make_cli_response):
        """Circuit breaker only applies to Gemini models — Claude calls pass through."""
        cli_quota_tracker.record_quota_hit()
        assert cli_quota_tracker.is_exhausted()
        resp = make_cli_response(content="good result from claude opus model", model="opus")
        mock_fn = MagicMock(return_value=resp)
        result = invoke_with_fallback(["opus"], mock_fn, "prompt")
        assert result.success
        assert result.model == "opus"
        mock_fn.assert_called_once()

    def test_success_resets_circuit_breaker(self, make_cli_response):
        """Successful Gemini CLI call should reset the circuit breaker."""
        resp = make_cli_response(
            content="good result here with enough content",
            model="gemini-3-flash-medium",
        )
        mock_fn = MagicMock(return_value=resp)
        result = invoke_with_fallback(["gemini-3-flash-medium"], mock_fn, "prompt")
        assert result.success
        assert not cli_quota_tracker.is_exhausted()

    def test_circuit_breaker_logs_skip(self, make_cli_response, capsys):
        """Circuit breaker should log when skipping a Gemini model."""
        cli_quota_tracker.record_quota_hit()
        mock_fn = MagicMock()
        invoke_with_fallback(["gemini-3-flash-medium"], mock_fn, "prompt")
        out = capsys.readouterr().out
        assert "circuit-breaker" in out
        assert "skipping gemini-3-flash-medium" in out
        mock_fn.assert_not_called()

    def test_circuit_breaker_with_mixed_chain(self, make_cli_response):
        """Chain with Gemini CLI + api: models: circuit breaker skips CLI, api: still works."""
        cli_quota_tracker.record_quota_hit("3x")
        api_resp = make_cli_response(
            content="API result with enough content", model="api:gemini-3-flash-medium"
        )
        mock_fn = MagicMock()
        with patch("aido.cli_backends.invoke_interactions_api", return_value=api_resp):
            result = invoke_with_fallback(
                ["gemini-3.1-pro-medium", "gemini-3-flash-medium", "api:gemini-3-flash-medium"],
                mock_fn,
                "prompt",
            )
        assert result.success
        assert result.model == "api:gemini-3-flash-medium"
        # No CLI calls made — all 3x Gemini models skipped by circuit breaker
        mock_fn.assert_not_called()

    def test_3x_exhausted_does_not_block_25_models(self, make_cli_response):
        """Per-family: 3.x quota exhausted should NOT skip 2.5 models."""
        cli_quota_tracker.record_quota_hit("3x")
        assert cli_quota_tracker.is_exhausted("3x")
        assert not cli_quota_tracker.is_exhausted("2.5")

        resp_25 = make_cli_response(content="good result from 2.5-pro CLI", model="gemini-2.5-pro")
        mock_fn = MagicMock(return_value=resp_25)
        result = invoke_with_fallback(
            ["gemini-3-flash-medium", "gemini-2.5-pro", "api:gemini-3-flash-medium"],
            mock_fn,
            "prompt",
        )
        assert result.success
        assert result.model == "gemini-2.5-pro"
        # 3-flash skipped (3x breaker), 2.5-pro tried and succeeded
        mock_fn.assert_called_once()

    def test_25_exhausted_does_not_block_3x_models(self, make_cli_response):
        """Per-family: 2.5 quota exhausted should NOT skip 3.x models."""
        cli_quota_tracker.record_quota_hit("2.5")
        assert cli_quota_tracker.is_exhausted("2.5")
        assert not cli_quota_tracker.is_exhausted("3x")

        resp_3x = make_cli_response(
            content="good result from 3-flash CLI", model="gemini-3-flash-medium"
        )
        mock_fn = MagicMock(return_value=resp_3x)
        result = invoke_with_fallback(
            ["gemini-3-flash-medium", "gemini-2.5-flash", "api:gemini-3-flash-medium"],
            mock_fn,
            "prompt",
        )
        assert result.success
        assert result.model == "gemini-3-flash-medium"
        mock_fn.assert_called_once()

    def test_quota_error_on_3x_only_exhausts_3x_family(self, make_cli_response):
        """Quota error on a 3.x model should only exhaust 3x family, not 2.5."""
        responses = [
            make_cli_response(content="", success=False, error="TerminalQuotaError"),
            make_cli_response(
                content="good result from gemini 2.5-pro model", model="gemini-2.5-pro"
            ),
        ]
        mock_fn = MagicMock(side_effect=responses)
        result = invoke_with_fallback(
            ["gemini-3-flash-medium", "gemini-2.5-pro"],
            mock_fn,
            "prompt",
            try_api_fallback=False,
        )
        assert result.success
        assert result.model == "gemini-2.5-pro"
        assert cli_quota_tracker.is_exhausted("3x")
        assert not cli_quota_tracker.is_exhausted("2.5")

    def test_success_on_25_resets_only_25_family(self, make_cli_response):
        """Successful 2.5 call resets only 2.5 breaker, not 3x."""
        cli_quota_tracker.record_quota_hit("3x")
        # 2.5 is NOT exhausted — we want to test that a successful 2.5 call
        # doesn't accidentally reset the 3x breaker
        resp = make_cli_response(
            content="good result from gemini 2.5-flash model", model="gemini-2.5-flash"
        )
        mock_fn = MagicMock(return_value=resp)
        result = invoke_with_fallback(["gemini-2.5-flash"], mock_fn, "prompt")
        assert result.success
        assert not cli_quota_tracker.is_exhausted("2.5")
        assert cli_quota_tracker.is_exhausted("3x")  # Still exhausted
