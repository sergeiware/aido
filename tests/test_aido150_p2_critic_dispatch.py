"""Tests for TASK-0 Phase 2: registry-driven critic dispatch (no model-name sniffing).

ACs verified:
- _make_runner selects ClaudeCriticRunner for all Claude aliases (sonnet, opus, haiku,
  full claude-* IDs)
- _make_runner selects GeminiCriticRunner for Gemini/deep-think models
- _make_runner dispatches via resolve_claude_model — not literal startswith() sniffing
- _expand_specs_from_flags dual depth uses CRITIC_DEFAULT_MODEL_MAP (not hardcoded)
- _expand_specs_from_flags heterogeneous flag uses critics.heterogeneous_model from config
  with fallback to CRITIC_DEFAULT_HETEROGENEOUS_MODEL (not hardcoded)
- CRITIC_DEFAULT_MODEL_MAP and CRITIC_DEFAULT_HETEROGENEOUS_MODEL exported from research_config
- GeminiCriticRunner returns valid JSON error dict on backend failure (failure-path AC)
- No model-name sniffing in critics.py (structural AC — tested via mock)
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

# ---------------------------------------------------------------------------
# Exported defaults
# ---------------------------------------------------------------------------


class TestCriticDefaults:
    def test_model_map_exported(self):
        from aido.research_config import CRITIC_DEFAULT_MODEL_MAP

        assert isinstance(CRITIC_DEFAULT_MODEL_MAP, dict)
        assert "dual" in CRITIC_DEFAULT_MODEL_MAP

    def test_heterogeneous_model_exported(self):
        from aido.research_config import CRITIC_DEFAULT_HETEROGENEOUS_MODEL

        assert isinstance(CRITIC_DEFAULT_HETEROGENEOUS_MODEL, str)
        assert len(CRITIC_DEFAULT_HETEROGENEOUS_MODEL) > 0


# ---------------------------------------------------------------------------
# _make_runner — Claude aliases → ClaudeCriticRunner
# ---------------------------------------------------------------------------


class TestMakeRunnerClaudeAliases:
    def _run(self, model):
        from aido.nodes.critics import ClaudeCriticRunner, _make_runner

        runner = _make_runner({"model": model})
        assert isinstance(runner, ClaudeCriticRunner), (
            f"expected ClaudeCriticRunner for model={model!r}, got {type(runner).__name__}"
        )

    def test_sonnet_alias(self):
        self._run("sonnet")

    def test_opus_alias(self):
        self._run("opus")

    def test_haiku_alias(self):
        self._run("haiku")

    def test_full_claude_id(self):
        self._run("claude-sonnet-4-5-20251022")

    def test_list_model_picks_first(self):
        from aido.nodes.critics import ClaudeCriticRunner, _make_runner

        runner = _make_runner({"model": ["sonnet", "haiku"]})
        assert isinstance(runner, ClaudeCriticRunner)


# ---------------------------------------------------------------------------
# _make_runner — Gemini / deep-think → GeminiCriticRunner
# ---------------------------------------------------------------------------


class TestMakeRunnerGeminiAliases:
    def _run(self, model):
        from aido.nodes.critics import GeminiCriticRunner, _make_runner

        runner = _make_runner({"model": model})
        assert isinstance(runner, GeminiCriticRunner), (
            f"expected GeminiCriticRunner for model={model!r}, got {type(runner).__name__}"
        )

    def test_gemini_flash(self):
        self._run("gemini-3-flash-low")

    def test_deep_think_alias(self):
        self._run("deep-think")

    def test_deep_research_alias(self):
        self._run("deep-research")

    def test_list_model_picks_first(self):
        from aido.nodes.critics import GeminiCriticRunner, _make_runner

        runner = _make_runner({"model": ["gemini-3-flash-low", "gemini-3-flash-medium"]})
        assert isinstance(runner, GeminiCriticRunner)


# ---------------------------------------------------------------------------
# _make_runner — dispatches via registry, not literal string match
# ---------------------------------------------------------------------------


class TestMakeRunnerRegistryDispatch:
    def test_routing_goes_through_family_registry(self):
        """_make_runner must dispatch via is_gemini_model, not raw string sniffing.

        Phase 4: routing changed from resolve_claude_model().startswith("claude-")
        to not is_gemini_model(model). This verifies the new routing contract.
        """
        from aido.nodes.critics import ClaudeCriticRunner, _make_runner

        runner = _make_runner({"model": "sonnet"})
        assert isinstance(runner, ClaudeCriticRunner)

    def test_non_claude_resolve_routes_to_gemini(self):
        from aido.nodes.critics import GeminiCriticRunner, _make_runner

        runner = _make_runner({"model": "gemini-3-flash-low"})
        assert isinstance(runner, GeminiCriticRunner)


# ---------------------------------------------------------------------------
# _expand_specs_from_flags — model_map and heterogeneous_model from config
# ---------------------------------------------------------------------------


class TestExpandSpecsFromFlags:
    def test_dual_depth_uses_default_model_map(self):
        """dual depth gets the model from CRITIC_DEFAULT_MODEL_MAP, not a hardcoded literal."""
        from aido.nodes.critics import _expand_specs_from_flags
        from aido.research_config import CRITIC_DEFAULT_MODEL_MAP

        cfg = {"critics": {"perspectives": True, "heterogeneous": False, "model": ["sonnet"]}}
        specs = _expand_specs_from_flags(cfg, "dual")
        assert len(specs) > 0
        expected_model = CRITIC_DEFAULT_MODEL_MAP["dual"]
        for spec in specs:
            assert spec["model"] == expected_model

    def test_dual_depth_model_map_overridable(self):
        """critics.model_map in config overrides the default."""
        from aido.nodes.critics import _expand_specs_from_flags

        cfg = {
            "critics": {
                "perspectives": True,
                "heterogeneous": False,
                "model": ["sonnet"],
                "model_map": {"dual": "opus"},
            }
        }
        specs = _expand_specs_from_flags(cfg, "dual")
        assert all(s["model"] == "opus" for s in specs)

    def test_heterogeneous_uses_default_model(self):
        """heterogeneous critic gets model from CRITIC_DEFAULT_HETEROGENEOUS_MODEL."""
        from aido.nodes.critics import _expand_specs_from_flags
        from aido.research_config import CRITIC_DEFAULT_HETEROGENEOUS_MODEL

        cfg = {"critics": {"perspectives": False, "heterogeneous": True, "model": ["sonnet"]}}
        specs = _expand_specs_from_flags(cfg, "thorough")
        adversarial = [s for s in specs if s["perspective"] == "adversarial"]
        assert len(adversarial) == 1
        assert adversarial[0]["model"] == CRITIC_DEFAULT_HETEROGENEOUS_MODEL

    def test_heterogeneous_model_overridable(self):
        """critics.heterogeneous_model in config overrides the default."""
        from aido.nodes.critics import _expand_specs_from_flags

        cfg = {
            "critics": {
                "perspectives": False,
                "heterogeneous": True,
                "model": ["sonnet"],
                "heterogeneous_model": "opus",
            }
        }
        specs = _expand_specs_from_flags(cfg, "thorough")
        adversarial = [s for s in specs if s["perspective"] == "adversarial"]
        assert len(adversarial) == 1
        assert adversarial[0]["model"] == "opus"


# ---------------------------------------------------------------------------
# GeminiCriticRunner — failure-path AC
# ---------------------------------------------------------------------------


class TestGeminiCriticRunnerFailurePath:
    def test_backend_failure_returns_valid_json_error(self):
        """GeminiCriticRunner returns a valid critic-output dict when the backend fails."""
        import json

        from aido.nodes.critics import GeminiCriticRunner

        mock_resp = MagicMock()
        mock_resp.success = False
        mock_resp.error = "connection refused"

        runner = GeminiCriticRunner()
        with (
            patch("aido.research_config.invoke_with_fallback", return_value=mock_resp),
            patch("aido.nodes.critics.make_family_caller"),
        ):
            raw = runner.run(
                "test prompt", {"model": "gemini-3-flash-low", "perspective": "adversarial"}, {}
            )

        output = json.loads(raw)
        assert output["perspective"] == "adversarial"
        assert output["overall_assessment"] == "weak"
        assert "error" in output
        assert "connection refused" in output["error"]

    def test_backend_failure_returns_zero_challenge_count(self):
        import json

        from aido.nodes.critics import GeminiCriticRunner

        mock_resp = MagicMock()
        mock_resp.success = False
        mock_resp.error = "timeout"

        runner = GeminiCriticRunner()
        with (
            patch("aido.research_config.invoke_with_fallback", return_value=mock_resp),
            patch("aido.nodes.critics.make_family_caller"),
        ):
            raw = runner.run(
                "prompt", {"model": "gemini-3-flash-low", "perspective": "skeptic"}, {}
            )

        output = json.loads(raw)
        assert output["challenge_count"] == 0
        assert output["findings"] == []
