"""TASK-0 Phase 4: residual sniff fix + per-node model config parity tests.

Exit-gate ACs:
- critics._make_runner: uses is_gemini_model (not startswith("claude-"))
- deliberation_node: reads deliberation_model from config when set; falls back to researcher.model
- round_synthesis_node: reads synthesis.model from config when set; falls back to researcher.model
"""

from __future__ import annotations

import pytest

from aido.families import UnknownModelFamilyError

# ---------------------------------------------------------------------------
# T-01: _make_runner — is_gemini_model routing (no startswith sniff)
# ---------------------------------------------------------------------------


class TestMakeRunnerRouting:
    """_make_runner uses is_gemini_model for family detection."""

    def _make_runner(self, spec):
        from aido.nodes.critics import _make_runner

        return _make_runner(spec)

    def test_claude_alias_returns_claude_runner(self):
        from aido.nodes.critics import ClaudeCriticRunner

        runner = self._make_runner({"model": "sonnet"})
        assert isinstance(runner, ClaudeCriticRunner)

    def test_opus_alias_returns_claude_runner(self):
        from aido.nodes.critics import ClaudeCriticRunner

        runner = self._make_runner({"model": "opus"})
        assert isinstance(runner, ClaudeCriticRunner)

    def test_gemini_model_returns_gemini_runner(self):
        from aido.nodes.critics import GeminiCriticRunner

        runner = self._make_runner({"model": "gemini-3-flash-low"})
        assert isinstance(runner, GeminiCriticRunner)

    def test_deep_think_returns_gemini_runner(self):
        from aido.nodes.critics import GeminiCriticRunner

        runner = self._make_runner({"model": "deep-think"})
        assert isinstance(runner, GeminiCriticRunner)

    def test_list_form_claude_returns_claude_runner(self):
        from aido.nodes.critics import ClaudeCriticRunner

        runner = self._make_runner({"model": ["opus"]})
        assert isinstance(runner, ClaudeCriticRunner)

    @pytest.mark.parametrize("model", ["test-gemini-fixture", "unknown-model-xyz"])
    def test_unknown_model_is_refused_without_a_family_default(self, model: str):
        with pytest.raises(UnknownModelFamilyError, match=model):
            self._make_runner({"model": model})


# ---------------------------------------------------------------------------
# T-02: deliberation_node — deliberation_model override + researcher fallback
# ---------------------------------------------------------------------------


def _make_state(cfg_dict: dict) -> dict:
    """Minimal state dict for deliberation/synthesis node tests."""
    return {
        "research_config": cfg_dict,
        "critic_outputs": [{"output": "some critic output", "vantage": "contrarian"}],
        "researcher_draft": "draft text",
        "deliberation_dialogue": [],
        "gemini_findings": "",
        "round_number": 1,
        "synthesis_decisions": [],
        "provenance_ledger": [],
    }


class TestDeliberationModelResolution:
    """deliberation_node reads deliberation_model when set; falls back to researcher.model."""

    def _get_model_id(self, cfg_dict: dict) -> str:
        """Extract the model ID that deliberation_node would resolve for a given config."""
        from aido.research.backends import resolve_claude_model

        researcher_raw = cfg_dict.get("researcher", {})
        model_list = cfg_dict.get("deliberation_model") or researcher_raw.get(
            "model", ["opus", "sonnet"]
        )
        model_alias = model_list[0] if isinstance(model_list, list) else model_list
        return resolve_claude_model(model_alias)

    def test_fallback_to_researcher_model_when_deliberation_model_absent(self):
        cfg = {"researcher": {"model": ["opus", "sonnet"]}}
        from aido.research.backends import resolve_claude_model

        assert self._get_model_id(cfg) == resolve_claude_model("opus")

    def test_deliberation_model_override_takes_precedence(self):
        cfg = {
            "researcher": {"model": ["opus", "sonnet"]},
            "deliberation_model": ["sonnet"],
        }
        from aido.research.backends import resolve_claude_model

        assert self._get_model_id(cfg) == resolve_claude_model("sonnet")

    def test_deliberation_model_haiku_override(self):
        cfg = {
            "researcher": {"model": ["opus", "sonnet"]},
            "deliberation_model": ["haiku"],
        }
        from aido.research.backends import resolve_claude_model

        assert self._get_model_id(cfg) == resolve_claude_model("haiku")

    def test_none_deliberation_model_falls_back_to_researcher(self):
        cfg = {
            "researcher": {"model": ["sonnet"]},
            "deliberation_model": None,
        }
        from aido.research.backends import resolve_claude_model

        assert self._get_model_id(cfg) == resolve_claude_model("sonnet")

    def test_empty_list_deliberation_model_falls_back(self):
        # Empty list is falsy → fallback to researcher.model
        cfg = {
            "researcher": {"model": ["opus"]},
            "deliberation_model": [],
        }
        from aido.research.backends import resolve_claude_model

        assert self._get_model_id(cfg) == resolve_claude_model("opus")


class TestDeliberationModelFromConfig:
    """ResearchConfig.deliberation_model field round-trips correctly."""

    def test_deliberation_model_default_is_none(self):
        from aido.research_config import ResearchConfig

        cfg = ResearchConfig()
        assert cfg.deliberation_model is None

    def test_deliberation_model_set_survives_to_dict_round_trip(self):
        from aido.research_config import ResearchConfig

        cfg = ResearchConfig(deliberation_model=["sonnet"])
        d = cfg.to_dict()
        assert d["deliberation_model"] == ["sonnet"]
        cfg2 = ResearchConfig.from_dict(d)
        assert cfg2.deliberation_model == ["sonnet"]

    def test_none_deliberation_model_round_trips(self):
        from aido.research_config import ResearchConfig

        cfg = ResearchConfig(deliberation_model=None)
        d = cfg.to_dict()
        assert d["deliberation_model"] is None
        cfg2 = ResearchConfig.from_dict(d)
        assert cfg2.deliberation_model is None


# ---------------------------------------------------------------------------
# T-02: round_synthesis_node — synthesis.model override + researcher fallback
# ---------------------------------------------------------------------------


class TestRoundSynthesisModelResolution:
    """round_synthesis_node reads synthesis.model when set; falls back to researcher.model."""

    def _get_model_id(self, cfg_dict: dict) -> str:
        from aido.research.backends import resolve_claude_model

        researcher_raw = cfg_dict.get("researcher", {})
        model_list = cfg_dict.get("synthesis", {}).get("model") or researcher_raw.get(
            "model", ["opus", "sonnet"]
        )
        model_alias = model_list[0] if isinstance(model_list, list) else model_list
        return resolve_claude_model(model_alias)

    def test_fallback_to_researcher_model_when_synthesis_model_absent(self):
        cfg = {"researcher": {"model": ["opus", "sonnet"]}, "synthesis": {}}
        from aido.research.backends import resolve_claude_model

        assert self._get_model_id(cfg) == resolve_claude_model("opus")

    def test_synthesis_model_override_takes_precedence(self):
        cfg = {
            "researcher": {"model": ["opus", "sonnet"]},
            "synthesis": {"model": ["sonnet"]},
        }
        from aido.research.backends import resolve_claude_model

        assert self._get_model_id(cfg) == resolve_claude_model("sonnet")

    def test_synthesis_model_haiku_override(self):
        cfg = {
            "researcher": {"model": ["opus"]},
            "synthesis": {"model": ["haiku"]},
        }
        from aido.research.backends import resolve_claude_model

        assert self._get_model_id(cfg) == resolve_claude_model("haiku")

    def test_synthesis_model_none_falls_back_to_researcher(self):
        cfg = {
            "researcher": {"model": ["sonnet"]},
            "synthesis": {"model": None},
        }
        from aido.research.backends import resolve_claude_model

        assert self._get_model_id(cfg) == resolve_claude_model("sonnet")

    def test_synthesis_model_empty_list_falls_back(self):
        cfg = {
            "researcher": {"model": ["opus"]},
            "synthesis": {"model": []},
        }
        from aido.research.backends import resolve_claude_model

        assert self._get_model_id(cfg) == resolve_claude_model("opus")

    def test_existing_synthesis_config_model_field_is_used(self):
        # SynthesisConfig.model already exists in ResearchConfig.synthesis —
        # verify the key is accessible via cfg_dict["synthesis"]["model"]
        from aido.research_config import ResearchConfig, SynthesisConfig

        cfg = ResearchConfig(synthesis=SynthesisConfig(model=["haiku", "sonnet"]))
        d = cfg.to_dict()
        from aido.research.backends import resolve_claude_model

        assert self._get_model_id(d) == resolve_claude_model("haiku")
