"""TASK-0 Phase 3: researcher_worker node + spec-driven dispatch parity tests.

Exit-gate ACs:
- Solo mode (mode=solo, claude_researcher_enabled=True):  one Claude spec dispatched
- Dual mode (mode=dual):  one Claude spec + one Gemini spec dispatched
- Gemini-only mode (claude_researcher_enabled=False):  one Gemini spec dispatched
- Explicit stage1_workers.specs overrides all legacy flags
- _dispatch_t10_researchers routes Claude specs to "researcher_worker", Gemini to "gemini_researcher"
- researcher_worker delegates to researcher_node for claude-family models
- researcher_worker delegates to gemini_researcher_node for gemini-family models
"""

from __future__ import annotations

from unittest.mock import patch

from aido.graphs_research import _build_stage1_specs, _dispatch_t10_researchers

# ---------------------------------------------------------------------------
# _build_stage1_specs — legacy shim parity
# ---------------------------------------------------------------------------


class TestBuildStage1SpecsSolo:
    """Solo mode produces one Claude spec."""

    def test_solo_mode_produces_one_spec(self):
        cfg = {"mode": "solo"}
        specs = _build_stage1_specs(cfg)
        assert len(specs) == 1

    def test_solo_spec_is_claude_family(self):
        cfg = {"mode": "solo"}
        specs = _build_stage1_specs(cfg)
        model = specs[0]["model"]
        if isinstance(model, list):
            model = model[0]
        assert "sonnet" in model or "claude" in model or "haiku" in model or "opus" in model

    def test_solo_uses_claude_researcher_analysis_model(self):
        cfg = {"mode": "solo", "claude_researcher": {"analysis_model": ["opus"]}}
        specs = _build_stage1_specs(cfg)
        assert specs[0]["model"] == ["opus"]


class TestBuildStage1SpecsDual:
    """Dual mode produces two specs (Claude + Gemini)."""

    def test_dual_mode_produces_two_specs(self):
        cfg = {"mode": "dual"}
        specs = _build_stage1_specs(cfg)
        assert len(specs) == 2

    def test_dual_mode_first_spec_is_claude(self):
        cfg = {"mode": "dual"}
        specs = _build_stage1_specs(cfg)
        model = specs[0]["model"]
        if isinstance(model, list):
            model = model[0]
        # Should not be a gemini model
        assert "gemini" not in model.lower()

    def test_dual_mode_second_spec_is_gemini(self):
        cfg = {"mode": "dual"}
        specs = _build_stage1_specs(cfg)
        model = specs[1]["model"]
        if isinstance(model, list):
            model = model[0]
        assert "gemini" in model.lower()

    def test_dual_respects_gemini_model_override(self):
        cfg = {
            "mode": "dual",
            "gemini_researcher": {"model": ["gemini-3-pro"]},
        }
        specs = _build_stage1_specs(cfg)
        assert specs[1]["model"] == ["gemini-3-pro"]


class TestBuildStage1SpecsGeminiOnly:
    """claude_researcher_enabled=False disables Claude in dual mode (Gemini-only result).

    In solo + claude_disabled, the legacy code fell back to Claude — parity preserved.
    The meaningful Gemini-only path is dual + claude_disabled.
    """

    def test_dual_plus_claude_disabled_produces_one_gemini_spec(self):
        cfg = {"mode": "dual", "claude_researcher_enabled": False}
        specs = _build_stage1_specs(cfg)
        assert len(specs) == 1

    def test_dual_plus_claude_disabled_spec_is_gemini_family(self):
        cfg = {"mode": "dual", "claude_researcher_enabled": False}
        specs = _build_stage1_specs(cfg)
        model = specs[0]["model"]
        if isinstance(model, list):
            model = model[0]
        assert "gemini" in model.lower()

    def test_solo_plus_claude_disabled_falls_back_to_claude(self):
        """Parity with pre-Phase-3 dispatch: solo + claude_disabled → Claude fallback."""
        cfg = {"mode": "solo", "claude_researcher_enabled": False}
        specs = _build_stage1_specs(cfg)
        # Legacy shim fallback: adds Claude spec when no specs would otherwise be built
        assert len(specs) == 1
        model = specs[0]["model"]
        if isinstance(model, list):
            model = model[0]
        assert "gemini" not in model.lower()


class TestBuildStage1SpecsExplicit:
    """Explicit stage1_workers.specs overrides all legacy flags."""

    def test_explicit_specs_override_mode(self):
        cfg = {
            "mode": "solo",
            "stage1_workers": {
                "specs": [
                    {"model": ["opus"], "retrieval": "auto"},
                    {"model": ["gemini-3-flash-low"], "retrieval": "native"},
                ]
            },
        }
        specs = _build_stage1_specs(cfg)
        assert len(specs) == 2
        assert specs[0]["model"] == ["opus"]
        assert specs[1]["model"] == ["gemini-3-flash-low"]

    def test_explicit_empty_specs_falls_through_to_legacy(self):
        """Empty explicit list must fall through to legacy shim."""
        cfg = {
            "mode": "dual",
            "stage1_workers": {"specs": []},
        }
        specs = _build_stage1_specs(cfg)
        # Empty explicit list → legacy dual mode → two specs
        assert len(specs) == 2

    def test_explicit_single_spec_not_overridden_by_legacy(self):
        cfg = {
            "mode": "dual",
            "stage1_workers": {"specs": [{"model": ["haiku"], "retrieval": "auto"}]},
        }
        specs = _build_stage1_specs(cfg)
        assert len(specs) == 1
        assert specs[0]["model"] == ["haiku"]


# ---------------------------------------------------------------------------
# _dispatch_t10_researchers — routing parity
# ---------------------------------------------------------------------------


def _make_state(cfg: dict) -> dict:
    return {"research_config": cfg, "messages": []}


class TestDispatchT10ResearchersRouting:
    """_dispatch_t10_researchers routes specs to the correct graph nodes."""

    def test_solo_routes_to_researcher_worker(self):
        state = _make_state({"mode": "solo"})
        sends = _dispatch_t10_researchers(state)
        assert len(sends) == 1
        assert sends[0].node == "researcher_worker"

    def test_dual_routes_claude_to_researcher_worker_gemini_to_gemini_researcher(self):
        state = _make_state({"mode": "dual"})
        sends = _dispatch_t10_researchers(state)
        assert len(sends) == 2
        nodes = {s.node for s in sends}
        assert "researcher_worker" in nodes
        assert "gemini_researcher" in nodes

    def test_dual_claude_disabled_routes_to_gemini_researcher(self):
        """dual + claude_disabled = Gemini-only spec → gemini_researcher node."""
        state = _make_state({"mode": "dual", "claude_researcher_enabled": False})
        sends = _dispatch_t10_researchers(state)
        assert len(sends) == 1
        assert sends[0].node == "gemini_researcher"

    def test_current_worker_spec_is_set_on_send(self):
        state = _make_state({"mode": "solo"})
        sends = _dispatch_t10_researchers(state)
        assert "current_worker_spec" in sends[0].arg

    def test_explicit_gemini_spec_routes_to_gemini_researcher(self):
        state = _make_state(
            {
                "stage1_workers": {
                    "specs": [{"model": ["gemini-3-flash-low"], "retrieval": "native"}]
                }
            }
        )
        sends = _dispatch_t10_researchers(state)
        assert sends[0].node == "gemini_researcher"

    def test_explicit_claude_spec_routes_to_researcher_worker(self):
        state = _make_state(
            {"stage1_workers": {"specs": [{"model": ["opus"], "retrieval": "auto"}]}}
        )
        sends = _dispatch_t10_researchers(state)
        assert sends[0].node == "researcher_worker"


# ---------------------------------------------------------------------------
# researcher_worker — delegation parity
# ---------------------------------------------------------------------------


class TestResearcherWorkerDelegation:
    """researcher_worker delegates to the right underlying function."""

    def test_claude_alias_delegates_to_researcher_node(self):
        from aido.nodes.researcher_worker import researcher_worker

        fake_state = {"current_worker_spec": {"model": ["sonnet"]}, "messages": []}
        sentinel = {"researcher_draft": "claude output"}

        with patch("aido.nodes.researcher.researcher_node", return_value=sentinel) as mock_rn:
            result = researcher_worker(fake_state)

        mock_rn.assert_called_once_with(fake_state)
        assert result is sentinel

    def test_gemini_alias_delegates_to_gemini_researcher_node(self):
        from aido.nodes.researcher_worker import researcher_worker

        fake_state = {
            "current_worker_spec": {"model": ["gemini-3-flash-low"]},
            "messages": [],
        }
        sentinel = {"gemini_findings": "gemini output"}

        with patch("aido.nodes.research.gemini_researcher_node", return_value=sentinel) as mock_gn:
            result = researcher_worker(fake_state)

        mock_gn.assert_called_once_with(fake_state)
        assert result is sentinel

    def test_missing_spec_defaults_to_claude(self):
        from aido.nodes.researcher_worker import researcher_worker

        fake_state = {"messages": []}
        sentinel = {"researcher_draft": "default claude output"}

        with patch("aido.nodes.researcher.researcher_node", return_value=sentinel) as mock_rn:
            result = researcher_worker(fake_state)

        mock_rn.assert_called_once()
        assert result is sentinel

    def test_model_as_string_not_list(self):
        """model field as plain string (not list) should still route correctly."""
        from aido.nodes.researcher_worker import researcher_worker

        fake_state = {
            "current_worker_spec": {"model": "sonnet"},
            "messages": [],
        }
        sentinel = {"researcher_draft": "string model output"}

        with patch("aido.nodes.researcher.researcher_node", return_value=sentinel) as mock_rn:
            result = researcher_worker(fake_state)

        mock_rn.assert_called_once()
        assert result is sentinel

    def test_empty_model_list_defaults_to_claude(self):
        from aido.nodes.researcher_worker import researcher_worker

        fake_state = {"current_worker_spec": {"model": []}, "messages": []}
        sentinel = {"researcher_draft": "empty list default"}

        with patch("aido.nodes.researcher.researcher_node", return_value=sentinel):
            result = researcher_worker(fake_state)

        assert result is sentinel
