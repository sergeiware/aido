from __future__ import annotations

import pytest

from aido.depth import (
    DEPTH_DEEP,
    DEPTH_DUAL,
    DEPTH_NORMAL,
    DEPTH_QUICK,
    DEPTH_THINKING_MAP,
    DEPTH_THOROUGH,
    GEMINI_RESEARCHER_CHAIN,
    GEMINI_SEARCH_CHAIN,
    KNOWN_GEMINI_MODELS,
    PRESETS,
    THINKING_TIMEOUT_MINIMUMS,
    UnknownModelError,
    _is_gemini_3x,
    build_research_params,
    build_researcher_chain,
    build_search_chain,
    infer_depth,
    parse_config_string,
    resolve_depth,
    resolve_gemini_thinking,
    slice_fallback_chain,
    validate_gemini_model,
)

# ---------------------------------------------------------------------------
# PRESETS sanity
# ---------------------------------------------------------------------------


class TestPresets:
    def test_presets_has_expected_keys(self):
        assert set(PRESETS.keys()) == {"quick", "dual", "normal", "thorough", "deep"}

    def test_preset_quick_is_mcp_graph(self):
        p = PRESETS["quick"]
        assert p["graph_type"] == "quick"
        assert "claude" not in p
        assert "gemini" not in p

    def test_preset_dual_values(self):
        p = PRESETS["dual"]
        assert p["claude"] == "sonnet"
        assert p["gemini"] == "gemini-3-flash-medium"
        assert p["rounds"] == 1

    def test_preset_normal_values(self):
        p = PRESETS["normal"]
        assert p["claude"] == "sonnet"
        assert p["gemini"] == "gemini-3-flash-medium"
        assert p["rounds"] == 1

    def test_preset_deep_values(self):
        p = PRESETS["deep"]
        assert p["claude"] == "opus"
        assert p["gemini"] == "gemini-3.1-pro-medium"
        assert p["rounds"] == 3


# ---------------------------------------------------------------------------
# infer_depth
# ---------------------------------------------------------------------------


class TestInferDepth:
    @pytest.mark.parametrize(
        "query",
        [
            "What is 2+2",
            "Capital of France",
            "What is serde",
        ],
    )
    def test_short_simple_query_when_inferred_then_quick(self, query: str):
        assert infer_depth(query) == "quick"

    def test_medium_query_when_inferred_then_normal(self):
        query = "What are the best strategies for database migration"
        assert infer_depth(query) == "normal"

    def test_technical_comparison_when_inferred_then_deep(self):
        query = "Compare MAPPO and QMIX for cooperative multi-agent reinforcement learning"
        assert infer_depth(query) == "deep"

    def test_marl_query_when_inferred_then_deep(self):
        query = "Compare MARL training approaches for multi-agent cooperation in partially observable environments"
        assert infer_depth(query) == "deep"

    def test_long_complex_query_when_inferred_then_deep(self):
        query = (
            "Comprehensive analysis of MARL training architectures comparing "
            "MAPPO QMIX and MADDPG for cooperative 4X strategy games with trade-offs"
        )
        assert infer_depth(query) == "deep"

    def test_empty_string_when_inferred_then_quick(self):
        assert infer_depth("") == "quick"

    def test_single_word_when_inferred_then_quick(self):
        assert infer_depth("rust") == "quick"


# ---------------------------------------------------------------------------
# resolve_depth
# ---------------------------------------------------------------------------


class TestResolveDepth:
    @pytest.mark.parametrize("full_name", ["quick", "normal", "deep"])
    def test_full_name_when_resolved_then_returns_same(self, full_name: str):
        assert resolve_depth(full_name) == full_name

    @pytest.mark.parametrize(
        "shortcut,expected",
        [
            ("q", "quick"),
            ("n", "normal"),
            ("d", "deep"),
        ],
    )
    def test_shortcut_when_resolved_then_returns_full_name(self, shortcut: str, expected: str):
        assert resolve_depth(shortcut) == expected

    def test_invalid_value_when_resolved_then_raises(self):
        with pytest.raises(ValueError):
            resolve_depth("extreme")


# ---------------------------------------------------------------------------
# parse_config_string
# ---------------------------------------------------------------------------


class TestParseConfigString:
    def test_full_config_when_parsed_then_all_fields(self):
        result = parse_config_string("c:o,g:p,r:3")
        assert result == {"claude": "opus", "gemini": "gemini-3.0-pro-low", "rounds": 3}

    def test_partial_claude_only_when_parsed_then_claude_field(self):
        result = parse_config_string("c:o")
        assert result == {"claude": "opus"}

    def test_partial_rounds_only_when_parsed_then_rounds_field(self):
        result = parse_config_string("r:4")
        assert result == {"rounds": 4}

    @pytest.mark.parametrize(
        "shortcut,expected_gemini",
        [
            ("f", "gemini-3-flash-low"),
            ("p", "gemini-3.0-pro-low"),
            ("3f", "gemini-3-flash-low"),
            ("3fl", "gemini-3-flash-low"),
            ("3fm", "gemini-3-flash-medium"),
            ("3fh", "gemini-3-flash-high"),
            ("3p", "gemini-3.1-pro-low"),
            ("3pl", "gemini-3.1-pro-low"),
            ("3pm", "gemini-3.1-pro-medium"),
            ("3ph", "gemini-3.1-pro-high"),
        ],
    )
    def test_gemini_shortcuts_when_parsed_then_expanded(self, shortcut: str, expected_gemini: str):
        result = parse_config_string(f"g:{shortcut}")
        assert result["gemini"] == expected_gemini

    def test_invalid_key_when_parsed_then_raises(self):
        with pytest.raises(ValueError):
            parse_config_string("x:value")

    def test_invalid_value_when_parsed_then_raises(self):
        with pytest.raises(ValueError):
            parse_config_string("r:notanumber")


# ---------------------------------------------------------------------------
# build_research_params
# ---------------------------------------------------------------------------


class TestBuildResearchParams:
    def test_auto_detect_only_when_built_then_uses_infer_depth(self):
        params = build_research_params("What is 2+2")
        # Simple query infers quick → 4-node MCP graph, no claude/gemini chain params
        assert params["depth"] == "quick"
        assert params["graph_type"] == "quick"
        assert params["source"] == "auto"
        assert "claude" not in params
        assert "gemini" not in params

    def test_explicit_depth_when_built_then_uses_preset(self):
        params = build_research_params("anything", depth="deep")
        assert params["claude"] == PRESETS["deep"]["claude"]
        assert params["gemini"] == PRESETS["deep"]["gemini"]
        assert params["rounds"] == PRESETS["deep"]["rounds"]
        assert params["source"] == "manual"

    def test_full_custom_when_built_then_uses_custom_values(self):
        params = build_research_params(
            "anything",
            custom="c:o,g:f,r:3",
        )
        assert params["claude"] == "opus"
        assert params["gemini"] == "gemini-3-flash-medium"
        assert params["rounds"] == 3
        assert params["source"] == "custom"
        assert params["thinking"] == "medium"

    def test_partial_custom_when_built_then_merges_with_auto(self):
        # Use a query that infers normal (has enough complexity words)
        params = build_research_params("What are the best strategies for migration", custom="r:4")
        # rounds from custom, rest from auto-detected preset (normal)
        assert params["rounds"] == 4
        assert params["claude"] == PRESETS["normal"]["claude"]
        assert params["gemini"].startswith("gemini-3-flash")
        assert params["source"] == "custom+auto"

    def test_explicit_depth_with_partial_custom_when_built_then_custom_wins(self):
        params = build_research_params("anything", depth="normal", custom="r:5")
        assert params["rounds"] == 5
        assert params["claude"] == PRESETS["normal"]["claude"]
        assert params["gemini"] == PRESETS["normal"]["gemini"]


# ---------------------------------------------------------------------------
# _is_gemini_3x
# ---------------------------------------------------------------------------


class TestIsGemini3x:
    @pytest.mark.parametrize(
        "model",
        [
            "gemini-3-flash-preview",
            "gemini-3-flash-low",
            "gemini-3-flash-high",
        ],
    )
    def test_3_flash_models_when_checked_then_true(self, model: str):
        assert _is_gemini_3x(model) is True

    @pytest.mark.parametrize(
        "model",
        [
            "gemini-3.1-pro-preview",
            "gemini-3.1-pro-medium",
        ],
    )
    def test_3_1_pro_models_when_checked_then_true(self, model: str):
        assert _is_gemini_3x(model) is True

    @pytest.mark.parametrize(
        "model",
        [
            "gemini-2.5-flash",
            "gemini-2.5-pro",
            "gemini-2.5-flash-lite",
        ],
    )
    def test_2_5_models_when_checked_then_false(self, model: str):
        assert _is_gemini_3x(model) is False

    def test_non_gemini_model_when_checked_then_false(self):
        assert _is_gemini_3x("opus") is False


# ---------------------------------------------------------------------------
# resolve_gemini_thinking
# ---------------------------------------------------------------------------


class TestResolveGeminiThinking:
    def test_2_5_model_when_resolved_then_unchanged(self):
        assert resolve_gemini_thinking("gemini-2.5-pro", None, "deep") == "gemini-2.5-pro"

    def test_2_5_model_with_explicit_thinking_when_resolved_then_unchanged(self):
        assert resolve_gemini_thinking("gemini-2.5-flash", "high", "deep") == "gemini-2.5-flash"

    def test_3x_raw_preview_with_explicit_thinking_when_resolved_then_alias(self):
        assert (
            resolve_gemini_thinking("gemini-3-flash-preview", "high", "quick")
            == "gemini-3-flash-high"
        )

    def test_3x_raw_preview_with_depth_default_when_resolved_then_alias(self):
        assert (
            resolve_gemini_thinking("gemini-3-flash-preview", None, "deep")
            == "gemini-3-flash-medium"
        )

    def test_3x_raw_preview_with_depth_quick_when_resolved_then_alias(self):
        assert (
            resolve_gemini_thinking("gemini-3-flash-preview", None, "quick")
            == "gemini-3-flash-medium"
        )

    def test_3x_raw_preview_with_depth_normal_when_resolved_then_alias(self):
        assert (
            resolve_gemini_thinking("gemini-3.1-pro-preview", None, "normal")
            == "gemini-3.1-pro-medium"
        )

    def test_3x_existing_alias_with_explicit_override_when_resolved_then_new_alias(self):
        # If model is already an alias like gemini-3-flash-low, override to high
        assert (
            resolve_gemini_thinking("gemini-3-flash-low", "high", "quick") == "gemini-3-flash-high"
        )

    def test_3x_existing_alias_no_override_when_resolved_then_unchanged(self):
        # If model is already an alias and no explicit thinking, keep it
        assert resolve_gemini_thinking("gemini-3-flash-low", None, "quick") == "gemini-3-flash-low"

    def test_pro_minimal_when_resolved_then_clamped_to_low(self):
        # minimal is not supported by 3.1-pro — should be clamped to low
        assert (
            resolve_gemini_thinking("gemini-3.1-pro-preview", "minimal", "quick")
            == "gemini-3.1-pro-low"
        )

    def test_flash_minimal_when_resolved_then_kept(self):
        # minimal IS supported by flash
        assert (
            resolve_gemini_thinking("gemini-3-flash-preview", "minimal", "quick")
            == "gemini-3-flash-minimal"
        )

    def test_invalid_thinking_level_when_resolved_then_raises(self):
        with pytest.raises(ValueError, match="Invalid thinking level"):
            resolve_gemini_thinking("gemini-3-flash-preview", "extreme", "quick")


# ---------------------------------------------------------------------------
# parse_config_string — thinking key
# ---------------------------------------------------------------------------


class TestParseConfigStringThinking:
    def test_thinking_key_when_parsed_then_included(self):
        result = parse_config_string("t:high")
        assert result == {"thinking": "high"}

    def test_thinking_shortcut_when_parsed_then_included(self):
        result = parse_config_string("thinking:low")
        assert result == {"thinking": "low"}

    def test_full_config_with_thinking_when_parsed_then_all_fields(self):
        result = parse_config_string("g:3f,t:high")
        assert result["gemini"] == "gemini-3-flash-low"
        assert result["thinking"] == "high"

    def test_invalid_thinking_level_when_parsed_then_raises(self):
        with pytest.raises(ValueError, match="Invalid thinking level"):
            parse_config_string("t:extreme")


# ---------------------------------------------------------------------------
# build_research_params — thinking integration
# ---------------------------------------------------------------------------


class TestBuildResearchParamsThinking:
    def test_3x_model_with_depth_deep_when_built_then_thinking_from_depth(self):
        params = build_research_params("anything", depth="deep", custom="g:3f", thinking="high")
        assert params["thinking"] == "high"
        # gemini should be resolved to the alias
        assert "gemini-3-flash" in params["gemini"]

    def test_3x_model_with_thinking_override_when_built_then_override_wins(self):
        params = build_research_params("anything", depth="quick", custom="g:3f", thinking="high")
        assert params["thinking"] == "high"
        assert params["gemini"] == "gemini-3-flash-high"

    def test_non_3x_model_when_built_then_no_thinking_key(self):
        params = build_research_params("anything", depth="quick", custom="g:gemini-2.5-flash")
        assert "thinking" not in params

    def test_custom_string_with_thinking_when_built_then_applied(self):
        params = build_research_params("anything", custom="g:3f,t:high")
        assert params["thinking"] == "high"
        assert params["gemini"] == "gemini-3-flash-high"

    def test_depth_auto_maps_thinking_for_3x(self):
        params = build_research_params("anything", depth="deep", custom="g:3p")
        # deep maps to "medium" thinking (high is too slow/costly for auto)
        assert params["thinking"] == DEPTH_THINKING_MAP["deep"]
        assert params["gemini"] == "gemini-3.1-pro-medium"

    def test_depth_auto_maps_thinking_quick_for_3x(self):
        params = build_research_params("anything", depth="quick", custom="g:3f")
        assert params["thinking"] == DEPTH_THINKING_MAP["quick"]
        assert params["gemini"] == "gemini-3-flash-medium"


# ---------------------------------------------------------------------------
# slice_fallback_chain
# ---------------------------------------------------------------------------


class TestSliceFallbackChain:
    def test_model_at_start_when_sliced_then_full_chain(self):
        """First model in chain returns the full chain."""
        chain = build_researcher_chain(DEPTH_NORMAL)
        result = slice_fallback_chain(chain, chain[0])
        assert result == chain

    def test_model_in_middle_when_sliced_then_from_that_point(self):
        """Slicing from second model skips the first."""
        chain = build_researcher_chain(DEPTH_NORMAL)
        result = slice_fallback_chain(chain, chain[1])
        assert result[0] == chain[1]
        assert chain[0] not in result

    def test_model_near_end_when_sliced_then_tail_returned(self):
        """Slicing from last CLI model returns it + api fallback."""
        chain = build_researcher_chain(DEPTH_DEEP)
        # Second entry is flash CLI, third is api fallback
        result = slice_fallback_chain(chain, chain[1])
        assert result[0] == chain[1]
        assert result[-1] == chain[-1]

    def test_model_at_end_when_sliced_then_tail_includes_api(self):
        """Slicing from the last CLI model returns it plus the api: fallback."""
        result = slice_fallback_chain(GEMINI_RESEARCHER_CHAIN, "flash")
        assert result[0] == "flash"
        assert any(m.startswith("api:") for m in result)

    def test_unknown_model_when_sliced_then_raises(self):
        with pytest.raises(UnknownModelError, match="gemini-99-turbo"):
            slice_fallback_chain(GEMINI_SEARCH_CHAIN, "gemini-99-turbo")

    def test_search_chain_with_flash_medium_when_sliced_then_correct(self):
        result = slice_fallback_chain(GEMINI_SEARCH_CHAIN, "gemini-3-flash-medium")
        assert result[0] == "gemini-3-flash-medium"
        assert "gemini-3.1-pro-medium" not in result

    def test_researcher_chain_can_be_sliced_from_pro(self):
        """Can skip deep-research by slicing from pro (e.g. to bypass Interactions API)."""
        deep_chain = build_researcher_chain(DEPTH_DEEP)
        result = slice_fallback_chain(deep_chain, "pro")
        assert result[0] == "pro"
        assert result[-1] == "api:gemini-3.1-pro-high"

    def test_dual_preset_model_slices_search_chain(self):
        """Dual preset's gemini model is at start of its depth's search chain."""
        dual_gemini = PRESETS["dual"]["gemini"]
        dual_chain = build_search_chain(DEPTH_DUAL)
        result = slice_fallback_chain(dual_chain, dual_gemini)
        assert result[0] == dual_gemini


# ---------------------------------------------------------------------------
# Model validation
# ---------------------------------------------------------------------------


class TestValidateGeminiModel:
    def test_known_model_passes(self):
        validate_gemini_model("gemini-3-flash-low")  # no error

    def test_chain_models_all_known(self):
        for model in GEMINI_SEARCH_CHAIN:
            validate_gemini_model(model)  # no error

    def test_unknown_model_raises(self):
        with pytest.raises(UnknownModelError, match="gemini-99-turbo"):
            validate_gemini_model("gemini-99-turbo")

    def test_shortcut_values_are_known(self):
        """All shortcut-resolved models should be in KNOWN_GEMINI_MODELS."""
        from aido.depth import GEMINI_SHORTCUTS

        for shortcut, model in GEMINI_SHORTCUTS.items():
            assert model in KNOWN_GEMINI_MODELS, f"Shortcut {shortcut}={model} not in known models"


class TestThinkingTimeoutMinimums:
    def test_high_has_highest_minimum(self):
        assert THINKING_TIMEOUT_MINIMUMS["high"] > THINKING_TIMEOUT_MINIMUMS["medium"]

    def test_medium_has_higher_than_low(self):
        assert THINKING_TIMEOUT_MINIMUMS["medium"] > THINKING_TIMEOUT_MINIMUMS["low"]

    def test_all_thinking_levels_covered(self):
        """high, medium, low should all have minimums (minimal is too fast to need one)."""
        assert "high" in THINKING_TIMEOUT_MINIMUMS
        assert "medium" in THINKING_TIMEOUT_MINIMUMS
        assert "low" in THINKING_TIMEOUT_MINIMUMS


# ---------------------------------------------------------------------------
# Canonical chains sanity
# ---------------------------------------------------------------------------


class TestCanonicalChains:
    def test_search_chain_ends_with_api_fallback(self):
        assert GEMINI_SEARCH_CHAIN[-1].startswith("api:")

    def test_researcher_chain_ends_with_api_fallback(self):
        assert GEMINI_RESEARCHER_CHAIN[-1].startswith("api:")

    def test_search_chain_starts_with_3x(self):
        assert "3" in GEMINI_SEARCH_CHAIN[0]

    def test_researcher_chain_starts_with_deep_research(self):
        # All non-quick depths use deep-research (Interactions API) as primary
        assert GEMINI_RESEARCHER_CHAIN[0] == "deep-research"

    def test_dual_preset_gemini_model_in_search_chain(self):
        """dual/normal PRESETS use flash-tier models that appear in the search chain.

        PRESETS.gemini is for the search phase; the researcher chain is standardized
        to deep-research-first for all depths and is independent of PRESETS.
        """
        dual_gemini = PRESETS["dual"]["gemini"]
        normal_gemini = PRESETS["normal"]["gemini"]
        dual_search = set(build_search_chain(DEPTH_DUAL))
        normal_search = set(build_search_chain(DEPTH_NORMAL))
        assert dual_gemini in dual_search, (
            f"dual preset model {dual_gemini} not in dual search chain"
        )
        assert normal_gemini in normal_search, (
            f"normal preset model {normal_gemini} not in normal search chain"
        )


# ---------------------------------------------------------------------------
# Graduated chain builders
# ---------------------------------------------------------------------------


class TestBuildSearchChain:
    def test_quick_depth_uses_medium_thinking(self):
        chain = build_search_chain(DEPTH_QUICK)
        assert chain[0] == "gemini-3-flash-medium"
        assert chain[-1] == "api:gemini-3-flash-medium"

    def test_normal_depth_uses_medium_thinking(self):
        chain = build_search_chain(DEPTH_NORMAL)
        assert chain[0] == "gemini-3-flash-medium"
        assert chain[-1] == "api:gemini-3-flash-medium"

    def test_deep_depth_uses_medium_thinking(self):
        """Deep maps to medium (high is too slow/costly for auto)."""
        chain = build_search_chain(DEPTH_DEEP)
        assert chain[0] == "gemini-3-flash-medium"
        assert chain[-1] == "api:gemini-3-flash-medium"

    def test_chain_length_is_3(self):
        for depth in (DEPTH_QUICK, DEPTH_NORMAL, DEPTH_DEEP):
            chain = build_search_chain(depth)
            assert len(chain) == 3, f"{depth} search chain should have 3 entries"

    def test_all_entries_are_3x(self):
        """Search chains should only contain 3.x models (no 2.5 models)."""
        for depth in (DEPTH_QUICK, DEPTH_NORMAL, DEPTH_DEEP):
            chain = build_search_chain(depth)
            for entry in chain:
                bare = entry.replace("api:", "")
                assert "gemini-3" in bare, f"{depth} search chain entry {entry} is not 3.x"

    def test_second_entry_is_lower_thinking(self):
        """Second entry should be a lower thinking level than the first."""
        chain = build_search_chain(DEPTH_QUICK)
        # quick: medium -> low
        assert chain[0] == "gemini-3-flash-medium"
        assert chain[1] == "gemini-3-flash-low"

    def test_ends_with_api_prefix(self):
        for depth in (DEPTH_QUICK, DEPTH_NORMAL, DEPTH_DEEP):
            chain = build_search_chain(depth)
            assert chain[-1].startswith("api:"), f"{depth} search chain should end with api:"

    def test_unknown_depth_defaults_to_medium(self):
        chain = build_search_chain("unknown")
        assert chain[0] == "gemini-3-flash-medium"


class TestBuildResearcherChain:
    """Researcher chain contract:

    quick:      empty — MCP graph handles research, no researcher chain needed
    all others: ["deep-research", "pro", "flash", "api:gemini-3.1-pro-high"] (length 4)
                deep-research (Interactions API) → pro CLI → flash CLI → pro SDK w/ ThinkingConfig
    """

    def test_quick_returns_empty(self):
        assert build_researcher_chain(DEPTH_QUICK) == []

    def test_all_non_quick_start_with_deep_research(self):
        for depth in (DEPTH_DUAL, DEPTH_NORMAL, DEPTH_THOROUGH, DEPTH_DEEP):
            chain = build_researcher_chain(depth)
            assert chain[0] == "deep-research", (
                f"{depth} researcher chain should start with deep-research"
            )

    def test_non_quick_chain_length_is_4(self):
        for depth in (DEPTH_DUAL, DEPTH_NORMAL, DEPTH_THOROUGH, DEPTH_DEEP):
            chain = build_researcher_chain(depth)
            assert len(chain) == 4, f"{depth} researcher chain should have 4 entries"

    def test_chain_structure(self):
        """Uniform chain for all non-quick depths."""
        expected = ["deep-research", "pro", "flash", "api:gemini-3.1-pro-high"]
        for depth in (DEPTH_DUAL, DEPTH_NORMAL, DEPTH_THOROUGH, DEPTH_DEEP):
            assert build_researcher_chain(depth) == expected, (
                f"{depth} researcher chain should match expected structure"
            )

    def test_ends_with_api_pro_high(self):
        """API fallback is pro with ThinkingConfig(HIGH) — highest quality SDK path."""
        for depth in (DEPTH_DUAL, DEPTH_NORMAL, DEPTH_THOROUGH, DEPTH_DEEP):
            chain = build_researcher_chain(depth)
            assert chain[-1] == "api:gemini-3.1-pro-high"

    def test_pro_is_second(self):
        for depth in (DEPTH_DUAL, DEPTH_NORMAL, DEPTH_THOROUGH, DEPTH_DEEP):
            assert build_researcher_chain(depth)[1] == "pro"

    def test_flash_is_third(self):
        for depth in (DEPTH_DUAL, DEPTH_NORMAL, DEPTH_THOROUGH, DEPTH_DEEP):
            assert build_researcher_chain(depth)[2] == "flash"
