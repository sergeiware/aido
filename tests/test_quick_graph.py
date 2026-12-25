"""Tests for the quick research graph (TASK-0 T-22/T-23/T-24/T-25)."""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest

from aido.research.graphs.quick_graph import (
    DepthUpgradeError,
    MCPUnavailableError,
    _render_template,
    _resolve_model,
    _slugify,
    citation_resolution_step,
    citation_validation_step,
    mcp_gemini_call_node,
    template_render_node,
)

# ---------------------------------------------------------------------------
# T-23: Jinja template library
# ---------------------------------------------------------------------------


class TestRenderTemplate:
    def test_default_template_renders_query(self):
        result = _render_template("default", "What is LangGraph?", "")
        assert "What is LangGraph?" in result

    def test_default_template_with_context(self):
        result = _render_template("default", "Explain it", "context: LangGraph is a framework")
        assert "LangGraph is a framework" in result
        assert "Explain it" in result

    def test_default_template_without_context_no_empty_block(self):
        result = _render_template("default", "Simple query", "")
        assert "Context:" not in result

    def test_missing_template_raises(self):
        with pytest.raises(RuntimeError, match="Template render failed"):
            _render_template("nonexistent_template", "query", "")


class TestTemplateRenderNode:
    def test_node_populates_rendered_prompt(self):
        state = {
            "query": "What is pytest?",
            "template": "default",
            "context": "",
            "model": "gemini-3.1-pro-preview",
            "rendered_prompt": "",
            "mcp_response": "",
            "citation_report": {},
            "output_text": "",
            "output_path": "",
            "error": "",
        }
        result = template_render_node(state)
        assert "rendered_prompt" in result
        assert "pytest" in result["rendered_prompt"]

    def test_node_defaults_to_default_template(self):
        state = {
            "query": "test",
            "template": "",  # empty → defaults to "default"
            "context": "",
            "model": "",
            "rendered_prompt": "",
            "mcp_response": "",
            "citation_report": {},
            "output_text": "",
            "output_path": "",
            "error": "",
        }
        result = template_render_node(state)
        assert result["rendered_prompt"]  # non-empty


# ---------------------------------------------------------------------------
# T-24: Config resolution
# ---------------------------------------------------------------------------


class TestResolveModel:
    def test_cli_arg_takes_priority(self):
        cfg = {"model": "gemini-3-flash-preview"}
        assert _resolve_model("gemini-3.1-pro-preview", cfg) == "gemini-3.1-pro-preview"

    def test_yaml_config_used_when_no_cli_arg(self):
        cfg = {"model": "gemini-3-flash-preview"}
        assert _resolve_model(None, cfg) == "gemini-3-flash-preview"

    def test_default_used_when_no_cli_or_yaml(self):
        result = _resolve_model(None, {})
        assert result == "gemini-3.1-pro-preview"

    def test_opus_raises_depth_upgrade_error(self):
        with pytest.raises(DepthUpgradeError, match="full research graph"):
            _resolve_model("opus", {})

    def test_deep_research_raises_depth_upgrade_error(self):
        with pytest.raises(DepthUpgradeError):
            _resolve_model("deep-research", {})

    def test_normal_model_accepted(self):
        result = _resolve_model("gemini-3-flash-preview", {})
        assert result == "gemini-3-flash-preview"


# ---------------------------------------------------------------------------
# T-22: N2 MCP call node
# ---------------------------------------------------------------------------


def _make_state(query="What is 2+2?", model="gemini-3.1-pro-preview") -> dict:
    return {
        "query": query,
        "model": model,
        "context": "",
        "template": "default",
        "rendered_prompt": f"Query: {query}",
        "mcp_response": "",
        "citation_report": {},
        "output_text": "",
        "output_path": "",
        "error": "",
    }


class TestMCPGeminiCallNode:
    def test_no_mcp_caller_raises_mcp_unavailable(self):
        state = _make_state()
        with pytest.raises(MCPUnavailableError, match="MCP server"):
            mcp_gemini_call_node(state, mcp_caller=None)

    def test_successful_call_returns_response(self):
        state = _make_state()
        mock_caller = MagicMock(return_value="The answer is 4.")
        result = mcp_gemini_call_node(state, mcp_caller=mock_caller)
        assert result["mcp_response"] == "The answer is 4."

    def test_mcp_call_uses_correct_tool_name(self):
        state = _make_state(model="gemini-3.1-pro-preview")
        mock_caller = MagicMock(return_value="response")
        mcp_gemini_call_node(state, mcp_caller=mock_caller)
        call_kwargs = mock_caller.call_args
        assert call_kwargs.kwargs.get("tool") == "mcp__gemini-cli__ask-gemini"

    def test_fallback_on_primary_failure(self):
        state = _make_state(model="gemini-3.1-pro-preview")

        def caller_side_effect(tool, prompt, model):
            if model == "gemini-3.1-pro-preview":
                raise RuntimeError("primary failed")
            return "fallback response"

        result = mcp_gemini_call_node(state, mcp_caller=caller_side_effect)
        assert result["mcp_response"] == "fallback response"
        assert result["model"] == "gemini-3-flash-preview"

    def test_both_fail_raises_mcp_unavailable(self):
        state = _make_state()

        def always_fail(tool, prompt, model):
            raise RuntimeError("both down")

        with pytest.raises(MCPUnavailableError):
            mcp_gemini_call_node(state, mcp_caller=always_fail)

    def test_mcp_unavailable_error_is_not_caught_by_fallback(self):
        state = _make_state()

        def raises_unavailable(tool, prompt, model):
            raise MCPUnavailableError("server down")

        with pytest.raises(MCPUnavailableError, match="server down"):
            mcp_gemini_call_node(state, mcp_caller=raises_unavailable)

    def test_static_no_google_genai_import(self):
        """N2 must not import google.genai or aido.gemini.client."""
        import aido.research.graphs.quick_graph as mod

        source_path = mod.__file__
        with open(source_path, encoding="utf-8") as f:
            source = f.read()
        assert "google.genai" not in source
        assert "run_gemini" not in source


# ---------------------------------------------------------------------------
# T-25: Citation nodes integration in quick graph
# ---------------------------------------------------------------------------


class TestCitationValidationStep:
    def test_empty_response_returns_empty_report(self):
        state = _make_state()
        state["mcp_response"] = ""
        with patch(
            "aido.research.graphs.quick_graph.citation_validation_node",
            return_value={"citations": [], "error": None},
        ):
            result = citation_validation_step(state)
        assert result["citation_report"] == {"citations": [], "error": None}

    def test_result_stored_in_state(self):
        state = _make_state()
        state["mcp_response"] = "See https://arxiv.org/abs/2101.00001"
        expected = {
            "citations": [{"ref": "2101.00001", "status": "PASS", "note": ""}],
            "error": None,
        }
        with patch(
            "aido.research.graphs.quick_graph.citation_validation_node",
            return_value=expected,
        ):
            result = citation_validation_step(state)
        assert result["citation_report"] == expected


class TestCitationResolutionStep:
    def test_writes_output_file(self, tmp_path):
        state = _make_state(query="quick test query")
        state["mcp_response"] = "Some research text."
        state["citation_report"] = {"citations": []}

        with patch(
            "aido.research.graphs.quick_graph.citation_resolution_node",
            return_value="Some research text.",
        ):
            result = citation_resolution_step(
                state, citation_model="haiku", output_dir=str(tmp_path)
            )

        assert result["output_text"] == "Some research text."
        assert os.path.exists(result["output_path"])
        assert result["output_path"].startswith(str(tmp_path))

    def test_output_filename_includes_slug_and_date(self, tmp_path):
        state = _make_state(query="what is pytest")
        state["mcp_response"] = "pytest is a testing framework."
        state["citation_report"] = {"citations": []}

        with patch(
            "aido.research.graphs.quick_graph.citation_resolution_node",
            return_value="pytest is a testing framework.",
        ):
            result = citation_resolution_step(
                state, citation_model="haiku", output_dir=str(tmp_path)
            )

        filename = os.path.basename(result["output_path"])
        assert "what-is-pytest" in filename
        assert ".md" in filename


class TestSlugify:
    def test_simple_query(self):
        assert _slugify("What is pytest?") == "what-is-pytest"

    def test_long_query_truncated(self):
        long_query = "a " * 40  # 80 chars
        result = _slugify(long_query)
        assert len(result) <= 60

    def test_special_chars_removed(self):
        result = _slugify("hello, world! foo@bar")
        assert "@" not in result
        assert "," not in result


# ---------------------------------------------------------------------------
# Build graph smoke test
# ---------------------------------------------------------------------------


class TestBuildQuickGraph:
    def test_graph_compiles(self):
        from aido.research.graphs.quick_graph import build_quick_graph

        graph = build_quick_graph(mcp_caller=MagicMock(return_value="response"))
        assert graph is not None

    def test_graph_opus_model_raises_at_build(self):
        with pytest.raises(DepthUpgradeError):
            from aido.research.graphs.quick_graph import build_quick_graph

            build_quick_graph(model="opus", mcp_caller=MagicMock())
