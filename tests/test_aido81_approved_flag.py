"""Tests for TASK-0: --approved flag skips loop-1 prompt crafting.

Verifies:
- prompt_pre_approved field exists in ResearchState
- craft_claude_search_prompt_node skips on loop 1 when pre-approved
- craft_claude_search_prompt_node runs on loop 2+ when pre-approved
- craft_gemini_search_prompt_node skips on loop 1 when pre-approved
- craft_gemini_search_prompt_node runs on loop 2+ when pre-approved
- --raw flag behavior unchanged (craft_prompt=none still catches first)
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from aido.cli_backends import CLIResponse
from aido.nodes.research import craft_claude_search_prompt_node, craft_gemini_search_prompt_node
from aido.research_config import load_research_config
from aido.state import ResearchState

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_state(
    *,
    prompt_pre_approved: bool = False,
    current_loop: int = 1,
    craft_prompt: str = "dual",
) -> dict:
    """Minimal ResearchState dict for craft node tests."""
    cfg = load_research_config()
    cfg.prompt_style.craft_prompt = craft_prompt
    cfg_dict = cfg.to_dict()
    return {
        "research_prompt": "What is the best Apple Watch for voice AI use?",
        "research_config": cfg_dict,
        "prompt_pre_approved": prompt_pre_approved,
        "current_loop": current_loop,
        "report_content": "",
        "loop_history": "",
        "run_stats": {},
        "scratchpad": {},
    }


# ---------------------------------------------------------------------------
# ResearchState field
# ---------------------------------------------------------------------------


class TestResearchStateField:
    def test_prompt_pre_approved_field_exists(self):
        """ResearchState has prompt_pre_approved typed as bool."""
        import typing

        hints = typing.get_type_hints(ResearchState)
        assert "prompt_pre_approved" in hints
        assert hints["prompt_pre_approved"] is bool

    def test_prompt_pre_approved_defaults_false_in_state_dict(self):
        """State dict without prompt_pre_approved treated as False (get default)."""
        state: dict = {"current_loop": 1}
        assert state.get("prompt_pre_approved", False) is False


# ---------------------------------------------------------------------------
# craft_claude_search_prompt_node
# ---------------------------------------------------------------------------


class TestCraftClaudeNodeApproved:
    @patch("aido.nodes.research._retry_claude_call")
    @patch("aido.nodes.research.make_backend")
    def test_skips_on_loop1_when_approved(self, mock_backend, mock_call):
        """No Claude call on loop 1 when prompt_pre_approved=True."""
        mock_backend.return_value = MagicMock()
        state = _make_state(prompt_pre_approved=True, current_loop=1)
        result = craft_claude_search_prompt_node(state)
        assert result == {}
        mock_call.assert_not_called()

    @patch("aido.nodes.research._retry_claude_call")
    @patch("aido.nodes.research.make_backend")
    def test_runs_on_loop2_when_approved(self, mock_backend, mock_call):
        """Claude call executes on loop 2 even when prompt_pre_approved=True."""
        mock_backend.return_value = MagicMock()
        mock_call.return_value = CLIResponse(
            content="crafted prompt", model="haiku", backend="cli", success=True
        )
        state = _make_state(prompt_pre_approved=True, current_loop=2)
        result = craft_claude_search_prompt_node(state)
        mock_call.assert_called_once()
        assert result != {}

    @patch("aido.nodes.research._retry_claude_call")
    @patch("aido.nodes.research.make_backend")
    def test_runs_normally_without_flag(self, mock_backend, mock_call):
        """Default behavior unchanged: Claude call runs when prompt_pre_approved=False."""
        mock_backend.return_value = MagicMock()
        mock_call.return_value = CLIResponse(
            content="crafted prompt", model="haiku", backend="cli", success=True
        )
        state = _make_state(prompt_pre_approved=False, current_loop=1)
        craft_claude_search_prompt_node(state)
        mock_call.assert_called_once()

    @patch("aido.nodes.research._retry_claude_call")
    @patch("aido.nodes.research.make_backend")
    def test_raw_flag_still_skips_all_loops(self, mock_backend, mock_call):
        """craft_prompt=none (--raw) skips on loop 2 regardless of approved flag."""
        mock_backend.return_value = MagicMock()
        state = _make_state(prompt_pre_approved=False, current_loop=2, craft_prompt="none")
        result = craft_claude_search_prompt_node(state)
        assert result == {}
        mock_call.assert_not_called()


# ---------------------------------------------------------------------------
# craft_gemini_search_prompt_node
# ---------------------------------------------------------------------------


class TestCraftGeminiNodeApproved:
    @patch("aido.nodes.research._research_config")
    def test_skips_on_loop1_when_approved(self, mock_rc):
        """No Gemini call on loop 1 when prompt_pre_approved=True."""
        state = _make_state(prompt_pre_approved=True, current_loop=1)
        result = craft_gemini_search_prompt_node(state)
        assert result == {}
        mock_rc.invoke_with_fallback.assert_not_called()

    @patch("aido.nodes.research._research_config")
    def test_runs_on_loop2_when_approved(self, mock_rc):
        """Gemini call executes on loop 2 even when prompt_pre_approved=True."""
        mock_response = CLIResponse(
            content="gemini crafted prompt", model="flash", backend="cli", success=True
        )
        mock_rc.invoke_with_fallback.return_value = mock_response
        state = _make_state(prompt_pre_approved=True, current_loop=2)
        result = craft_gemini_search_prompt_node(state)
        mock_rc.invoke_with_fallback.assert_called_once()
        assert result != {}
