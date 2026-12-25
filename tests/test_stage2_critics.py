"""Tests for Stage 2 batch critics node (TASK-0 T-04, T-05)."""

import json
from unittest.mock import MagicMock, patch

from aido.nodes.stage2_critics import (
    _get_vantage_points,
    _render_prompt,
    stage2_critic_batch_node,
)
from aido.research.backends import CLIBridgeBackend, UnsupportedOperationError

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_state(
    gap="Gemini found gaps in X and Y.",
    query="What is the best approach for Z?",
    depth="deep",
    critic_mode="stage2",
    web_search=False,
    max_searches=3,
    backend="cc_agent",
):
    vantage_points = {
        "deep": ["conventional", "contrarian", "historical", "adjacent", "skeptic"],
        "thorough": ["contrarian", "skeptic", "adjacent"],
        "normal": [],
    }
    return {
        "research_prompt": query,
        "gemini_gap_prompt": gap,
        "depth": depth,
        "research_config": {
            "backend": {"backend": backend},
            "stage2_critics": {
                "critic_mode": critic_mode,
                "web_search": web_search,
                "max_searches_per_critic": max_searches,
                "vantage_points": vantage_points,
            },
        },
    }


def _mock_batch_result(text: str):
    """Build a minimal mock batch result message."""
    msg = MagicMock()
    block = MagicMock()
    block.type = "text"
    block.text = text
    msg.content = [block]
    return msg


# ---------------------------------------------------------------------------
# _get_vantage_points
# ---------------------------------------------------------------------------


class TestGetVantagePoints:
    def test_deep_returns_all_five(self):
        cfg = _make_state()["research_config"]
        pts = _get_vantage_points(cfg, "deep")
        assert len(pts) == 5
        assert "conventional" in pts
        assert "contrarian" in pts

    def test_thorough_returns_three(self):
        cfg = _make_state()["research_config"]
        pts = _get_vantage_points(cfg, "thorough")
        assert len(pts) == 3
        assert "contrarian" in pts
        assert "skeptic" in pts
        assert "adjacent" in pts

    def test_normal_returns_empty(self):
        cfg = _make_state()["research_config"]
        pts = _get_vantage_points(cfg, "normal")
        assert pts == []

    def test_unknown_depth_returns_empty(self):
        cfg = _make_state()["research_config"]
        pts = _get_vantage_points(cfg, "quick")
        assert pts == []


# ---------------------------------------------------------------------------
# _render_prompt — T-05: web search config
# ---------------------------------------------------------------------------


class TestRenderPrompt:
    def test_renders_without_web_search(self):
        prompt = _render_prompt(
            "contrarian", "Topic", "Gap text.", web_search=False, max_searches=3
        )
        assert "Topic" in prompt
        assert "Gap text." in prompt
        assert "contrarian" in prompt.lower()
        # web search instructions should NOT appear
        assert "search the web" not in prompt.lower()

    def test_renders_with_web_search(self):
        prompt = _render_prompt("skeptic", "Topic", "Gap text.", web_search=True, max_searches=5)
        assert "search the web" in prompt.lower()
        assert "5" in prompt  # max_searches appears

    def test_each_perspective_has_unique_framing(self):
        prompts = {}
        for perspective in ["conventional", "contrarian", "historical", "adjacent", "skeptic"]:
            prompts[perspective] = _render_prompt(
                perspective, "Q", "G", web_search=False, max_searches=3
            )
        # Each prompt must be distinct
        assert len(set(prompts.values())) == 5

    def test_all_perspectives_render_without_error(self):
        for perspective in ["conventional", "contrarian", "historical", "adjacent", "skeptic"]:
            p = _render_prompt(perspective, "Query", "Gap analysis here.", False, 3)
            assert len(p) > 50


# ---------------------------------------------------------------------------
# stage2_critic_batch_node
# ---------------------------------------------------------------------------


class TestStage2CriticBatchNode:
    def test_returns_empty_when_no_gap_analysis(self):
        state = _make_state(gap="")
        result = stage2_critic_batch_node(state)
        assert result.get("claude_cross_review") == ""

    def test_returns_empty_when_normal_depth(self):
        state = _make_state(depth="normal")
        result = stage2_critic_batch_node(state)
        assert result.get("claude_cross_review") == ""

    def test_fallback_to_e2_when_batch_not_supported(self):
        state = _make_state(depth="deep")
        with patch("aido.nodes.stage2_critics.make_backend") as mock_make:
            mock_backend = MagicMock(spec=CLIBridgeBackend)
            mock_backend.supports_batch = False
            mock_make.return_value = mock_backend

            # The fallback import is lazy, so patch at the source module
            with patch("aido.nodes.research.cross_review_claude_node") as mock_e2:
                mock_e2.return_value = {"claude_cross_review": "fallback result"}
                result = stage2_critic_batch_node(state)

        assert result["claude_cross_review"] == "fallback result"

    def test_fallback_to_e2_on_unsupported_operation_error(self):
        state = _make_state(depth="deep")
        with patch("aido.nodes.stage2_critics.make_backend") as mock_make:
            mock_backend = MagicMock()
            mock_backend.supports_batch = True
            mock_backend.batch_create.side_effect = UnsupportedOperationError("no batch")
            mock_make.return_value = mock_backend

            with patch("aido.nodes.research.cross_review_claude_node") as mock_e2:
                mock_e2.return_value = {"claude_cross_review": "e2 result"}
                result = stage2_critic_batch_node(state)

        assert result["claude_cross_review"] == "e2 result"

    def test_batch_mode_submits_five_requests_for_deep(self):
        state = _make_state(depth="deep")
        submitted_requests = []

        critic_json = json.dumps(
            {
                "perspective": "conventional",
                "findings": [{"severity": "high", "description": "issue"}],
                "challenge_count": 1,
            }
        )
        mock_results = [_mock_batch_result(critic_json)] * 5

        with patch("aido.nodes.stage2_critics.make_backend") as mock_make:
            mock_backend = MagicMock()
            mock_backend.supports_batch = True
            mock_backend.batch_create.side_effect = lambda reqs: (
                submitted_requests.extend(reqs),
                mock_results,
            )[1]
            mock_make.return_value = mock_backend

            stage2_critic_batch_node(state)

        assert len(submitted_requests) == 5
        perspectives_submitted = [r["custom_id"] for r in submitted_requests]
        assert set(perspectives_submitted) == {
            "conventional",
            "contrarian",
            "historical",
            "adjacent",
            "skeptic",
        }

    def test_batch_mode_submits_three_requests_for_thorough(self):
        state = _make_state(depth="thorough")
        submitted_requests = []

        critic_json = json.dumps(
            {"perspective": "contrarian", "findings": [], "challenge_count": 0}
        )
        mock_results = [_mock_batch_result(critic_json)] * 3

        with patch("aido.nodes.stage2_critics.make_backend") as mock_make:
            mock_backend = MagicMock()
            mock_backend.supports_batch = True
            mock_backend.batch_create.side_effect = lambda reqs: (
                submitted_requests.extend(reqs),
                mock_results,
            )[1]
            mock_make.return_value = mock_backend

            stage2_critic_batch_node(state)

        assert len(submitted_requests) == 3

    def test_aggregates_findings_from_all_critics(self):
        state = _make_state(depth="thorough")
        perspectives = ["contrarian", "skeptic", "adjacent"]

        mock_results = []
        for p in perspectives:
            c_json = json.dumps(
                {
                    "perspective": p,
                    "findings": [{"severity": "high", "description": f"{p} finding"}],
                    "challenge_count": 1,
                }
            )
            mock_results.append(_mock_batch_result(c_json))

        with patch("aido.nodes.stage2_critics.make_backend") as mock_make:
            mock_backend = MagicMock()
            mock_backend.supports_batch = True
            mock_backend.batch_create.return_value = mock_results
            mock_make.return_value = mock_backend

            result = stage2_critic_batch_node(state)

        combined = result["claude_cross_review"]
        assert "contrarian" in combined.lower()
        assert "skeptic" in combined.lower()
        assert "adjacent" in combined.lower()

    def test_returns_sprt_challenge_history(self):
        state = _make_state(depth="thorough")
        perspectives = ["contrarian", "skeptic", "adjacent"]

        mock_results = []
        for p in perspectives:
            c_json = json.dumps(
                {
                    "perspective": p,
                    "findings": [{"severity": "medium", "description": "x"}],
                    "challenge_count": 2,
                }
            )
            mock_results.append(_mock_batch_result(c_json))

        with patch("aido.nodes.stage2_critics.make_backend") as mock_make:
            mock_backend = MagicMock()
            mock_backend.supports_batch = True
            mock_backend.batch_create.return_value = mock_results
            mock_make.return_value = mock_backend

            result = stage2_critic_batch_node(state)

        assert "sprt_challenge_history" in result
        assert result["sprt_challenge_history"] == [6]  # 3 critics × 2 each

    def test_handles_none_batch_result_gracefully(self):
        state = _make_state(depth="thorough")
        mock_results = [None, None, None]  # all failed

        with patch("aido.nodes.stage2_critics.make_backend") as mock_make:
            mock_backend = MagicMock()
            mock_backend.supports_batch = True
            mock_backend.batch_create.return_value = mock_results
            mock_make.return_value = mock_backend

            result = stage2_critic_batch_node(state)

        # Should not raise; output may be empty
        assert "claude_cross_review" in result

    def test_web_search_config_propagated_to_prompt(self):
        state = _make_state(depth="thorough", web_search=True, max_searches=4)
        submitted_requests = []

        mock_results = [
            _mock_batch_result(json.dumps({"perspective": p, "findings": [], "challenge_count": 0}))
            for p in ["contrarian", "skeptic", "adjacent"]
        ]

        with patch("aido.nodes.stage2_critics.make_backend") as mock_make:
            mock_backend = MagicMock()
            mock_backend.supports_batch = True
            mock_backend.batch_create.side_effect = lambda reqs: (
                submitted_requests.extend(reqs),
                mock_results,
            )[1]
            mock_make.return_value = mock_backend

            stage2_critic_batch_node(state)

        # Each prompt should contain web search instructions
        for req in submitted_requests:
            prompt_text = req["params"]["messages"][0]["content"]
            assert "search the web" in prompt_text.lower(), (
                f"Prompt missing web search: {prompt_text[:200]}"
            )
