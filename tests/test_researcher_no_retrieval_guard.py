"""Regression tests for the silent-no-retrieval guard in researcher_node.

Catches the failure mode where web_search tools are provided but the model
exits with stop_reason="satisfied" after zero retrieval activity — producing
training-data-only synthesis. Reproduces the 2026-06-03 refine incident
(thread 4716bd61) where round 1 of a thorough refine returned 19,671 chars
of pure-training-data synthesis after 1 round, 0 tool_use, 0 server_tool_use.

The guard is implemented at the end of researcher_node:
- Counts ``tool_use_rounds`` (loop iterations whose api_stop_reason was "tool_use")
- Counts ``server_tool_use_blocks`` (server-side blocks in any response)
- TASK-0: drives a bounded self-heal retry, then raises ``SystemExit`` when
  (ANY retrieval tool offered — web_fetch included, T-03) AND (total retrieval == 0)
  AND (stop_reason in {"satisfied", "depth_limit"}) AND require_retrieval=True,
  after ``max_retrieval_retries`` self-heal attempts are exhausted.
"""

from unittest.mock import MagicMock

import pytest

from aido.nodes.researcher import _count_server_tool_use_blocks

# ---------------------------------------------------------------------------
# Helper-level tests — _count_server_tool_use_blocks
# ---------------------------------------------------------------------------


def _block(btype: str):
    b = MagicMock()
    b.type = btype
    return b


def _response(blocks):
    r = MagicMock()
    r.content = blocks
    return r


class TestCountServerToolUseBlocks:
    """Counting server-side tool_use blocks for the retrieval guard."""

    def test_empty_response_returns_zero(self):
        assert _count_server_tool_use_blocks(_response([])) == 0

    def test_none_content_returns_zero(self):
        r = MagicMock()
        r.content = None
        assert _count_server_tool_use_blocks(r) == 0

    def test_text_only_returns_zero(self):
        assert _count_server_tool_use_blocks(_response([_block("text"), _block("text")])) == 0

    def test_client_tool_use_not_counted(self):
        """tool_use (client-side) is NOT a server_tool_use block; counted separately
        via tool_use_rounds in the loop."""
        assert _count_server_tool_use_blocks(_response([_block("tool_use")])) == 0

    def test_single_server_tool_use_block(self):
        assert _count_server_tool_use_blocks(_response([_block("server_tool_use")])) == 1

    def test_multiple_server_tool_use_blocks(self):
        assert (
            _count_server_tool_use_blocks(
                _response([_block("text"), _block("server_tool_use"), _block("server_tool_use")])
            )
            == 2
        )

    def test_prefix_match_for_future_variants(self):
        """Defensive: match any ``server_tool_use*`` for forward-compat with
        minor SDK shape evolution."""
        assert _count_server_tool_use_blocks(_response([_block("server_tool_use_v2")])) == 1
        assert _count_server_tool_use_blocks(_response([_block("server_tool_use_web_search")])) == 1


# ---------------------------------------------------------------------------
# End-to-end guard test — researcher_node raises SystemExit on silent failure
# ---------------------------------------------------------------------------


@pytest.fixture
def base_state():
    """Minimal state for researcher_node invocation."""
    return {
        "research_prompt": "Test query",
        "research_config": {
            "researcher": {
                "model": "opus",
                "effort": "high",
                "max_rounds": 10,
            },
            "backend": {},
            "claude_thinking": {"researcher": "high"},
            "claude_api": {"thinking": {"researcher": 8000}, "max_tokens": 8192},
            "retries": {"claude_researcher": 0, "claude_api_throttle": 0},
            "timeouts": {"claude_call_s": 60, "compile_call_s": 60},
        },
    }


def _mk_end_turn_response(text: str = "I already know the answer from training data."):
    """Build a response that exits with end_turn and zero tool activity.

    Models a researcher that decided not to use any tools.
    """
    text_block = MagicMock()
    text_block.type = "text"
    text_block.text = text
    response = MagicMock()
    response.content = [text_block]
    response.stop_reason = "end_turn"
    response.stop_sequence = None
    return response


class TestSilentNoRetrievalGuard:
    """The guard fails loud when web_search is offered but model never retrieves."""

    def test_guard_raises_when_web_search_offered_and_no_retrieval(self, base_state, monkeypatch):
        """Reproduces the 2026-06-03 refine incident (thread 4716bd61):
        web_search tools provided, model exits end_turn with 0 tool_use rounds
        and 0 server_tool_use blocks → SystemExit with actionable message."""
        from aido.nodes import researcher

        # Force native mode so tools list includes _WEB_SEARCH_TOOL.
        monkeypatch.setattr(researcher, "_web_search_mode", lambda *a, **kw: "native")

        # Mock backend that returns end_turn after 1 round with no tool use.
        fake_backend = MagicMock()
        fake_backend.supports_web_search = True
        fake_backend.supports_thinking = True
        fake_backend.create.return_value = _mk_end_turn_response(
            "Training-data answer with no retrieval — at least 300 chars to "
            "exceed _MIN_COMPILED_CHARS threshold and avoid the compile-draft "
            "fallback. " * 5
        )
        monkeypatch.setattr(researcher, "make_backend", lambda cfg: fake_backend)
        monkeypatch.setattr(
            researcher, "resolve_claude_model", lambda alias, **kw: "claude-opus-4-7"
        )

        with pytest.raises(SystemExit) as exc_info:
            researcher.researcher_node(base_state)

        msg = str(exc_info.value)
        assert "silent-no-retrieval" in msg.lower()
        assert "tool_use_rounds:" in msg
        assert "server_tool_use_blocks:" in msg
        assert "Recovery:" in msg

    def test_guard_skipped_when_require_retrieval_false(self, base_state, monkeypatch):
        """Opt-out: researcher.require_retrieval = false bypasses the guard
        for cases where training-data synthesis is genuinely intended."""
        from aido.nodes import researcher

        monkeypatch.setattr(researcher, "_web_search_mode", lambda *a, **kw: "native")

        fake_backend = MagicMock()
        fake_backend.supports_web_search = True
        fake_backend.supports_thinking = True
        fake_backend.create.return_value = _mk_end_turn_response(
            "Training-data synthesis is intentional here. " * 10
        )
        monkeypatch.setattr(researcher, "make_backend", lambda cfg: fake_backend)
        monkeypatch.setattr(
            researcher, "resolve_claude_model", lambda alias, **kw: "claude-opus-4-7"
        )

        base_state["research_config"]["researcher"]["require_retrieval"] = False
        # Should NOT raise.
        result = researcher.researcher_node(base_state)
        assert "researcher_draft" in result

    def test_guard_fires_in_web_fetch_only_mode(self, base_state, monkeypatch):
        """TASK-0 T-03: the guard's coverage hole is closed. Even in
        web_search_mode='none' (tools = [_WEB_FETCH_TOOL] only), a zero-retrieval
        satisfied exit with require_retrieval=true now engages the self-heal and,
        on exhaustion, fails loud — it is NOT silently skipped as before."""
        from aido.nodes import researcher

        # Force "none" mode so tools = [_WEB_FETCH_TOOL] only (no web_search).
        monkeypatch.setattr(researcher, "_web_search_mode", lambda *a, **kw: "none")
        # Keep the test fast: a single self-heal attempt before the loud abort.
        base_state["research_config"]["researcher"]["max_retrieval_retries"] = 0

        fake_backend = MagicMock()
        fake_backend.supports_web_search = False
        fake_backend.supports_thinking = True
        fake_backend.create.return_value = _mk_end_turn_response(
            "No web search needed — answered directly. " * 10
        )
        monkeypatch.setattr(researcher, "make_backend", lambda cfg: fake_backend)
        monkeypatch.setattr(
            researcher, "resolve_claude_model", lambda alias, **kw: "claude-opus-4-7"
        )

        with pytest.raises(SystemExit) as exc_info:
            researcher.researcher_node(base_state)
        assert "silent-no-retrieval" in str(exc_info.value).lower()

    def test_guard_passes_when_server_tool_use_blocks_present(self, base_state, monkeypatch):
        """If the model used native server-side web_search (returned as
        server_tool_use content blocks), retrieval count is non-zero → no guard."""
        from aido.nodes import researcher

        monkeypatch.setattr(researcher, "_web_search_mode", lambda *a, **kw: "native")

        # Response with both text and a server_tool_use block.
        text_block = MagicMock()
        text_block.type = "text"
        text_block.text = "Synthesis grounded in server-side web_search. " * 10
        sts_block = MagicMock()
        sts_block.type = "server_tool_use"

        response = MagicMock()
        response.content = [text_block, sts_block]
        response.stop_reason = "end_turn"
        response.stop_sequence = None

        fake_backend = MagicMock()
        fake_backend.supports_web_search = True
        fake_backend.supports_thinking = True
        fake_backend.create.return_value = response
        monkeypatch.setattr(researcher, "make_backend", lambda cfg: fake_backend)
        monkeypatch.setattr(
            researcher, "resolve_claude_model", lambda alias, **kw: "claude-opus-4-7"
        )

        # Should NOT raise.
        result = researcher.researcher_node(base_state)
        assert "researcher_draft" in result
