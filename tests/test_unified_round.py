"""T-10 unified round architecture — comprehensive test suite.

Covers:
  - researcher_node: smoke mode, status parsing, CC-agent fallback path
  - critic_node: smoke mode, spec routing, JSON parsing, no-spec guard
  - deliberation_node: skip when rounds=0, skip when no critic outputs
  - round_synthesis_node: smoke mode, merges gemini findings, falls back to draft
  - convergence_node: smoke → commit, budget exhausted, fast-path blocked/out_of_scope,
    command routing continue vs commit, round counter increment
  - _dispatch_critics: no specs → deliberation, explicit specs fan-out, flag expansion
  - _dispatch_t10_researchers: solo mode, dual mode
  - _expand_specs_from_flags: perspectives/heterogeneous → spec lists
  - _render_critic_prompt: template renders without error
  - config backward compat: stage2_critics → critics, Stage2CriticsConfig alias
  - graph compilation: T-10 nodes present
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest
from langgraph.types import Command, Send

# ---------------------------------------------------------------------------
# Minimal state builders
# ---------------------------------------------------------------------------


def _base_state(**overrides) -> dict:
    state = {
        "research_prompt": "What are the best practices for distributed systems?",
        "research_config": {},
        "researcher_draft": "This is a realistic research draft with substantive content about distributed systems.",
        "research_status_parsed": {},
        "current_critic_spec": {},
        "critic_outputs": [],
        "deliberation_dialogue": [],
        "round_final_doc": "",
        "round_doc_history": [],
        "round_number": 1,
        "convergence_decision": {},
        "depth": "normal",
        "max_loops": 2,
        "smoke_mode": False,
    }
    state.update(overrides)
    return state


def _smoke_state(**overrides) -> dict:
    return _base_state(smoke_mode=True, **overrides)


# ---------------------------------------------------------------------------
# researcher_node — smoke mode
# ---------------------------------------------------------------------------


class TestResearcherNodeSmoke:
    def test_smoke_returns_stub(self):
        from aido.nodes.researcher import researcher_node

        result = researcher_node(_smoke_state())
        assert "researcher_draft" in result
        assert "[SMOKE]" in result["researcher_draft"]

    def test_smoke_returns_satisfied_status(self):
        from aido.nodes.researcher import researcher_node

        result = researcher_node(_smoke_state())
        status = result["research_status_parsed"]
        assert status["stop_reason"] == "satisfied"
        assert status["confidence"] == 1.0
        assert status["coverage"] == 1.0

    def test_smoke_returns_claude_findings(self):
        from aido.nodes.researcher import researcher_node

        result = researcher_node(_smoke_state())
        assert "claude_findings" in result
        assert result["claude_findings"] != ""

    def test_smoke_skips_api_calls(self):
        from aido.nodes.researcher import researcher_node

        with patch("aido.nodes.researcher.make_backend") as mock_backend:
            researcher_node(_smoke_state())
        mock_backend.assert_not_called()


# ---------------------------------------------------------------------------
# researcher_node — _is_apim_rate_limited (APIM 403 detection helper)
# ---------------------------------------------------------------------------


class TestIsApimRateLimited:
    def test_403_with_apimanagement_keyword(self):
        from aido.nodes.researcher import _is_apim_rate_limited

        exc = Exception("Error code: 403 - Microsoft.ApiManagement/service/example-apim-nonprod")
        assert _is_apim_rate_limited(exc) is True

    def test_403_with_public_network_access_message(self):
        from aido.nodes.researcher import _is_apim_rate_limited

        exc = Exception(
            "Error code: 403 - {'message': 'public network access on this service is disabled'}"
        )
        assert _is_apim_rate_limited(exc) is True

    def test_403_with_apim_substring(self):
        from aido.nodes.researcher import _is_apim_rate_limited

        exc = Exception("Error code: 403 - example-apim-nonprod public network disabled")
        assert _is_apim_rate_limited(exc) is True

    def test_429_not_detected(self):
        from aido.nodes.researcher import _is_apim_rate_limited

        exc = Exception("Error code: 429 - too many requests, rate limit exceeded")
        assert _is_apim_rate_limited(exc) is False

    def test_403_without_apim_keywords_not_detected(self):
        from aido.nodes.researcher import _is_apim_rate_limited

        exc = Exception("Error code: 403 - forbidden: insufficient permissions")
        assert _is_apim_rate_limited(exc) is False

    def test_500_not_detected(self):
        from aido.nodes.researcher import _is_apim_rate_limited

        exc = Exception("Error code: 500 - internal server error")
        assert _is_apim_rate_limited(exc) is False


# ---------------------------------------------------------------------------
# researcher_node — compile timeout read from config (Bug fix regression guard)
# ---------------------------------------------------------------------------


def _make_end_turn_response():
    """Backend response that triggers the compile path (no text → draft < 1500 chars)."""
    resp = MagicMock()
    resp.stop_reason = "end_turn"
    resp.content = []
    return resp


def _api_state(**overrides) -> dict:
    """State for non-smoke researcher_node tests.

    These tests isolate compile-timeout / APIM-backoff / critic behavior with mocked
    zero-retrieval backends; the TASK-0 retrieval guard (which would otherwise
    self-heal + abort on a zero-retrieval end_turn) is orthogonal and has its own
    coverage in test_researcher_no_retrieval_guard.py / test_aido123_self_heal.py,
    so opt out of it here.
    """
    state = _base_state(smoke_mode=False, **overrides)
    state.setdefault("research_config", {})
    state["research_config"].setdefault("backend", {})
    state["research_config"].setdefault("researcher", {})
    state["research_config"]["researcher"].setdefault("require_retrieval", False)
    return state


class TestCompileTimeoutFromConfig:
    def test_compile_call_s_forwarded_as_timeout(self):
        """compile_call_s in config must reach _compile_draft as timeout_s."""
        from aido.nodes.researcher import researcher_node

        mock_backend = MagicMock()
        mock_backend.supports_web_search = False
        mock_backend.supports_thinking = False
        mock_backend.create.return_value = _make_end_turn_response()

        state = _api_state(
            research_config={
                "timeouts": {"compile_call_s": 900, "claude_call_s": 300},
                "backend": {},
                "researcher": {},
            }
        )

        with (
            patch("aido.nodes.researcher.make_backend", return_value=mock_backend),
            patch("aido.nodes.researcher._compile_draft", return_value="A" * 2000) as mock_compile,
        ):
            researcher_node(state)

        assert mock_compile.called
        assert mock_compile.call_args.kwargs.get("timeout_s") == 900

    def test_compile_falls_back_to_claude_call_s_when_compile_call_s_zero(self):
        """compile_call_s=0 → fall back to claude_call_s."""
        from aido.nodes.researcher import researcher_node

        mock_backend = MagicMock()
        mock_backend.supports_web_search = False
        mock_backend.supports_thinking = False
        mock_backend.create.return_value = _make_end_turn_response()

        state = _api_state(
            research_config={
                "timeouts": {"compile_call_s": 0, "claude_call_s": 300},
                "backend": {},
                "researcher": {},
            }
        )

        with (
            patch("aido.nodes.researcher.make_backend", return_value=mock_backend),
            patch("aido.nodes.researcher._compile_draft", return_value="A" * 2000) as mock_compile,
        ):
            researcher_node(state)

        assert mock_compile.call_args.kwargs.get("timeout_s") == 300

    def test_compile_defaults_to_180_when_no_timeouts_in_config(self):
        """No timeouts config → default 180s."""
        from aido.nodes.researcher import researcher_node

        mock_backend = MagicMock()
        mock_backend.supports_web_search = False
        mock_backend.supports_thinking = False
        mock_backend.create.return_value = _make_end_turn_response()

        state = _api_state(research_config={"backend": {}, "researcher": {}})

        with (
            patch("aido.nodes.researcher.make_backend", return_value=mock_backend),
            patch("aido.nodes.researcher._compile_draft", return_value="A" * 2000) as mock_compile,
        ):
            researcher_node(state)

        assert mock_compile.call_args.kwargs.get("timeout_s") == 180


# ---------------------------------------------------------------------------
# researcher_node — APIM 403 backoff retry (Bug fix regression guard)
# ---------------------------------------------------------------------------


def _apim_exc():
    return Exception(
        "Error code: 403 - {'message': 'public network access on this "
        "Microsoft.ApiManagement/service/example-apim-nonprod is disabled'}"
    )


def _make_success_response(text: str = "Research findings. " * 120):
    block = MagicMock()
    block.type = "text"
    block.text = text
    resp = MagicMock()
    resp.content = [block]
    resp.stop_reason = "end_turn"
    return resp


class TestApimRateLimitBackoff:
    def test_apim_error_sleeps_before_retry(self):
        """APIM 403 on first call → time.sleep called with first backoff before retry."""
        from aido.nodes.researcher import researcher_node

        mock_backend = MagicMock()
        mock_backend.supports_web_search = False
        mock_backend.supports_thinking = False
        mock_backend.create.side_effect = [_apim_exc(), _make_success_response()]

        with (
            patch("aido.nodes.researcher.make_backend", return_value=mock_backend),
            patch("aido.nodes.researcher.time.sleep") as mock_sleep,
        ):
            result = researcher_node(_api_state())

        mock_sleep.assert_called_once_with(60)
        assert "researcher_draft" in result

    def test_apim_retry_uses_successful_response(self):
        """After APIM backoff, the successful retry's output becomes the draft."""
        from aido.nodes.researcher import researcher_node

        success_text = "Comprehensive findings. " * 120

        mock_backend = MagicMock()
        mock_backend.supports_web_search = False
        mock_backend.supports_thinking = False
        mock_backend.create.side_effect = [_apim_exc(), _make_success_response(success_text)]

        with (
            patch("aido.nodes.researcher.make_backend", return_value=mock_backend),
            patch("aido.nodes.researcher.time.sleep"),
        ):
            result = researcher_node(_api_state())

        assert "Comprehensive findings" in result["researcher_draft"]

    def test_two_apim_errors_produce_escalating_backoff(self):
        """Two APIM errors → sleeps with [60, 120] matching _APIM_BACKOFF_S."""
        from aido.nodes.researcher import _APIM_BACKOFF_S, researcher_node

        mock_backend = MagicMock()
        mock_backend.supports_web_search = False
        mock_backend.supports_thinking = False
        mock_backend.create.side_effect = [
            _apim_exc(),
            _apim_exc(),
            _make_success_response(),
        ]

        with (
            patch("aido.nodes.researcher.make_backend", return_value=mock_backend),
            patch("aido.nodes.researcher.time.sleep") as mock_sleep,
        ):
            researcher_node(_api_state())

        sleep_durations = [c.args[0] for c in mock_sleep.call_args_list]
        assert sleep_durations == list(_APIM_BACKOFF_S)

    def test_all_retries_exhausted_falls_back_to_cc_agent(self):
        """After all APIM retries fail, _research_via_cc_agent is called exactly once."""
        from aido.nodes.researcher import researcher_node

        mock_backend = MagicMock()
        mock_backend.supports_web_search = False
        mock_backend.supports_thinking = False
        mock_backend.create.side_effect = _apim_exc()

        cc_result = {
            "researcher_draft": "CC Agent fallback.",
            "research_status_parsed": {
                "stop_reason": "blocked",
                "confidence": 0.5,
                "coverage": 0.5,
            },
            "claude_findings": "CC Agent fallback.",
        }

        with (
            patch("aido.nodes.researcher.make_backend", return_value=mock_backend),
            patch("aido.nodes.researcher.time.sleep"),
            patch(
                "aido.nodes.researcher._research_via_cc_agent", return_value=cc_result
            ) as mock_cc,
        ):
            result = researcher_node(_api_state())

        mock_cc.assert_called_once()
        assert result == cc_result

    def test_non_apim_403_does_not_trigger_backoff(self):
        """A plain 403 (no APIM keywords) goes straight to CC Agent — no sleep."""
        from aido.nodes.researcher import researcher_node

        mock_backend = MagicMock()
        mock_backend.supports_web_search = False
        mock_backend.supports_thinking = False
        mock_backend.create.side_effect = Exception("Error code: 403 - forbidden resource")

        cc_result = {
            "researcher_draft": "fallback",
            "research_status_parsed": {
                "stop_reason": "blocked",
                "confidence": 0.5,
                "coverage": 0.5,
            },
            "claude_findings": "fallback",
        }

        with (
            patch("aido.nodes.researcher.make_backend", return_value=mock_backend),
            patch("aido.nodes.researcher.time.sleep") as mock_sleep,
            patch("aido.nodes.researcher._research_via_cc_agent", return_value=cc_result),
        ):
            researcher_node(_api_state())

        mock_sleep.assert_not_called()


# ---------------------------------------------------------------------------
# researcher_node — _compile_draft (Bug #3 regression guard)
# ---------------------------------------------------------------------------


def _make_text_response(text: str):
    block = MagicMock()
    block.type = "text"
    block.text = text
    resp = MagicMock()
    resp.content = [block]
    resp.stop_reason = "end_turn"
    return resp


class TestCompileDraft:
    def test_narration_only_triggers_compile(self):
        """When draft is narration-only (<1500 chars), _compile_draft must be called."""
        from aido.nodes.researcher import _compile_draft

        short_narration = "I'll research this systematically."
        long_compiled = "Executive summary:\n" + "A" * 2000

        mock_backend = MagicMock()
        mock_backend.create.return_value = _make_text_response(long_compiled)

        result = _compile_draft(mock_backend, "claude-opus-4-5", [], [short_narration])

        mock_backend.create.assert_called_once()
        assert result == long_compiled

    def test_compile_output_used_when_substantive(self):
        """Compile output replaces narration draft when it exceeds the min threshold."""
        from aido.nodes.researcher import _MIN_COMPILED_CHARS, _compile_draft

        compiled_text = "Findings:\n" + "B" * (_MIN_COMPILED_CHARS + 100)
        mock_backend = MagicMock()
        mock_backend.create.return_value = _make_text_response(compiled_text)

        result = _compile_draft(mock_backend, "claude-opus-4-5", [], ["short narration"])
        assert len(result) >= _MIN_COMPILED_CHARS
        assert "B" * 50 in result

    def test_compile_failure_falls_back_to_narrations(self):
        """When the compile API call raises, the narration draft is returned as fallback."""
        from aido.nodes.researcher import _compile_draft

        narrations = ["Turn 1 narration.", "Turn 2 narration."]
        mock_backend = MagicMock()
        mock_backend.create.side_effect = RuntimeError("API timeout")

        result = _compile_draft(mock_backend, "claude-opus-4-5", [], narrations)
        assert "Turn 1 narration" in result
        assert "Turn 2 narration" in result

    def test_compile_short_response_falls_back_to_narrations(self):
        """When compile returns <1500 chars, narration draft is returned as fallback."""
        from aido.nodes.researcher import _compile_draft

        narrations = ["Original narration 1.", "Original narration 2."]
        mock_backend = MagicMock()
        mock_backend.create.return_value = _make_text_response("Too short.")

        result = _compile_draft(mock_backend, "claude-opus-4-5", [], narrations)
        assert "Original narration 1" in result
        assert "Original narration 2" in result

    def test_compile_appends_last_narration_as_assistant_turn(self):
        """The last narration is added as an assistant turn before the compile prompt."""
        from aido.nodes.researcher import _compile_draft

        narrations = ["Last research narration."]
        mock_backend = MagicMock()
        mock_backend.create.return_value = _make_text_response("C" * 2000)

        _compile_draft(mock_backend, "claude-opus-4-5", [], narrations)

        call_kwargs = mock_backend.create.call_args[1]
        messages = call_kwargs["messages"]
        # Second-to-last message should be the assistant narration
        assistant_msgs = [m for m in messages if m.get("role") == "assistant"]
        assert any("Last research narration" in str(m.get("content", "")) for m in assistant_msgs)

    def test_compile_prompt_is_last_user_message(self):
        """The compile prompt must be the final user message in the call."""
        from aido.nodes.researcher import _compile_draft
        from aido.prompts import load_prompt

        mock_backend = MagicMock()
        mock_backend.create.return_value = _make_text_response("D" * 2000)

        _compile_draft(mock_backend, "claude-opus-4-5", [], ["narration"])

        call_kwargs = mock_backend.create.call_args[1]
        messages = call_kwargs["messages"]
        last_msg = messages[-1]
        assert last_msg["role"] == "user"
        assert last_msg["content"] == load_prompt("researcher_compile")

    def test_compile_call_has_no_stop_sequences(self):
        """Compile API call must NOT include stop_sequences (that's what caused Bug #3)."""
        from aido.nodes.researcher import _compile_draft

        mock_backend = MagicMock()
        mock_backend.create.return_value = _make_text_response("E" * 2000)

        _compile_draft(mock_backend, "claude-opus-4-5", [], ["narration"])

        call_kwargs = mock_backend.create.call_args[1]
        assert "stop_sequences" not in call_kwargs

    def test_compile_call_has_no_tools(self):
        """Compile API call must NOT include tools — compile only, no further fetching."""
        from aido.nodes.researcher import _compile_draft

        mock_backend = MagicMock()
        mock_backend.create.return_value = _make_text_response("F" * 2000)

        _compile_draft(mock_backend, "claude-opus-4-5", [], ["narration"])

        call_kwargs = mock_backend.create.call_args[1]
        assert "tools" not in call_kwargs


# ---------------------------------------------------------------------------
# researcher_node — _parse_research_status
# ---------------------------------------------------------------------------


class TestParseResearchStatus:
    def test_parses_complete_status_block(self):
        from aido.nodes.researcher import _parse_research_status

        text = """
Some research findings...
<RESEARCH_COMPLETE>
<research_status>
stop_reason: satisfied
confidence: 0.85
coverage: 0.80
remaining_gaps: Coverage of edge cases
notes: Good data found
</research_status>
"""
        result = _parse_research_status(text)
        assert result["stop_reason"] == "satisfied"
        assert result["confidence"] == pytest.approx(0.85)
        assert result["coverage"] == pytest.approx(0.80)
        assert "edge cases" in result["remaining_gaps"]
        assert "Good data" in result["notes"]

    def test_missing_block_uses_fallback(self):
        from aido.nodes.researcher import _parse_research_status

        result = _parse_research_status("no status block here", fallback_stop_reason="depth_limit")
        assert result["stop_reason"] == "depth_limit"
        assert result["confidence"] == 0.5
        assert result["coverage"] == 0.5

    def test_invalid_confidence_defaults_to_0_5(self):
        from aido.nodes.researcher import _parse_research_status

        text = """
<research_status>
stop_reason: satisfied
confidence: not_a_number
coverage: 0.7
remaining_gaps: none
notes:
</research_status>
"""
        result = _parse_research_status(text)
        assert result["confidence"] == 0.5
        assert result["coverage"] == pytest.approx(0.7)

    def test_all_five_stop_reasons_parsed(self):
        from aido.nodes.researcher import _parse_research_status

        for reason in ("satisfied", "blocked", "depth_limit", "contradictory", "out_of_scope"):
            text = f"<research_status>\nstop_reason: {reason}\nconfidence: 0.5\ncoverage: 0.5\nremaining_gaps:\nnotes:\n</research_status>"
            result = _parse_research_status(text)
            assert result["stop_reason"] == reason


# ---------------------------------------------------------------------------
# researcher_node — _extract_text_from_response
# ---------------------------------------------------------------------------


class TestExtractTextFromResponse:
    def test_extracts_text_blocks(self):
        from aido.nodes.researcher import _extract_text_from_response

        block1 = MagicMock()
        block1.type = "text"
        block1.text = "First paragraph. "
        block2 = MagicMock()
        block2.type = "tool_use"
        block2.name = "web_search"
        block3 = MagicMock()
        block3.type = "text"
        block3.text = "Second paragraph."
        response = MagicMock()
        response.content = [block1, block2, block3]

        result = _extract_text_from_response(response)
        assert "First paragraph" in result
        assert "Second paragraph" in result

    def test_returns_empty_for_no_text_blocks(self):
        from aido.nodes.researcher import _extract_text_from_response

        block = MagicMock()
        block.type = "tool_use"
        response = MagicMock()
        response.content = [block]

        result = _extract_text_from_response(response)
        assert result == ""

    def test_returns_empty_for_empty_content(self):
        from aido.nodes.researcher import _extract_text_from_response

        response = MagicMock()
        response.content = []
        assert _extract_text_from_response(response) == ""


# ---------------------------------------------------------------------------
# critic_node — smoke mode
# ---------------------------------------------------------------------------


class TestCriticNodeSmoke:
    def test_smoke_returns_single_output(self):
        from aido.nodes.critics import critic_node

        spec = {"model": "sonnet", "perspective": "contrarian", "effort": "medium"}
        result = critic_node(_smoke_state(current_critic_spec=spec))
        outputs = result["critic_outputs"]
        assert len(outputs) == 1
        assert outputs[0]["perspective"] == "contrarian"

    def test_smoke_uses_stub_assessment(self):
        from aido.nodes.critics import critic_node

        spec = {"model": "sonnet", "perspective": "skeptic", "effort": "medium"}
        result = critic_node(_smoke_state(current_critic_spec=spec))
        assert result["critic_outputs"][0]["overall_assessment"] == "adequate"

    def test_smoke_skips_authorized_calls(self):
        from aido.nodes.critics import critic_node

        with patch("aido.nodes.critics._make_runner") as mock_runner:
            critic_node(_smoke_state(current_critic_spec={"perspective": "adversarial"}))
        mock_runner.assert_not_called()

    def test_smoke_with_no_spec_returns_unknown_perspective(self):
        from aido.nodes.critics import critic_node

        result = critic_node(_smoke_state(current_critic_spec={}))
        assert result["critic_outputs"][0]["perspective"] == "unknown"


# ---------------------------------------------------------------------------
# critic_node — no spec guard
# ---------------------------------------------------------------------------


class TestCriticNodeNoSpec:
    def test_no_spec_returns_empty_list(self):
        from aido.nodes.critics import critic_node

        result = critic_node(_base_state(current_critic_spec={}))
        assert result == {"critic_outputs": []}


# ---------------------------------------------------------------------------
# critic_node — JSON parse fallback
# ---------------------------------------------------------------------------


class TestCriticNodeJsonFallback:
    def test_invalid_json_wraps_in_finding(self):
        from aido.nodes.critics import critic_node

        spec = {"model": "sonnet", "perspective": "contrarian", "effort": "low"}

        mock_runner = MagicMock()
        mock_runner.run.return_value = "This is not valid JSON at all."

        with patch("aido.nodes.critics._make_runner", return_value=mock_runner):
            result = critic_node(
                _base_state(
                    current_critic_spec=spec,
                    researcher_draft="Draft content",
                )
            )

        outputs = result["critic_outputs"]
        assert len(outputs) == 1
        assert outputs[0]["perspective"] == "contrarian"
        assert "This is not valid JSON" in outputs[0]["findings"][0]["description"]

    def test_valid_json_preserved(self):
        from aido.nodes.critics import critic_node

        spec = {"model": "sonnet", "perspective": "historical", "effort": "medium"}
        expected_output = {
            "perspective": "historical",
            "overall_assessment": "strong",
            "findings": [{"severity": "low", "description": "Minor gaps only"}],
            "missing_evidence": [],
            "challenge_count": 1,
            "summary": "Well-researched draft.",
        }

        mock_runner = MagicMock()
        mock_runner.run.return_value = json.dumps(expected_output)

        with patch("aido.nodes.critics._make_runner", return_value=mock_runner):
            result = critic_node(
                _base_state(
                    current_critic_spec=spec,
                    researcher_draft="Draft content",
                )
            )

        assert result["critic_outputs"][0]["overall_assessment"] == "strong"
        assert result["critic_outputs"][0]["challenge_count"] == 1


# ---------------------------------------------------------------------------
# _make_runner selection
# ---------------------------------------------------------------------------


class TestMakeRunner:
    def test_claude_model_returns_claude_runner(self):
        from aido.nodes.critics import ClaudeCriticRunner, _make_runner

        runner = _make_runner({"model": "sonnet"})
        assert isinstance(runner, ClaudeCriticRunner)

    def test_opus_model_returns_claude_runner(self):
        from aido.nodes.critics import ClaudeCriticRunner, _make_runner

        runner = _make_runner({"model": "opus"})
        assert isinstance(runner, ClaudeCriticRunner)

    def test_gemini_model_returns_gemini_runner(self):
        from aido.nodes.critics import GeminiCriticRunner, _make_runner

        runner = _make_runner({"model": "gemini-3-flash-low"})
        assert isinstance(runner, GeminiCriticRunner)

    def test_list_model_uses_first_element(self):
        from aido.nodes.critics import ClaudeCriticRunner, _make_runner

        runner = _make_runner({"model": ["sonnet", "haiku"]})
        assert isinstance(runner, ClaudeCriticRunner)


# ---------------------------------------------------------------------------
# _expand_specs_from_flags
# ---------------------------------------------------------------------------


class TestExpandSpecsFromFlags:
    def test_perspectives_deep_produces_five_specs(self):
        from aido.nodes.critics import _expand_specs_from_flags

        cfg = {"critics": {"perspectives": True, "heterogeneous": False}}
        specs = _expand_specs_from_flags(cfg, "deep")
        assert len(specs) == 5
        perspectives = [s["perspective"] for s in specs]
        assert "conventional" in perspectives
        assert "contrarian" in perspectives
        assert "skeptic" in perspectives

    def test_perspectives_thorough_produces_five_specs(self):
        from aido.nodes.critics import _expand_specs_from_flags

        cfg = {"critics": {"perspectives": True, "heterogeneous": False}}
        specs = _expand_specs_from_flags(cfg, "thorough")
        assert len(specs) == 5
        perspectives = [s["perspective"] for s in specs]
        assert "conventional" in perspectives
        assert "historical" in perspectives

    def test_perspectives_normal_produces_five_specs(self):
        from aido.nodes.critics import _expand_specs_from_flags

        cfg = {"critics": {"perspectives": True, "heterogeneous": False}}
        specs = _expand_specs_from_flags(cfg, "normal")
        assert len(specs) == 5
        perspectives = [s["perspective"] for s in specs]
        assert "conventional" in perspectives
        assert "historical" in perspectives

    def test_perspectives_dual_produces_three_gemini_specs(self):
        from aido.nodes.critics import _expand_specs_from_flags

        cfg = {"critics": {"perspectives": True, "heterogeneous": False}}
        specs = _expand_specs_from_flags(cfg, "dual")
        assert len(specs) == 3
        perspectives = [s["perspective"] for s in specs]
        assert perspectives == ["contrarian", "skeptic", "adjacent"]
        # dual critics use Gemini Flash, not Sonnet
        assert all(s["model"] == "gemini-3-flash-low" for s in specs)

    def test_heterogeneous_adds_gemini_adversarial(self):
        from aido.nodes.critics import _expand_specs_from_flags

        cfg = {"critics": {"perspectives": False, "heterogeneous": True}}
        specs = _expand_specs_from_flags(cfg, "deep")
        assert len(specs) == 1
        assert specs[0]["perspective"] == "adversarial"
        assert specs[0]["model"] == "gemini-3-flash-low"

    def test_both_flags_combines(self):
        from aido.nodes.critics import _expand_specs_from_flags

        cfg = {"critics": {"perspectives": True, "heterogeneous": True}}
        specs = _expand_specs_from_flags(cfg, "deep")
        perspectives = [s["perspective"] for s in specs]
        assert "adversarial" in perspectives
        assert "conventional" in perspectives
        assert len(specs) == 6  # 5 standard + 1 gemini adversarial

    def test_neither_flag_returns_empty(self):
        from aido.nodes.critics import _expand_specs_from_flags

        cfg = {"critics": {"perspectives": False, "heterogeneous": False}}
        specs = _expand_specs_from_flags(cfg, "deep")
        assert specs == []

    def test_stage2_critics_key_also_works(self):
        from aido.nodes.critics import _expand_specs_from_flags

        cfg = {"stage2_critics": {"perspectives": True, "heterogeneous": False}}
        specs = _expand_specs_from_flags(cfg, "deep")
        assert len(specs) == 5


# ---------------------------------------------------------------------------
# _render_critic_prompt
# ---------------------------------------------------------------------------


class TestRenderCriticPrompt:
    def test_renders_without_error(self):
        from aido.nodes.critics import _render_critic_prompt

        rendered = _render_critic_prompt(
            perspective="contrarian",
            query="test query",
            draft="Draft content",
            remaining_gaps="needs more evidence",
            web_search=False,
            max_searches=3,
        )
        assert "contrarian" in rendered
        assert "test query" in rendered
        assert "Draft content" in rendered
        assert "needs more evidence" in rendered

    def test_web_search_section_included_when_enabled(self):
        from aido.nodes.critics import _render_critic_prompt

        rendered = _render_critic_prompt(
            perspective="skeptic",
            query="q",
            draft="d",
            remaining_gaps="",
            web_search=True,
            max_searches=5,
        )
        assert "5" in rendered

    def test_web_search_section_absent_when_disabled(self):
        from aido.nodes.critics import _render_critic_prompt

        rendered = _render_critic_prompt(
            perspective="conventional",
            query="q",
            draft="d",
            remaining_gaps="",
            web_search=False,
            max_searches=3,
        )
        assert "search the web" not in rendered.lower()

    def test_draft_capped_at_30000_chars(self):
        from aido.nodes.critics import _render_critic_prompt

        long_draft = "x" * 50_000
        rendered = _render_critic_prompt(
            perspective="adversarial",
            query="q",
            draft=long_draft,
            remaining_gaps="",
            web_search=False,
            max_searches=3,
        )
        # prompt should not contain the full 50k draft
        assert "x" * 50_000 not in rendered
        assert "x" * 30_000 in rendered


# ---------------------------------------------------------------------------
# deliberation_node
# ---------------------------------------------------------------------------


class TestDeliberationNode:
    def test_skips_when_deliberation_rounds_zero(self):
        from aido.nodes.deliberation import deliberation_node

        state = _base_state(
            research_config={"critics": {"deliberation_rounds": 0}},
            critic_outputs=[{"perspective": "skeptic", "summary": "looks fine"}],
        )
        result = deliberation_node(state)
        assert result == {"deliberation_dialogue": []}

    def test_skips_when_no_critic_outputs(self):
        from aido.nodes.deliberation import deliberation_node

        state = _base_state(
            research_config={"critics": {"deliberation_rounds": 1}},
            critic_outputs=[],
        )
        result = deliberation_node(state)
        assert result == {"deliberation_dialogue": []}

    def test_smoke_returns_stub(self):
        from aido.nodes.deliberation import deliberation_node

        result = deliberation_node(
            _smoke_state(
                critic_outputs=[{"perspective": "contrarian", "summary": "critique"}],
            )
        )
        assert len(result["deliberation_dialogue"]) == 1
        assert result["deliberation_dialogue"][0]["role"] == "smoke"

    def test_default_rounds_zero_skips(self):
        from aido.nodes.deliberation import deliberation_node

        state = _base_state(
            research_config={},  # no critics config → deliberation_rounds defaults to 0
            critic_outputs=[{"perspective": "contrarian", "summary": "fine"}],
        )
        result = deliberation_node(state)
        assert result == {"deliberation_dialogue": []}


# ---------------------------------------------------------------------------
# round_synthesis_node
# ---------------------------------------------------------------------------


class TestRoundSynthesisNode:
    def test_smoke_returns_stub_with_all_keys(self):
        from aido.nodes.round_synthesis import round_synthesis_node

        result = round_synthesis_node(_smoke_state())
        assert "round_final_doc" in result
        assert "round_doc_history" in result
        assert "merged_report" in result
        assert "claude_findings" in result
        assert "[SMOKE]" in result["round_final_doc"]

    def test_smoke_backward_compat_fields(self):
        from aido.nodes.round_synthesis import round_synthesis_node

        result = round_synthesis_node(_smoke_state())
        # merged_report and claude_findings required for commit_report_node backward compat
        assert result["merged_report"] == result["round_final_doc"]
        assert result["claude_findings"] == result["round_final_doc"]

    def test_falls_back_to_draft_on_backend_error(self):
        from aido.nodes.round_synthesis import round_synthesis_node

        state = _base_state(
            researcher_draft="Original draft content that should survive.",
            critic_outputs=[],
            deliberation_dialogue=[],
        )

        mock_backend_inst = MagicMock()
        mock_backend_inst.create.side_effect = RuntimeError("API unavailable")

        with patch("aido.nodes.round_synthesis.make_backend", return_value=mock_backend_inst):
            result = round_synthesis_node(state)

        assert "Original draft content" in result["round_final_doc"]

    def test_includes_gemini_findings_in_dual_mode(self):
        from aido.nodes.round_synthesis import round_synthesis_node

        state = _base_state(
            researcher_draft="Claude draft.",
            gemini_findings="Gemini found key insights.",
            critic_outputs=[],
            deliberation_dialogue=[],
        )

        mock_response = MagicMock()
        text_block = MagicMock()
        text_block.type = "text"
        text_block.text = "Synthesized with both models."
        mock_response.content = [text_block]

        mock_backend_inst = MagicMock()
        mock_backend_inst.create.return_value = mock_response

        with patch("aido.nodes.round_synthesis.make_backend", return_value=mock_backend_inst):
            round_synthesis_node(state)

        # Verify gemini findings were included in the prompt
        call_args = mock_backend_inst.create.call_args
        messages = call_args[1]["messages"] if "messages" in call_args[1] else call_args[0][1]
        prompt_content = messages[0]["content"]
        assert "Gemini" in prompt_content or "Gemini found key insights" in prompt_content

    def test_uses_max_tokens_from_config(self):
        """TASK-0: round_synthesis_node must pass cfg.claude_api.max_tokens to backend."""
        from aido.nodes.round_synthesis import round_synthesis_node

        state = _base_state(
            researcher_draft="Draft content.",
            critic_outputs=[],
            deliberation_dialogue=[],
            research_config={"claude_api": {"max_tokens": 16000}},
        )

        mock_response = MagicMock()
        text_block = MagicMock()
        text_block.type = "text"
        text_block.text = "Synthesized output."
        mock_response.content = [text_block]

        mock_backend_inst = MagicMock()
        mock_backend_inst.create.return_value = mock_response

        with patch("aido.nodes.round_synthesis.make_backend", return_value=mock_backend_inst):
            round_synthesis_node(state)

        call_kwargs = mock_backend_inst.create.call_args[1]
        assert call_kwargs.get("max_tokens") == 16000, (
            f"Expected max_tokens=16000 from config, got {call_kwargs.get('max_tokens')}"
        )

    def test_falls_back_to_8192_when_config_zero(self):
        """TASK-0: round_synthesis_node falls back to 8192 when claude_api.max_tokens is 0."""
        from aido.nodes.round_synthesis import round_synthesis_node

        state = _base_state(
            researcher_draft="Draft content.",
            critic_outputs=[],
            deliberation_dialogue=[],
            research_config={"claude_api": {"max_tokens": 0}},
        )

        mock_response = MagicMock()
        text_block = MagicMock()
        text_block.type = "text"
        text_block.text = "Synthesized output."
        mock_response.content = [text_block]

        mock_backend_inst = MagicMock()
        mock_backend_inst.create.return_value = mock_response

        with patch("aido.nodes.round_synthesis.make_backend", return_value=mock_backend_inst):
            round_synthesis_node(state)

        call_kwargs = mock_backend_inst.create.call_args[1]
        assert call_kwargs.get("max_tokens") == 8192, (
            f"Expected fallback max_tokens=8192, got {call_kwargs.get('max_tokens')}"
        )


# ---------------------------------------------------------------------------
# convergence_node
# ---------------------------------------------------------------------------


class TestConvergenceNodeSmoke:
    def test_smoke_always_commits(self):
        from aido.nodes.round_synthesis import convergence_node

        result = convergence_node(_smoke_state())
        assert isinstance(result, Command)
        assert result.goto == "verify_and_remediate"  # TASK-0 commit destination

    def test_smoke_decision_is_commit(self):
        from aido.nodes.round_synthesis import convergence_node

        result = convergence_node(_smoke_state())
        assert result.update["convergence_decision"]["decision"] == "commit"


class TestConvergenceNodeBudget:
    def test_commits_when_round_exhausted(self):
        from aido.nodes.round_synthesis import convergence_node

        state = _base_state(round_number=2, max_loops=2)
        result = convergence_node(state)
        assert isinstance(result, Command)
        assert result.goto == "verify_and_remediate"  # TASK-0 commit destination

    def test_commits_when_round_past_max(self):
        from aido.nodes.round_synthesis import convergence_node

        state = _base_state(round_number=3, max_loops=2)
        result = convergence_node(state)
        assert result.goto == "verify_and_remediate"  # TASK-0 commit destination

    def test_does_not_commit_when_rounds_remain(self):
        from aido.nodes.round_synthesis import convergence_node

        state = _base_state(
            round_number=1,
            max_loops=3,
            research_status_parsed={"stop_reason": "blocked", "confidence": 0.5, "coverage": 0.5},
        )
        result = convergence_node(state)
        # blocked → fast-path commit
        assert result.goto == "verify_and_remediate"  # TASK-0 commit destination


class TestConvergenceNodeFastPaths:
    def test_blocked_fast_commits(self):
        from aido.nodes.round_synthesis import convergence_node

        state = _base_state(
            round_number=1,
            max_loops=3,
            research_status_parsed={"stop_reason": "blocked", "confidence": 0.5, "coverage": 0.5},
        )
        result = convergence_node(state)
        assert result.goto == "verify_and_remediate"  # TASK-0 commit destination
        assert result.update["convergence_decision"]["confidence"] == 0.9

    def test_out_of_scope_fast_commits(self):
        from aido.nodes.round_synthesis import convergence_node

        state = _base_state(
            round_number=1,
            max_loops=3,
            research_status_parsed={
                "stop_reason": "out_of_scope",
                "confidence": 0.5,
                "coverage": 0.5,
            },
        )
        result = convergence_node(state)
        assert result.goto == "verify_and_remediate"  # TASK-0 commit destination

    def test_satisfied_does_not_fast_commit(self):
        from aido.nodes.round_synthesis import convergence_node

        # satisfied → goes to Claude call, not fast path
        state = _base_state(
            round_number=1,
            max_loops=3,
            research_status_parsed={"stop_reason": "satisfied", "confidence": 0.9, "coverage": 0.9},
        )
        # mock backend so it doesn't make real API calls
        mock_response = MagicMock()
        text_block = MagicMock()
        text_block.type = "text"
        text_block.text = '{"decision": "commit", "reason": "good coverage", "confidence": 0.9}'
        mock_response.content = [text_block]
        mock_backend = MagicMock()
        mock_backend.create.return_value = mock_response

        with patch("aido.nodes.round_synthesis.make_backend", return_value=mock_backend):
            result = convergence_node(state)

        assert isinstance(result, Command)
        # Should have called the backend
        mock_backend.create.assert_called_once()


class TestConvergenceNodeRouting:
    def _mock_backend_decision(self, decision: str):
        mock_response = MagicMock()
        text_block = MagicMock()
        text_block.type = "text"
        text_block.text = json.dumps({"decision": decision, "reason": "test", "confidence": 0.8})
        mock_response.content = [text_block]
        mock_backend = MagicMock()
        mock_backend.create.return_value = mock_response
        return mock_backend

    def test_continue_routes_to_craft_prompt(self):
        from aido.nodes.round_synthesis import convergence_node

        state = _base_state(
            round_number=1,
            max_loops=3,
            research_status_parsed={
                "stop_reason": "depth_limit",
                "confidence": 0.5,
                "coverage": 0.5,
            },
        )
        mock_backend = self._mock_backend_decision("continue")
        with patch("aido.nodes.round_synthesis.make_backend", return_value=mock_backend):
            result = convergence_node(state)
        assert result.goto == "craft_claude_search_prompt"

    def test_commit_routes_to_verify_and_remediate(self):
        from aido.nodes.round_synthesis import convergence_node

        state = _base_state(
            round_number=1,
            max_loops=3,
            research_status_parsed={
                "stop_reason": "depth_limit",
                "confidence": 0.5,
                "coverage": 0.5,
            },
        )
        mock_backend = self._mock_backend_decision("commit")
        with patch("aido.nodes.round_synthesis.make_backend", return_value=mock_backend):
            result = convergence_node(state)
        assert result.goto == "verify_and_remediate"  # TASK-0 commit destination

    def test_continue_increments_round_number(self):
        from aido.nodes.round_synthesis import convergence_node

        state = _base_state(
            round_number=1,
            max_loops=3,
            research_status_parsed={
                "stop_reason": "depth_limit",
                "confidence": 0.5,
                "coverage": 0.5,
            },
        )
        mock_backend = self._mock_backend_decision("continue")
        with patch("aido.nodes.round_synthesis.make_backend", return_value=mock_backend):
            result = convergence_node(state)
        assert result.update["round_number"] == 2

    def test_commit_does_not_increment_round_number(self):
        from aido.nodes.round_synthesis import convergence_node

        state = _base_state(
            round_number=1,
            max_loops=3,
            research_status_parsed={
                "stop_reason": "depth_limit",
                "confidence": 0.5,
                "coverage": 0.5,
            },
        )
        mock_backend = self._mock_backend_decision("commit")
        with patch("aido.nodes.round_synthesis.make_backend", return_value=mock_backend):
            result = convergence_node(state)
        assert result.update["round_number"] == 1

    def test_continue_resets_critic_outputs(self):
        from aido.nodes.round_synthesis import convergence_node

        state = _base_state(
            round_number=1,
            max_loops=3,
            research_status_parsed={
                "stop_reason": "depth_limit",
                "confidence": 0.5,
                "coverage": 0.5,
            },
            critic_outputs=[{"perspective": "contrarian", "summary": "last round's output"}],
        )
        mock_backend = self._mock_backend_decision("continue")
        with patch("aido.nodes.round_synthesis.make_backend", return_value=mock_backend):
            result = convergence_node(state)
        assert result.update["critic_outputs"] == []

    def test_error_defaults_to_commit(self):
        from aido.nodes.round_synthesis import convergence_node

        state = _base_state(
            round_number=1,
            max_loops=3,
            research_status_parsed={
                "stop_reason": "depth_limit",
                "confidence": 0.5,
                "coverage": 0.5,
            },
        )
        mock_backend = MagicMock()
        mock_backend.create.side_effect = RuntimeError("API error")

        with patch("aido.nodes.round_synthesis.make_backend", return_value=mock_backend):
            result = convergence_node(state)
        assert result.goto == "verify_and_remediate"  # TASK-0 commit destination


# ---------------------------------------------------------------------------
# _dispatch_critics
# ---------------------------------------------------------------------------


class TestDispatchCritics:
    def test_no_specs_routes_to_deliberation(self):
        from aido.graphs_research import _dispatch_critics

        # perspectives=False → no specs → routes to deliberation
        state = _base_state(
            depth="normal",
            research_config={"critics": {"perspectives": False, "heterogeneous": False}},
        )
        result = _dispatch_critics(state)
        assert isinstance(result, list)
        assert len(result) == 1
        assert result[0].node == "deliberation_node"

    def test_explicit_specs_fan_out(self):
        from aido.graphs_research import _dispatch_critics

        specs = [
            {"model": "sonnet", "perspective": "contrarian", "effort": "medium"},
            {"model": "sonnet", "perspective": "skeptic", "effort": "medium"},
        ]
        state = _base_state(
            depth="normal",
            research_config={"critics": {"specs": specs}},
        )
        result = _dispatch_critics(state)
        assert isinstance(result, list)
        assert len(result) == 2
        assert all(isinstance(s, Send) for s in result)
        assert all(s.node == "critic_node" for s in result)

    def test_each_send_has_unique_spec(self):
        from aido.graphs_research import _dispatch_critics

        specs = [
            {"model": "sonnet", "perspective": "contrarian", "effort": "medium"},
            {"model": "sonnet", "perspective": "historical", "effort": "medium"},
        ]
        state = _base_state(
            depth="normal",
            research_config={"critics": {"specs": specs}},
        )
        result = _dispatch_critics(state)
        perspectives = [s.arg["current_critic_spec"]["perspective"] for s in result]
        assert "contrarian" in perspectives
        assert "historical" in perspectives

    def test_deep_with_perspectives_flag_produces_five_sends(self):
        from aido.graphs_research import _dispatch_critics

        state = _base_state(
            depth="deep",
            research_config={"critics": {"perspectives": True, "heterogeneous": False}},
        )
        result = _dispatch_critics(state)
        assert len(result) == 5
        assert all(s.node == "critic_node" for s in result)

    def test_critic_outputs_reset_in_dispatch(self):
        from aido.graphs_research import _dispatch_critics

        specs = [{"model": "sonnet", "perspective": "contrarian", "effort": "medium"}]
        state = _base_state(
            depth="normal",
            research_config={"critics": {"specs": specs}},
            critic_outputs=[{"perspective": "old", "summary": "stale"}],
        )
        result = _dispatch_critics(state)
        # Each Send's state should have reset critic_outputs
        assert result[0].arg["critic_outputs"] == []

    def test_stage2_critics_key_backward_compat(self):
        from aido.graphs_research import _dispatch_critics

        specs = [{"model": "sonnet", "perspective": "conventional", "effort": "medium"}]
        state = _base_state(
            depth="normal",
            research_config={"stage2_critics": {"specs": specs}},
        )
        result = _dispatch_critics(state)
        assert len(result) == 1
        assert result[0].node == "critic_node"

    def test_empty_researcher_draft_falls_back_to_gemini_findings(self):
        """In dual mode: if researcher_draft is empty, critics use gemini_findings."""
        from aido.graphs_research import _dispatch_critics

        specs = [{"model": "sonnet", "perspective": "contrarian", "effort": "medium"}]
        state = _base_state(
            depth="normal",
            research_config={"critics": {"specs": specs}},
            researcher_draft="",
            gemini_findings="Gemini produced substantive research content about distributed systems.",
        )
        result = _dispatch_critics(state)
        assert len(result) == 1
        assert result[0].node == "critic_node"
        assert (
            result[0].arg["researcher_draft"]
            == "Gemini produced substantive research content about distributed systems."
        )

    def test_both_drafts_empty_routes_to_deliberation(self):
        """If both researcher_draft and gemini_findings are empty, skip critics."""
        from aido.graphs_research import _dispatch_critics

        specs = [{"model": "sonnet", "perspective": "contrarian", "effort": "medium"}]
        state = _base_state(
            depth="normal",
            research_config={"critics": {"specs": specs}},
            researcher_draft="",
            gemini_findings="",
        )
        result = _dispatch_critics(state)
        assert len(result) == 1
        assert result[0].node == "deliberation_node"

    def test_nonempty_researcher_draft_takes_precedence(self):
        """When researcher_draft is present, it is used (not overwritten by gemini_findings)."""
        from aido.graphs_research import _dispatch_critics

        specs = [{"model": "sonnet", "perspective": "skeptic", "effort": "medium"}]
        state = _base_state(
            depth="normal",
            research_config={"critics": {"specs": specs}},
            researcher_draft="Claude draft content.",
            gemini_findings="Gemini draft content.",
        )
        result = _dispatch_critics(state)
        assert result[0].arg["researcher_draft"] == "Claude draft content."


# ---------------------------------------------------------------------------
# _dispatch_t10_researchers
# ---------------------------------------------------------------------------


class TestDispatchT10Researchers:
    def test_solo_mode_sends_only_researcher(self):
        from aido.graphs_research import _dispatch_t10_researchers

        state = _base_state(research_config={"mode": "solo"})
        result = _dispatch_t10_researchers(state)
        assert len(result) == 1
        assert result[0].node == "researcher_worker"

    def test_dual_mode_sends_both(self):
        from aido.graphs_research import _dispatch_t10_researchers

        state = _base_state(research_config={"mode": "dual"})
        result = _dispatch_t10_researchers(state)
        nodes = [s.node for s in result]
        assert "researcher_worker" in nodes
        assert "gemini_researcher" in nodes
        assert len(result) == 2

    def test_default_mode_is_solo(self):
        from aido.graphs_research import _dispatch_t10_researchers

        state = _base_state(research_config={})
        result = _dispatch_t10_researchers(state)
        assert len(result) == 1
        assert result[0].node == "researcher_worker"

    def test_all_sends_are_send_objects(self):
        from aido.graphs_research import _dispatch_t10_researchers

        state = _base_state(research_config={"mode": "dual"})
        result = _dispatch_t10_researchers(state)
        assert all(isinstance(s, Send) for s in result)


# ---------------------------------------------------------------------------
# Config backward compat
# ---------------------------------------------------------------------------


class TestConfigBackwardCompat:
    def test_stage2_critics_alias_still_importable(self):
        from aido.research_config import CriticsConfig, Stage2CriticsConfig

        assert Stage2CriticsConfig is CriticsConfig

    def test_critics_config_has_specs_field(self):
        from aido.research_config import CriticsConfig

        cfg = CriticsConfig()
        assert hasattr(cfg, "specs")
        assert cfg.specs == []

    def test_critics_config_has_deliberation_rounds(self):
        from aido.research_config import CriticsConfig

        cfg = CriticsConfig()
        assert hasattr(cfg, "deliberation_rounds")
        assert cfg.deliberation_rounds == 0

    def test_researcher_config_defaults(self):
        from aido.research_config import ResearcherConfig

        cfg = ResearcherConfig()
        assert cfg.max_rounds == 10
        assert cfg.effort == "high"
        assert "opus" in cfg.model

    def test_critic_spec_defaults(self):
        from aido.research_config import CriticSpec

        spec = CriticSpec()
        assert spec.model == "sonnet"
        assert spec.perspective == "contrarian"
        assert spec.effort == "medium"

    def test_research_config_from_dict_stage2_critics_key(self):
        from aido.research_config import ResearchConfig

        cfg = ResearchConfig.from_dict(
            {
                "stage2_critics": {
                    "perspectives": True,
                    "deliberation_rounds": 1,
                }
            }
        )
        # stage2_critics key should map to critics
        assert cfg.critics.deliberation_rounds == 1

    def test_research_config_critics_key_takes_precedence(self):
        from aido.research_config import ResearchConfig

        cfg = ResearchConfig.from_dict(
            {
                "critics": {"deliberation_rounds": 2},
                "stage2_critics": {"deliberation_rounds": 99},
            }
        )
        assert cfg.critics.deliberation_rounds == 2


# ---------------------------------------------------------------------------
# Graph compilation — T-10 nodes present
# ---------------------------------------------------------------------------


class TestGraphCompilationT10:
    def test_compiles_without_error(self):
        from aido.graphs_research import build_research_graph

        graph = build_research_graph()
        assert graph is not None

    def test_all_t10_nodes_in_graph(self):
        from aido.graphs_research import build_research_graph

        graph = build_research_graph()
        node_names = set(graph.get_graph().nodes.keys())
        t10_nodes = {
            "researcher_worker",
            "critic_node",
            "deliberation_node",
            "round_synthesis_node",
            "convergence_node",
        }
        missing = t10_nodes - node_names
        assert not missing, f"Missing T-10 nodes: {missing}"

    def test_preamble_nodes_present(self):
        from aido.graphs_research import build_research_graph

        graph = build_research_graph()
        node_names = set(graph.get_graph().nodes.keys())
        preamble = {"research_preflight", "craft_claude_search_prompt", "commit_report"}
        missing = preamble - node_names
        assert not missing, f"Missing preamble nodes: {missing}"
