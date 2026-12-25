"""TASK-0 — refine retrieval self-heal (D1(b) bounded retry, D2(a) in-node,
T-01 retrieval mandate, T-03 guard-hole, T-07 config-driven grounding fragment).

Covers the recovery path the pre-TASK-0 guard lacked: a zero-retrieval attempt
is retried with an escalating corrective directive before failing loud. Each test
fails if the corresponding function body is reverted (mutation-sensitive).
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from aido.nodes import researcher
from aido.nodes.researcher import _retrieval_corrective_text, _retrieval_mandate_text

# ---------------------------------------------------------------------------
# T-01 / T-07 — config-driven grounding fragment (unit)
# ---------------------------------------------------------------------------


class TestGroundingFragment:
    def test_mandate_interpolates_floor_and_is_calibrated(self):
        text = _retrieval_mandate_text(3, enabled=True)
        assert "at least 3 web_search" in text
        # Calibrated to citation-need, not raw volume.
        assert "citation need" in text.lower()
        assert "do not re-fetch" in text.lower()

    def test_mandate_empty_when_zero_floor(self):
        assert _retrieval_mandate_text(0, enabled=True) == ""

    def test_mandate_empty_when_disabled(self):
        assert _retrieval_mandate_text(5, enabled=False) == ""

    def test_corrective_interpolates_and_escalates(self):
        text = _retrieval_corrective_text(2)
        assert "at least 2 web_search" in text
        assert "stop" in text.lower()

    def test_corrective_floor_is_at_least_one(self):
        # Even with a 0 floor the corrective must demand at least one call.
        assert "at least 1 web_search" in _retrieval_corrective_text(0)


# ---------------------------------------------------------------------------
# Integration — researcher_node self-heal loop
# ---------------------------------------------------------------------------


def _long(text: str) -> str:
    """Pad well past _MIN_COMPILED_CHARS (1500) so the draft-compile fallback never
    fires (which would consume an extra backend.create call and skew the sequence)."""
    return text + " " + ("Grounded synthesis sentence with detail. " * 80)  # ~3300 chars


def _end_turn(text: str = "training-data answer"):
    block = MagicMock()
    block.type = "text"
    block.text = _long(text)
    resp = MagicMock()
    resp.content = [block]
    resp.stop_reason = "end_turn"
    resp.stop_sequence = None
    return resp


def _tool_use():
    block = MagicMock()
    block.type = "tool_use"
    resp = MagicMock()
    resp.content = [block]
    resp.stop_reason = "tool_use"
    resp.stop_sequence = None
    return resp


@pytest.fixture
def base_state():
    return {
        "research_prompt": "Test query",
        "research_config": {
            "researcher": {"model": "opus", "effort": "high", "max_rounds": 10},
            "backend": {},
            "claude_thinking": {"researcher": "high"},
            "claude_api": {"thinking": {"researcher": 8000}, "max_tokens": 8192},
            "retries": {"claude_researcher": 0, "claude_api_throttle": 0},
            "timeouts": {"claude_call_s": 60, "compile_call_s": 60},
        },
    }


def _wire(monkeypatch, backend):
    monkeypatch.setattr(researcher, "_web_search_mode", lambda *a, **kw: "native")
    monkeypatch.setattr(researcher, "make_backend", lambda cfg: backend)
    monkeypatch.setattr(researcher, "resolve_claude_model", lambda alias, **kw: "claude-opus-4-8")
    # Neutralize real tool execution; retrieval is counted via tool_use_rounds.
    monkeypatch.setattr(researcher, "_handle_tool_calls", lambda *a, **kw: [])


class TestSelfHealRecovery:
    def test_recovers_on_second_attempt(self, base_state, monkeypatch):
        """Attempt 1 exits satisfied with zero retrieval; attempt 2 issues a
        tool call → self-heal recovers, returns a draft, does NOT raise."""
        backend = MagicMock()
        backend.supports_web_search = True
        backend.supports_thinking = True
        # call 1: attempt-1 zero-retrieval; call 2: attempt-2 tool_use; call 3: attempt-2 end_turn
        backend.create.side_effect = [_end_turn("a1"), _tool_use(), _end_turn("a2 grounded")]
        _wire(monkeypatch, backend)

        result = researcher.researcher_node(base_state)

        assert "researcher_draft" in result
        assert result["researcher_draft"].strip()
        # Three create calls = one failed attempt + a recovered second attempt.
        assert backend.create.call_count == 3

    def test_retry_injects_escalated_corrective(self, base_state, monkeypatch):
        """Attempt 1's system prompt carries the mandate (floor); attempt 2's
        system prompt additionally carries the escalating corrective."""
        backend = MagicMock()
        backend.supports_web_search = True
        backend.supports_thinking = True
        backend.create.side_effect = [_end_turn("a1"), _tool_use(), _end_turn("a2")]
        _wire(monkeypatch, backend)

        researcher.researcher_node(base_state)

        systems = [c.kwargs["system"] for c in backend.create.call_args_list]
        # Attempt 1 (call 0): mandate present, corrective absent.
        assert "Retrieval is mandatory" in systems[0]
        assert "you exited without performing any retrieval".lower() not in systems[0].lower()
        # Attempt 2 (call 1): mandate + escalated corrective.
        assert "STOP" in systems[1]
        assert "exited without performing any retrieval" in systems[1].lower()

    def test_exhaustion_fails_loud_after_bounded_attempts(self, base_state, monkeypatch):
        """All attempts return zero retrieval → SystemExit after exactly
        max_retrieval_retries + 1 attempts (parity with the pre-self-heal guard)."""
        backend = MagicMock()
        backend.supports_web_search = True
        backend.supports_thinking = True
        backend.create.return_value = _end_turn("always training data")
        _wire(monkeypatch, backend)

        base_state["research_config"]["researcher"]["max_retrieval_retries"] = 2

        with pytest.raises(SystemExit) as exc:
            researcher.researcher_node(base_state)
        assert "silent-no-retrieval" in str(exc.value).lower()
        # 3 attempts (initial + 2 retries), one create call each (long draft → no compile).
        assert backend.create.call_count == 3

    def test_opt_out_skips_self_heal(self, base_state, monkeypatch):
        """require_retrieval=false → no retries, no raise (pure-compile parity)."""
        backend = MagicMock()
        backend.supports_web_search = True
        backend.supports_thinking = True
        backend.create.return_value = _end_turn("intentional training-data synthesis")
        _wire(monkeypatch, backend)

        base_state["research_config"]["researcher"]["require_retrieval"] = False

        result = researcher.researcher_node(base_state)
        assert "researcher_draft" in result
        assert backend.create.call_count == 1  # single attempt, no retries


class TestConfigRoundTrip:
    """T-01: the new researcher knobs round-trip through ResearchConfig.from_dict."""

    def test_defaults(self):
        from aido.research_config import ResearcherConfig

        c = ResearcherConfig()
        assert c.require_retrieval is True
        assert c.min_retrieval_calls == 1
        assert c.max_retrieval_retries == 2
        assert c.retrieval_mandate_enabled is True

    def test_from_dict_round_trips_overrides(self):
        from aido.research_config import ResearchConfig

        cfg = ResearchConfig.from_dict(
            {"researcher": {"min_retrieval_calls": 4, "max_retrieval_retries": 0}}
        )
        assert cfg.researcher.min_retrieval_calls == 4
        assert cfg.researcher.max_retrieval_retries == 0
        # Unspecified knob falls back to the default, not a crash.
        assert cfg.researcher.require_retrieval is True


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
