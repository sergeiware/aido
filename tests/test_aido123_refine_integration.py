"""TASK-0 T-04/T-05/T-06 — refine-query preservation + fresh-fetch metric.

T-04: craft_claude_search_prompt_node must NOT clobber the gap-targeted query that
refine_analysis_node placed in merged_search_prompt on a refine run.
T-05: commit_report_node surfaces a fresh-fetch count (visible even when zero).
"""

from __future__ import annotations

import pytest

from aido.nodes import research

# ---------------------------------------------------------------------------
# T-04 — craft node skips on the refine pass (no clobber)
# ---------------------------------------------------------------------------


def _craft_state(**overrides) -> dict:
    state = {
        "research_prompt": "original query",
        "merged_search_prompt": "GAP-TARGETED refine query (from refine_analysis)",
        "current_loop": 1,
        "research_config": {"prompt_style": {"craft_prompt": "solo"}, "backend": {}},
    }
    state.update(overrides)
    return state


class TestCraftClobberFix:
    def test_refine_pass_skips_craft(self, monkeypatch):
        """refine_mode + loop 1 → craft returns {} without calling the model, so the
        refine query in merged_search_prompt survives intact to the researcher."""

        def _boom(*a, **kw):  # the model must NOT be called on the refine-skip path
            raise AssertionError("craft must not re-craft on the refine pass")

        monkeypatch.setattr(research, "_retry_claude_call", _boom)

        out = research.craft_claude_search_prompt_node(_craft_state(refine_mode=True))
        assert out == {}  # no merged_search_prompt overwrite

    def test_non_refine_does_not_skip_for_refine_reason(self, monkeypatch):
        """Parity: a normal (non-refine) run still proceeds to craft. We stub the
        model call and assert it WAS reached (craft did not early-return)."""
        called = {"n": 0}

        class _Resp:
            success = True
            content = "crafted query"
            model = "opus"
            usage = None

        def _fake(*a, **kw):
            called["n"] += 1
            return _Resp()

        monkeypatch.setattr(research, "_retry_claude_call", _fake)
        out = research.craft_claude_search_prompt_node(_craft_state(refine_mode=False))
        assert called["n"] == 1
        assert out.get("merged_search_prompt") == "crafted query"

    def test_refine_later_loop_not_skipped(self, monkeypatch):
        """The skip is scoped to the loop-1 refine pass (where refine_analysis ran);
        a later loop is not skipped for the refine reason."""
        called = {"n": 0}

        class _Resp:
            success = True
            content = "loop2 crafted"
            model = "opus"
            usage = None

        monkeypatch.setattr(
            research, "_retry_claude_call", lambda *a, **kw: called.__setitem__("n", 1) or _Resp()
        )
        out = research.craft_claude_search_prompt_node(
            _craft_state(refine_mode=True, current_loop=2)
        )
        assert called["n"] == 1
        assert out.get("merged_search_prompt") == "loop2 crafted"


# ---------------------------------------------------------------------------
# T-05 — fresh-fetch metric in the commit summary
# ---------------------------------------------------------------------------


def _commit_state(**overrides) -> dict:
    state = {
        "report_path": "",  # early-return path: no git/file work, reflect_output returned
        # A real run always logs token usage; the fresh-fetch line is gated on it so
        # the "empty reflect when no token log" contract (test_token_capture) holds.
        "token_usage_log": [{"model": "opus", "input_tokens": 10, "output_tokens": 20}],
        "fetched_sources": [],
    }
    state.update(overrides)
    return state


class TestFreshFetchMetric:
    def _patch_io(self, monkeypatch):
        monkeypatch.setattr(research, "push_cc_events_async", lambda **kw: None)
        monkeypatch.setattr(research, "_record_usage", lambda **kw: None)

    def test_metric_counts_fetched_sources(self, monkeypatch):
        self._patch_io(monkeypatch)
        cmd = research.commit_report_node(
            _commit_state(fetched_sources=[{"url": "u1"}, {"url": "u2"}, {"url": "u3"}])
        )
        assert "Fresh fetches this run: 3" in cmd.update["reflect_output"]

    def test_zero_fetches_surfaced_explicitly(self, monkeypatch):
        self._patch_io(monkeypatch)
        cmd = research.commit_report_node(_commit_state(fetched_sources=[]))
        # A zero-retrieval run must show 0 — not omit the line.
        assert "Fresh fetches this run: 0" in cmd.update["reflect_output"]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
