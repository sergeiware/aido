"""TASK-0: per-fetch tool-activity logging + per-run retrieval summary.

Pins the observability surface for "did this run actually retrieve anything?":
  - every client-side retrieval call (web_fetch / web_search) emits a structured
    ``retrieval_tool_call`` log line {tool, url|query, status, char_count,
    extractor, latency_ms} at the researcher tool-loop boundary;
  - per-run {fetches, searches, errors} counters accumulate (incl. native
    server-side searches) and surface as a ``researcher_retrieval_summary`` log +
    ``retrieval_stats`` state field + a line in the commit_report run-summary block.

Derived from the TASK-0 roadmap ACs, not the implementation.
"""

from unittest.mock import MagicMock, patch

import structlog

from aido.nodes import research
from aido.nodes.researcher import (
    _fetch_status,
    _handle_tool_calls,
    _search_status,
)
from aido.state import _sum_counters


def _block(btype, **kw):
    b = MagicMock()
    b.type = btype
    for k, v in kw.items():
        setattr(b, k, v)
    return b


def _response(blocks):
    r = MagicMock()
    r.content = blocks
    return r


def _record(**over):
    rec = {
        "url": "https://x.com",
        "title": "X",
        "char_count": 1234,
        "extractor_name": "trafilatura",
        "text": "body",
        "extraction_ok": True,
        "failure_reason": "",
    }
    rec.update(over)
    return rec


def _events(cap, name):
    return [e for e in cap if e["event"] == name]


# ---------------------------------------------------------------------------
# Status-derivation helpers
# ---------------------------------------------------------------------------


class TestStatusHelpers:
    def test_fetch_status_ok(self):
        assert _fetch_status(_record(extraction_ok=True, char_count=100)) == "ok"

    def test_fetch_status_empty_when_zero_chars(self):
        assert _fetch_status(_record(extraction_ok=True, char_count=0)) == "empty"

    def test_fetch_status_error_when_extraction_failed(self):
        assert _fetch_status(_record(extraction_ok=False, char_count=0)) == "error"

    def test_fetch_status_error_when_record_none(self):
        assert _fetch_status(None) == "error"

    def test_search_status_ok(self):
        assert _search_status("Real search summary with results") == "ok"

    def test_search_status_error(self):
        assert _search_status("[web_search error] Foundry not configured") == "error"

    def test_search_status_empty(self):
        assert _search_status("[web_search] no results returned") == "empty"


# ---------------------------------------------------------------------------
# Per-call log line + stats accumulation at the tool-loop boundary
# ---------------------------------------------------------------------------


class TestPerCallLogging:
    def test_web_fetch_emits_structured_log_line(self):
        block = _block("tool_use", name="web_fetch", id="t1", input={"url": "https://a.com"})
        with (
            patch(
                "aido.nodes.researcher._fetch_url_capture",
                return_value=("page text", _record(char_count=999, extractor_name="readability")),
            ),
            structlog.testing.capture_logs() as cap,
        ):
            _handle_tool_calls(_response([block]), {})
        evs = _events(cap, "retrieval_tool_call")
        assert len(evs) == 1
        e = evs[0]
        assert e["tool"] == "web_fetch"
        assert e["url"] == "https://a.com"
        assert e["status"] == "ok"
        assert e["char_count"] == 999
        assert e["extractor"] == "readability"
        assert "latency_ms" in e

    def test_web_search_emits_structured_log_line(self):
        block = _block("tool_use", name="web_search", id="t2", input={"query": "ACME founding"})
        with (
            patch("aido.nodes.researcher.execute_web_search", return_value="summary text"),
            structlog.testing.capture_logs() as cap,
        ):
            _handle_tool_calls(_response([block]), {}, "claude-haiku-4-5")
        evs = _events(cap, "retrieval_tool_call")
        assert len(evs) == 1
        e = evs[0]
        assert e["tool"] == "web_search"
        assert e["query"] == "ACME founding"
        assert e["status"] == "ok"
        assert e["char_count"] == len("summary text")
        assert "latency_ms" in e

    def test_web_fetch_increments_fetch_counter(self):
        block = _block("tool_use", name="web_fetch", id="t3", input={"url": "https://a.com"})
        stats = {"fetches": 0, "searches": 0, "errors": 0}
        with patch("aido.nodes.researcher._fetch_url_capture", return_value=("text", _record())):
            _handle_tool_calls(_response([block]), {}, stats=stats)
        assert stats == {"fetches": 1, "searches": 0, "errors": 0}

    def test_web_fetch_failure_increments_errors(self):
        block = _block("tool_use", name="web_fetch", id="t4", input={"url": "https://bad.com"})
        stats = {"fetches": 0, "searches": 0, "errors": 0}
        with patch(
            "aido.nodes.researcher._fetch_url_capture",
            return_value=("Could not extract", _record(extraction_ok=False, char_count=0)),
        ):
            _handle_tool_calls(_response([block]), {}, stats=stats)
        assert stats == {"fetches": 1, "searches": 0, "errors": 1}

    def test_web_search_increments_search_counter(self):
        block = _block("tool_use", name="web_search", id="t5", input={"query": "q"})
        stats = {"fetches": 0, "searches": 0, "errors": 0}
        with patch("aido.nodes.researcher.execute_web_search", return_value="ok summary"):
            _handle_tool_calls(_response([block]), {}, "claude-haiku-4-5", stats=stats)
        assert stats == {"fetches": 0, "searches": 1, "errors": 0}

    def test_web_search_error_string_increments_errors(self):
        block = _block("tool_use", name="web_search", id="t6", input={"query": "q"})
        stats = {"fetches": 0, "searches": 0, "errors": 0}
        with patch(
            "aido.nodes.researcher.execute_web_search",
            return_value="[web_search error] boom",
        ):
            _handle_tool_calls(_response([block]), {}, "claude-haiku-4-5", stats=stats)
        assert stats == {"fetches": 0, "searches": 1, "errors": 1}

    def test_stats_accumulate_across_blocks(self):
        blocks = [
            _block("tool_use", name="web_fetch", id="a", input={"url": "https://a.com"}),
            _block("tool_use", name="web_search", id="b", input={"query": "q1"}),
            _block("tool_use", name="web_fetch", id="c", input={"url": "https://c.com"}),
        ]
        stats = {"fetches": 0, "searches": 0, "errors": 0}
        with (
            patch(
                "aido.nodes.researcher._fetch_url_capture",
                return_value=("text", _record()),
            ),
            patch("aido.nodes.researcher.execute_web_search", return_value="s"),
        ):
            _handle_tool_calls(_response(blocks), {}, "claude-haiku-4-5", stats=stats)
        assert stats == {"fetches": 2, "searches": 1, "errors": 0}

    def test_no_stats_arg_does_not_raise(self):
        # Backward compat: callers may omit stats (e.g. legacy tests).
        block = _block("tool_use", name="web_search", id="t7", input={"query": "q"})
        with patch("aido.nodes.researcher.execute_web_search", return_value="s"):
            out = _handle_tool_calls(_response([block]), {}, "claude-haiku-4-5")
        assert out[0]["content"] == "s"


# ---------------------------------------------------------------------------
# State reducer — counters sum across researcher_node invocations
# ---------------------------------------------------------------------------


class TestSumCountersReducer:
    def test_sums_keywise(self):
        left = {"fetches": 2, "searches": 1, "errors": 0}
        right = {"fetches": 3, "searches": 0, "errors": 1}
        assert _sum_counters(left, right) == {"fetches": 5, "searches": 1, "errors": 1}

    def test_handles_empty_left(self):
        assert _sum_counters({}, {"fetches": 1}) == {"fetches": 1}

    def test_handles_empty_right(self):
        assert _sum_counters({"fetches": 1}, {}) == {"fetches": 1}


# ---------------------------------------------------------------------------
# researcher_node — per-run summary log + retrieval_stats in state
# ---------------------------------------------------------------------------


class TestResearcherNodeSummary:
    def _state(self):
        return {
            "smoke_mode": False,
            "claude_search_prompt": "Research the founding of ACME Corp.",
            "research_config": {
                "researcher": {
                    "max_rounds": 5,
                    "effort": "high",
                    "model": ["claude-opus-4-8"],
                    "require_retrieval": False,
                },
                "backend": {"backend": "auto"},
            },
        }

    def test_summary_log_and_state_field(self, monkeypatch):
        monkeypatch.setattr("aido.nodes.researcher.web_search_available", lambda: True)
        backend = MagicMock()
        backend.supports_web_search = True
        backend.supports_thinking = True

        tool_resp = _response(
            [_block("tool_use", name="web_search", id="ws1", input={"query": "ACME year"})]
        )
        tool_resp.stop_reason = "tool_use"
        final_text = "ACME Corp was founded in 1999 in Palo Alto. " * 60
        final_resp = _response([_block("text", text=final_text)])
        final_resp.stop_reason = "end_turn"
        backend.create.side_effect = [tool_resp, final_resp]

        with (
            patch("aido.nodes.researcher.make_backend", return_value=backend),
            patch(
                "aido.nodes.researcher.execute_web_search",
                return_value="SEARCH: ACME founded 1999",
            ),
            structlog.testing.capture_logs() as cap,
        ):
            from aido.nodes.researcher import researcher_node

            result = researcher_node(self._state())

        summary = _events(cap, "researcher_retrieval_summary")
        assert len(summary) == 1
        assert summary[0]["searches"] == 1
        assert summary[0]["fetches"] == 0
        assert result["retrieval_stats"]["searches"] == 1


# ---------------------------------------------------------------------------
# commit_report run-summary block carries the retrieval breakdown
# ---------------------------------------------------------------------------


def _commit_state(**overrides) -> dict:
    state = {
        "report_path": "",
        "token_usage_log": [{"model": "opus", "input_tokens": 10, "output_tokens": 20}],
        "fetched_sources": [],
    }
    state.update(overrides)
    return state


class TestCommitReportRetrievalSummary:
    def _patch_io(self, monkeypatch):
        monkeypatch.setattr(research, "push_cc_events_async", lambda **kw: None)
        monkeypatch.setattr(research, "_record_usage", lambda **kw: None)

    def test_retrieval_line_present(self, monkeypatch):
        self._patch_io(monkeypatch)
        cmd = research.commit_report_node(
            _commit_state(retrieval_stats={"fetches": 7, "searches": 4, "errors": 1})
        )
        assert "Retrieval this run: 7 fetches, 4 searches, 1 errors" in cmd.update["reflect_output"]

    def test_zero_retrieval_surfaced(self, monkeypatch):
        self._patch_io(monkeypatch)
        cmd = research.commit_report_node(_commit_state())
        assert "Retrieval this run: 0 fetches, 0 searches, 0 errors" in cmd.update["reflect_output"]
