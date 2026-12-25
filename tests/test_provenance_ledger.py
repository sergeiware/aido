"""Tests for the TASK-0 research provenance ledger.

Covers the ledger primitives (entry schema, content-hash identity, dedup
reducer) and — as later tasks land — capture, extraction, validation,
persistence, and the false-downgrade regression.
"""

from __future__ import annotations

from types import SimpleNamespace

from aido.research.provenance import (
    VALID_VERDICTS,
    dedup_ledger,
    make_claim_hash,
    merge_provenance,
    normalize_claim,
)

# ---------------------------------------------------------------------------
# T-01: state field + reducer + content-hash identity
# ---------------------------------------------------------------------------


class TestNormalizeClaim:
    def test_lowercases_and_collapses_whitespace(self):
        assert normalize_claim("The   QUICK\tBrown\nFox") == "the quick brown fox"

    def test_strips_markdown_punctuation(self):
        # bold/italic/code/heading/link punctuation removed so formatting-only
        # differences hash identically
        assert normalize_claim("**Claude Code** emits `OTel`") == normalize_claim(
            "Claude Code emits OTel"
        )

    def test_empty_and_none_safe(self):
        assert normalize_claim("") == ""
        assert normalize_claim(None) == ""  # type: ignore[arg-type]

    def test_formatting_variants_normalize_equal(self):
        # Inline emphasis/code/heading punctuation is stripped, so the same claim
        # written with different markdown formatting hashes identically.
        a = normalize_claim("> ## **LangSmith** supports `OTLP`")
        b = normalize_claim("LangSmith supports OTLP")
        assert a == b


class TestMakeClaimHash:
    def test_stable_for_same_inputs(self):
        h1 = make_claim_hash("claim x", "https://a", "quote q")
        h2 = make_claim_hash("claim x", "https://a", "quote q")
        assert h1 == h2
        assert len(h1) == 64  # sha256 hexdigest

    def test_formatting_only_change_keeps_hash(self):
        # normalize() means casing/markdown don't change identity
        h1 = make_claim_hash("Claude Code emits OTel", "https://a", "q")
        h2 = make_claim_hash("**claude code** emits otel", "https://a", "q")
        assert h1 == h2

    def test_reword_changes_hash(self):
        h1 = make_claim_hash("Claude Code emits OTel", "https://a", "q")
        h2 = make_claim_hash("Claude Code does not emit OTel", "https://a", "q")
        assert h1 != h2

    def test_changed_url_changes_hash(self):
        h1 = make_claim_hash("claim", "https://a", "q")
        h2 = make_claim_hash("claim", "https://b", "q")
        assert h1 != h2

    def test_changed_quote_changes_hash(self):
        h1 = make_claim_hash("claim", "https://a", "quote one")
        h2 = make_claim_hash("claim", "https://a", "quote two")
        assert h1 != h2


class TestDedupLedger:
    def test_collapses_same_hash_field_merged(self):
        h = make_claim_hash("c", "u", "q")
        left = {"claim_hash": h, "claim": "c", "source_url": "u", "verbatim_quote": "q"}
        right = {"claim_hash": h, "verdict": "SUPPORTED", "model": "nli"}
        out = dedup_ledger([left, right])
        assert len(out) == 1
        assert out[0]["verdict"] == "SUPPORTED"
        assert out[0]["claim"] == "c"  # left field preserved
        assert out[0]["model"] == "nli"

    def test_preserves_earliest_first_seen_commit(self):
        h = make_claim_hash("c", "u", "q")
        left = {"claim_hash": h, "first_seen_commit": "aaa"}
        right = {"claim_hash": h, "first_seen_commit": "bbb", "last_seen_commit": "bbb"}
        out = dedup_ledger([left, right])
        assert out[0]["first_seen_commit"] == "aaa"
        assert out[0]["last_seen_commit"] == "bbb"

    def test_distinct_hashes_kept_in_order(self):
        e1 = {"claim_hash": "h1", "claim": "one"}
        e2 = {"claim_hash": "h2", "claim": "two"}
        out = dedup_ledger([e1, e2])
        assert [e["claim"] for e in out] == ["one", "two"]

    def test_entries_without_hash_are_kept(self):
        e1 = {"claim": "no-hash-yet"}
        e2 = {"claim": "also-none"}
        out = dedup_ledger([e1, e2])
        assert len(out) == 2

    def test_right_nonempty_wins_left_kept_on_empty(self):
        h = make_claim_hash("c", "u", "q")
        left = {"claim_hash": h, "verdict": "SUPPORTED"}
        right = {"claim_hash": h, "verdict": ""}  # empty does not overwrite
        out = dedup_ledger([left, right])
        assert out[0]["verdict"] == "SUPPORTED"


class TestMergeProvenanceReducer:
    def test_concatenates_and_dedups(self):
        h = make_claim_hash("c", "u", "q")
        left = [{"claim_hash": h, "claim": "c"}]
        right = [{"claim_hash": h, "verdict": "SUPPORTED"}]
        out = merge_provenance(left, right)
        assert len(out) == 1
        assert out[0]["verdict"] == "SUPPORTED"

    def test_empty_inputs(self):
        assert merge_provenance([], []) == []
        assert merge_provenance(None, None) == []  # type: ignore[arg-type]
        one = [{"claim_hash": "h", "claim": "c"}]
        assert merge_provenance(one, None) == one  # type: ignore[arg-type]
        assert merge_provenance(None, one) == one  # type: ignore[arg-type]

    def test_two_distinct_claims_both_survive(self):
        a = [{"claim_hash": "h1", "claim": "a"}]
        b = [{"claim_hash": "h2", "claim": "b"}]
        out = merge_provenance(a, b)
        assert {e["claim"] for e in out} == {"a", "b"}

    def test_field_on_research_state(self):
        # The reducer is wired onto ResearchState.provenance_ledger; importing
        # the state module must not raise (no circular import) and the annotation
        # must reference merge_provenance.
        from aido import state

        assert state.ResearchState.__annotations__["provenance_ledger"] is not None
        assert "provenance_ledger" in state.ResearchState.__annotations__


def test_valid_verdicts_constant():
    assert {"SUPPORTED", "PLAUSIBLE", "UNVERIFIABLE", "CONTRADICTED"} == VALID_VERDICTS


# ---------------------------------------------------------------------------
# T-02: fetched-source capture at the web_fetch boundary
# ---------------------------------------------------------------------------

from unittest.mock import MagicMock, patch

from aido.research.web_fetch import FetchResult, fetch_and_extract


def _tool_block(name, **inp):
    b = MagicMock()
    b.type = "tool_use"
    b.name = name
    b.id = f"id_{name}"
    b.input = inp
    return b


def _response(blocks):
    r = MagicMock()
    r.content = blocks
    return r


class TestFetchResult:
    def test_defaults(self):
        fr = FetchResult(text="hi", url="https://a")
        assert fr.text == "hi"
        assert fr.url == "https://a"
        assert fr.extraction_ok is False
        assert fr.title == "" and fr.extractor_name == "" and fr.char_count == 0

    def test_fetch_and_extract_wrapper_returns_text(self):
        # Backward-compat string wrapper delegates to fetch_and_extract_doc.
        fr = FetchResult(text="page body", url="https://a", title="T", extraction_ok=True)
        with patch("aido.research.web_fetch.fetch_and_extract_doc", return_value=fr) as m:
            out = fetch_and_extract("https://a", {})
        assert out == "page body"
        m.assert_called_once()


class TestFetchUrlCapture:
    def test_builds_record_from_fetchresult(self):
        from aido.nodes.researcher import _fetch_url_capture

        fr = FetchResult(
            text="the source text",
            url="https://a",
            title="A Title",
            char_count=15,
            extractor_name="trafilatura",
            extraction_ok=True,
        )
        with patch("aido.research.web_fetch.fetch_and_extract_doc", return_value=fr):
            content, record = _fetch_url_capture("https://a", {})
        assert content == "the source text"
        assert record["url"] == "https://a"
        assert record["title"] == "A Title"
        assert record["extractor_name"] == "trafilatura"
        assert record["text"] == "the source text"
        assert record["extraction_ok"] is True
        assert record["char_count"] == len("the source text")

    def test_no_url_returns_none_record(self):
        from aido.nodes.researcher import _fetch_url_capture

        content, record = _fetch_url_capture("", {})
        assert record is None
        assert "no URL" in content

    def test_failed_fetch_record_marks_not_ok(self):
        from aido.nodes.researcher import _fetch_url_capture

        fr = FetchResult(
            text="[non-text content at https://a: image/png]",
            url="https://a",
            extraction_ok=False,
            failure_reason="non-text content: image/png",
        )
        with patch("aido.research.web_fetch.fetch_and_extract_doc", return_value=fr):
            _content, record = _fetch_url_capture("https://a", {})
        assert record["extraction_ok"] is False
        assert "non-text" in record["failure_reason"]

    def test_exception_still_yields_record(self):
        from aido.nodes.researcher import _fetch_url_capture

        with patch(
            "aido.research.web_fetch.fetch_and_extract_doc",
            side_effect=RuntimeError("boom"),
        ):
            content, record = _fetch_url_capture("https://a", {})
        assert "Error fetching" in content
        assert record is not None
        assert record["extraction_ok"] is False
        assert "boom" in record["failure_reason"]


class TestHandleToolCallsCapture:
    def test_web_fetch_appends_capture(self):
        from aido.nodes import researcher

        captures: list = []
        with patch.object(
            researcher,
            "_fetch_url_capture",
            return_value=("page text", {"url": "https://a", "text": "page text"}),
        ):
            results = researcher._handle_tool_calls(
                _response([_tool_block("web_fetch", url="https://a")]),
                {},
                captures=captures,
            )
        assert len(captures) == 1
        assert captures[0]["url"] == "https://a"
        assert results[0]["content"] == "page text"

    def test_n_fetches_yield_n_captures(self):
        from aido.nodes import researcher

        captures: list = []
        blocks = [
            _tool_block("web_fetch", url="https://a"),
            _tool_block("web_fetch", url="https://b"),
            _tool_block("web_fetch", url="https://c"),
        ]
        with patch.object(
            researcher,
            "_fetch_url_capture",
            side_effect=lambda url, cfg: (f"text-{url}", {"url": url, "text": f"text-{url}"}),
        ):
            researcher._handle_tool_calls(_response(blocks), {}, captures=captures)
        assert [c["url"] for c in captures] == ["https://a", "https://b", "https://c"]

    def test_web_search_not_captured(self):
        from aido.nodes import researcher

        captures: list = []
        with patch.object(researcher, "execute_web_search", return_value="search summary"):
            researcher._handle_tool_calls(
                _response([_tool_block("web_search", query="q")]),
                {},
                "claude-haiku-4-5",
                captures=captures,
            )
        assert captures == []  # search-surfaced, not a fetched source

    def test_captures_none_returns_content_without_capturing(self):
        # TASK-0: _handle_tool_calls always goes through _fetch_url_capture (the
        # record feeds the per-call retrieval log), but with captures=None the record
        # is discarded — content is still returned to the model unchanged.
        from aido.nodes import researcher

        record = {
            "url": "https://a",
            "title": "",
            "char_count": 10,
            "extractor_name": "trafilatura",
            "text": "plain text",
            "extraction_ok": True,
            "failure_reason": "",
        }
        with patch.object(
            researcher, "_fetch_url_capture", return_value=("plain text", record)
        ) as m:
            results = researcher._handle_tool_calls(
                _response([_tool_block("web_fetch", url="https://a")]), {}
            )
        m.assert_called_once()
        assert results[0]["content"] == "plain text"


def test_fetched_sources_field_on_state():
    from aido import state

    assert "fetched_sources" in state.ResearchState.__annotations__


# ---------------------------------------------------------------------------
# T-03: compression-exemption invariant (the ledger is never an input to any
# prose summarizer/truncator — 6 points)
# ---------------------------------------------------------------------------

import inspect

_LEDGER_TOKENS = ("provenance_ledger", "fetched_sources")


def _compression_callables():
    """The six compression/truncation points the ledger must bypass (audit DV-1)."""
    from aido.cli_backends import trim_history
    from aido.nodes.common import _summarize_history
    from aido.nodes.research import (
        _cap_report_for_synthesis,
        _summarize_to_scratchpad,
        merge_findings_node,
    )

    return {
        "_summarize_to_scratchpad": _summarize_to_scratchpad,
        "_cap_report_for_synthesis": _cap_report_for_synthesis,
        "_summarize_history": _summarize_history,
        "trim_history": trim_history,
        # merge_findings_node holds the inline `synthesis[:20000]` truncation
        "merge_findings_node": merge_findings_node,
    }


class TestCompressionExemptionInvariant:
    def test_no_compression_fn_takes_the_ledger_as_a_param(self):
        for name, fn in _compression_callables().items():
            params = set(inspect.signature(fn).parameters)
            assert not (params & set(_LEDGER_TOKENS)), (
                f"{name} accepts a ledger param — invariant violated"
            )

    def test_no_compression_fn_body_references_the_ledger(self):
        # If a future edit threads provenance_ledger / fetched_sources into a
        # summarizer (reading it from cfg/state to compress), this fails loudly.
        for name, fn in _compression_callables().items():
            src = inspect.getsource(fn)
            for token in _LEDGER_TOKENS:
                assert token not in src, (
                    f"{name} references {token} — the ledger must bypass compression"
                )

    def test_search_system_prompt_does_not_mention_the_ledger(self):
        from aido.web_search_backends import _FOUNDRY_SEARCH_SYSTEM

        lowered = _FOUNDRY_SEARCH_SYSTEM.lower()
        assert "provenance_ledger" not in lowered
        assert "fetched_sources" not in lowered

    def test_ledger_reducer_is_an_accumulator_not_a_summarizer(self):
        # The field's reducer must accumulate (merge_provenance), never replace or
        # compress. Guards against wiring a lossy reducer.
        import typing

        from aido import state
        from aido.research.provenance import merge_provenance

        # state.py uses `from __future__ import annotations`; get_type_hints with
        # include_extras resolves the ForwardRef and keeps the Annotated metadata.
        hints = typing.get_type_hints(state.ResearchState, include_extras=True)
        prov = hints["provenance_ledger"]
        # Annotated[list, merge_provenance] — the reducer is the metadata arg
        assert merge_provenance in getattr(prov, "__metadata__", ())

    def test_ledger_unchanged_across_a_compression_cycle(self):
        # Byte-for-byte: running the pure truncators on prose does not touch a
        # ledger held alongside (they operate on strings, not the ledger field).
        import copy

        from aido.cli_backends import trim_history

        ledger = [
            {"claim_hash": "h1", "claim": "c1", "verbatim_quote": "q1", "verdict": "SUPPORTED"},
            {"claim_hash": "h2", "claim": "c2", "verbatim_quote": "q2", "verdict": "CONTRADICTED"},
        ]
        snapshot = copy.deepcopy(ledger)
        long_prose = ("section A\n\n---\n\n" * 5000) + "tail"
        _ = trim_history(long_prose, max_chars=200)  # compresses prose only
        assert ledger == snapshot  # ledger untouched


# ---------------------------------------------------------------------------
# T-04: claim→quote extraction (anti-fabrication guard + node)
# ---------------------------------------------------------------------------

import json as _json

from aido.research.provenance_extract import (
    build_sources_block,
    parse_extraction_response,
    quote_present,
    sources_by_url,
)

_SRC_TEXT = (
    "Claude Code emits OpenTelemetry when CLAUDE_CODE_ENABLE_TELEMETRY=1 is set. "
    "The CLI forwards TRACEPARENT to subprocesses automatically."
)
_FETCHED = [
    {
        "url": "https://docs/monitoring",
        "title": "Monitoring",
        "text": _SRC_TEXT,
        "extraction_ok": True,
        "char_count": len(_SRC_TEXT),
        "extractor_name": "trafilatura",
    },
    {
        "url": "https://failed",
        "title": "",
        "text": "",
        "extraction_ok": False,
        "failure_reason": "non-text content: image/png",
    },
]


class TestQuotePresent:
    def test_exact_substring(self):
        assert quote_present("forwards TRACEPARENT to subprocesses", _SRC_TEXT)

    def test_whitespace_reflow_tolerant(self):
        assert quote_present("forwards   TRACEPARENT\n to   subprocesses", _SRC_TEXT)

    def test_absent_quote_rejected(self):
        assert not quote_present("forwards TRACEPARENT to the moon", _SRC_TEXT)

    def test_too_short_rejected(self):
        assert not quote_present("the", _SRC_TEXT, min_chars=20)


class TestBuildSourcesBlock:
    def test_includes_ok_sources_only(self):
        block = build_sources_block(_FETCHED)
        assert "https://docs/monitoring" in block
        assert "https://failed" not in block  # extraction_ok=False excluded

    def test_truncates_per_source(self):
        big = [{"url": "https://x", "text": "y" * 10000, "extraction_ok": True}]
        block = build_sources_block(big, per_source_chars=100)
        assert block.count("y") == 100


class TestSourcesByUrl:
    def test_maps_ok_sources(self):
        m = sources_by_url(_FETCHED)
        assert m == {"https://docs/monitoring": _SRC_TEXT}


class TestParseExtractionResponse:
    def _url_text(self):
        return sources_by_url(_FETCHED)

    def test_accepts_valid_entry_with_present_quote(self):
        raw = _json.dumps(
            [
                {
                    "claim": "Claude Code emits OpenTelemetry.",
                    "source_url": "https://docs/monitoring",
                    "verbatim_quote": "Claude Code emits OpenTelemetry when CLAUDE_CODE_ENABLE_TELEMETRY=1",
                }
            ]
        )
        out = parse_extraction_response(raw, self._url_text(), min_quote_chars=10)
        assert len(out) == 1
        assert out[0]["source_url"] == "https://docs/monitoring"
        assert out[0]["claim_hash"]  # computed

    def test_rejects_fabricated_quote(self):
        raw = _json.dumps(
            [
                {
                    "claim": "Claude Code phones home to Mars.",
                    "source_url": "https://docs/monitoring",
                    "verbatim_quote": "Claude Code transmits all data to Mars servers",
                }
            ]
        )
        out = parse_extraction_response(raw, self._url_text(), min_quote_chars=10)
        assert out == []  # quote not in source → rejected

    def test_rejects_hallucinated_url(self):
        raw = _json.dumps(
            [
                {
                    "claim": "x",
                    "source_url": "https://never-fetched",
                    "verbatim_quote": "Claude Code emits OpenTelemetry",
                }
            ]
        )
        out = parse_extraction_response(raw, self._url_text(), min_quote_chars=10)
        assert out == []

    def test_rejects_short_quote(self):
        raw = _json.dumps(
            [
                {
                    "claim": "x",
                    "source_url": "https://docs/monitoring",
                    "verbatim_quote": "Claude",
                }
            ]
        )
        out = parse_extraction_response(raw, self._url_text(), min_quote_chars=20)
        assert out == []

    def test_handles_code_fences(self):
        raw = (
            "```json\n"
            + _json.dumps(
                [
                    {
                        "claim": "TRACEPARENT is forwarded.",
                        "source_url": "https://docs/monitoring",
                        "verbatim_quote": "forwards TRACEPARENT to subprocesses automatically",
                    }
                ]
            )
            + "\n```"
        )
        out = parse_extraction_response(raw, self._url_text(), min_quote_chars=10)
        assert len(out) == 1

    def test_garbage_returns_empty(self):
        assert parse_extraction_response("not json at all", self._url_text()) == []
        assert parse_extraction_response("", self._url_text()) == []

    def test_missing_fields_skipped(self):
        raw = _json.dumps([{"claim": "x"}, {"source_url": "https://docs/monitoring"}])
        assert parse_extraction_response(raw, self._url_text()) == []


class TestProvenanceExtractionNode:
    def _state(self, **over):
        s = {
            "research_config": {},
            "researcher_draft": "Claude Code emits OpenTelemetry.",
            "fetched_sources": _FETCHED,
        }
        s.update(over)
        return s

    def test_extracts_and_returns_ledger(self):
        from aido.nodes import provenance as pnode

        raw = _json.dumps(
            [
                {
                    "claim": "Claude Code emits OpenTelemetry.",
                    "source_url": "https://docs/monitoring",
                    "verbatim_quote": "Claude Code emits OpenTelemetry when CLAUDE_CODE_ENABLE_TELEMETRY=1",
                }
            ]
        )
        resp = MagicMock(success=True, content=raw)
        with (
            patch.object(pnode, "_retry_claude_call", return_value=resp),
            patch.object(pnode, "make_backend", return_value=MagicMock()),
        ):
            out = pnode.provenance_extraction_node(self._state())
        assert "provenance_ledger" in out
        assert len(out["provenance_ledger"]) == 1
        assert out["provenance_ledger"][0]["claim_hash"]

    def test_noop_when_disabled(self):
        from aido.nodes import provenance as pnode

        out = pnode.provenance_extraction_node(
            self._state(research_config={"provenance": {"enabled": False}})
        )
        assert out == {}

    def test_noop_when_no_fetched_sources(self):
        from aido.nodes import provenance as pnode

        out = pnode.provenance_extraction_node(self._state(fetched_sources=[]))
        assert out == {}

    def test_noop_when_llm_empty(self):
        from aido.nodes import provenance as pnode

        resp = MagicMock(success=False, content="")
        with (
            patch.object(pnode, "_retry_claude_call", return_value=resp),
            patch.object(pnode, "make_backend", return_value=MagicMock()),
        ):
            out = pnode.provenance_extraction_node(self._state())
        assert out == {}


# ---------------------------------------------------------------------------
# T-05: D6 validation — NLI/haiku mapping + node
# ---------------------------------------------------------------------------

from aido.research.provenance_validate import (
    MODEL_HAIKU,
    MODEL_NLI,
    MODEL_UNAVAILABLE,
    map_nli_to_verdict,
    parse_haiku_verdict,
    validate_entry,
)


class _R:
    """Minimal stand-in for citation_validator.nli.NLIResult."""

    def __init__(self, label, score=0.0):
        self.label = label
        self.score = score


class TestMapNliToVerdict:
    def test_entailment_high_score_supported(self):
        assert map_nli_to_verdict("ENTAILMENT", 0.9, pass_threshold=0.75) == "SUPPORTED"

    def test_entailment_low_score_plausible(self):
        assert map_nli_to_verdict("ENTAILMENT", 0.5, pass_threshold=0.75) == "PLAUSIBLE"

    def test_contradiction(self):
        assert map_nli_to_verdict("CONTRADICTION", 0.9, pass_threshold=0.75) == "CONTRADICTED"

    def test_neutral_plausible(self):
        assert map_nli_to_verdict("NEUTRAL", 0.9, pass_threshold=0.75) == "PLAUSIBLE"

    def test_error_returns_none(self):
        assert map_nli_to_verdict("ERROR", 0.0, pass_threshold=0.75) is None
        assert map_nli_to_verdict("SKIPPED", 0.0, pass_threshold=0.75) is None
        assert map_nli_to_verdict("???", 0.0, pass_threshold=0.75) is None


class TestParseHaikuVerdict:
    def test_extracts_verdict(self):
        assert parse_haiku_verdict("LLM-HAIKU (SUPPORTED)") == "SUPPORTED"
        assert parse_haiku_verdict("LLM-HAIKU (CONTRADICTED)") == "CONTRADICTED"

    def test_invalid_defaults_unverifiable(self):
        assert parse_haiku_verdict("LLM-HAIKU (BOGUS)") == "UNVERIFIABLE"
        assert parse_haiku_verdict("garbage") == "UNVERIFIABLE"


class TestValidateEntry:
    def _entry(self):
        return {
            "claim_hash": "h",
            "claim": "Claude Code emits OTel.",
            "source_url": "https://a",
            "verbatim_quote": "Claude Code emits OpenTelemetry",
        }

    def test_entailment_marks_supported_via_nli(self):
        out = validate_entry(
            self._entry(),
            classify_fn=lambda p, h: _R("ENTAILMENT", 0.95),
            haiku_fn=None,
            pass_threshold=0.75,
        )
        assert out["verdict"] == "SUPPORTED"
        assert out["model"] == MODEL_NLI

    def test_contradiction_surfaced(self):
        out = validate_entry(
            self._entry(),
            classify_fn=lambda p, h: _R("CONTRADICTION", 0.9),
            haiku_fn=None,
        )
        assert out["verdict"] == "CONTRADICTED"

    def test_nli_error_falls_back_to_haiku(self):
        out = validate_entry(
            self._entry(),
            classify_fn=lambda p, h: _R("ERROR", 0.0),
            haiku_fn=lambda c, a: _R("LLM-HAIKU (SUPPORTED)", 0.0),
            haiku_fallback=True,
        )
        assert out["verdict"] == "SUPPORTED"
        assert out["model"] == MODEL_HAIKU

    def test_nli_error_no_haiku_defaults_unverifiable(self):
        out = validate_entry(
            self._entry(),
            classify_fn=lambda p, h: _R("ERROR", 0.0),
            haiku_fn=None,
            haiku_fallback=True,
        )
        assert out["verdict"] == "UNVERIFIABLE"
        assert out["model"] == MODEL_UNAVAILABLE

    def test_nli_error_haiku_disabled_defaults_unverifiable(self):
        out = validate_entry(
            self._entry(),
            classify_fn=lambda p, h: _R("ERROR", 0.0),
            haiku_fn=lambda c, a: _R("LLM-HAIKU (SUPPORTED)"),
            haiku_fallback=False,
        )
        assert out["verdict"] == "UNVERIFIABLE"

    def test_missing_quote_unverifiable(self):
        out = validate_entry(
            {"claim": "x", "verbatim_quote": ""},
            classify_fn=lambda p, h: _R("ENTAILMENT", 0.99),
        )
        assert out["verdict"] == "UNVERIFIABLE"

    def test_premise_is_quote_hypothesis_is_claim(self):
        # Guard the argument order: classify(premise=quote, hypothesis=claim).
        seen = {}

        def fake_classify(premise, hypothesis):
            seen["premise"] = premise
            seen["hypothesis"] = hypothesis
            return _R("ENTAILMENT", 0.9)

        validate_entry(self._entry(), classify_fn=fake_classify)
        assert seen["premise"] == "Claude Code emits OpenTelemetry"  # the quote
        assert seen["hypothesis"] == "Claude Code emits OTel."  # the claim


class TestProvenanceValidationNode:
    def _state(self, ledger, **over):
        s = {"research_config": {}, "provenance_ledger": ledger}
        s.update(over)
        return s

    def _entry(self, **kw):
        e = {
            "claim_hash": "h1",
            "claim": "Claude Code emits OTel.",
            "source_url": "https://a",
            "verbatim_quote": "Claude Code emits OpenTelemetry",
        }
        e.update(kw)
        return e

    def test_validates_pending_entries(self):
        from aido.nodes import provenance as pnode

        with patch.object(
            pnode,
            "_load_nli",
            return_value=(lambda p, h: _R("ENTAILMENT", 0.95), None),
        ):
            out = pnode.provenance_validation_node(self._state([self._entry()]))
        assert out["provenance_ledger"][0]["verdict"] == "SUPPORTED"

    def test_noop_when_disabled(self):
        from aido.nodes import provenance as pnode

        out = pnode.provenance_validation_node(
            self._state([self._entry()], research_config={"provenance": {"enabled": False}})
        )
        assert out == {}

    def test_noop_when_nothing_pending(self):
        from aido.nodes import provenance as pnode

        out = pnode.provenance_validation_node(self._state([self._entry(verdict="SUPPORTED")]))
        assert out == {}

    def test_nli_unavailable_marks_unverifiable_not_silent(self):
        # TASK-0: when roberta is unimportable AND the backend haiku fallback is
        # also unavailable, entries degrade to UNVERIFIABLE + model=nli-unavailable
        # (honest "could not validate"), never a silent haiku content verdict.
        from aido.nodes import provenance as pnode

        def _backend_down(*_a, **_k):
            return SimpleNamespace(success=False, content="", error="backend unavailable")

        with (
            patch.object(pnode, "_load_nli", return_value=(None, None)),
            patch.object(pnode, "make_backend", lambda _cfg: object()),
            patch("aido.nodes.common._retry_claude_call", _backend_down),
        ):
            out = pnode.provenance_validation_node(self._state([self._entry()]))
        entry = out["provenance_ledger"][0]
        assert entry["verdict"] == "UNVERIFIABLE"
        assert entry["model"] == MODEL_UNAVAILABLE


# ---------------------------------------------------------------------------
# T-07: synthesis + critic prompt injection (AD-2)
# ---------------------------------------------------------------------------

from aido.research.provenance import (
    format_critic_sources_block,
    format_synthesis_provenance_block,
)


class TestFormatSynthesisProvenanceBlock:
    def test_lists_validated_entries_with_verdict(self):
        ledger = [
            {
                "claim": "Claude Code emits OTel.",
                "source_url": "https://a",
                "verbatim_quote": "Claude Code emits OpenTelemetry",
                "verdict": "SUPPORTED",
            },
            {
                "claim": "X phones Mars.",
                "source_url": "https://b",
                "verbatim_quote": "no such thing",
                "verdict": "CONTRADICTED",
            },
        ]
        block = format_synthesis_provenance_block(ledger)
        assert "VERIFIABLE" in block  # instruction present
        assert "[SUPPORTED]" in block and "[CONTRADICTED]" in block
        assert "https://a" in block

    def test_skips_unvalidated_entries(self):
        ledger = [{"claim": "c", "source_url": "u", "verbatim_quote": "q"}]  # no verdict
        assert format_synthesis_provenance_block(ledger) == ""

    def test_empty_ledger_returns_empty(self):
        assert format_synthesis_provenance_block([]) == ""
        assert format_synthesis_provenance_block(None) == ""  # type: ignore[arg-type]


class TestFormatCriticSourcesBlock:
    def test_lists_fetched_sources_with_framing(self):
        sources = [
            {"url": "https://a", "title": "A", "text": "some text", "extraction_ok": True},
            {"url": "https://bad", "text": "", "extraction_ok": False},
        ]
        block = format_critic_sources_block(sources)
        assert "https://a" in block
        assert "https://bad" not in block  # not extraction_ok
        # framing: don't challenge retrieval, challenge substance
        assert "not live-fetched" in block.lower() or "retrieved" in block.lower()

    def test_empty_returns_empty(self):
        assert format_critic_sources_block([]) == ""
        assert format_critic_sources_block([{"url": "x", "extraction_ok": False}]) == ""


class TestSynthesisInjection:
    def test_round_synthesis_passes_provenance_block(self):
        from aido.nodes import round_synthesis as rs

        captured = {}

        def fake_load_prompt(name, /, **kwargs):
            captured.update(kwargs)
            return "PROMPT"

        fake_block = MagicMock()
        fake_block.type = "text"
        fake_block.text = "## Temporal Scope\nfinal"
        fake_resp = MagicMock(content=[fake_block])
        fake_backend = MagicMock()
        fake_backend.create.return_value = fake_resp

        state = {
            "research_config": {},
            "researcher_draft": "draft",
            "provenance_ledger": [
                {
                    "claim": "c",
                    "source_url": "https://a",
                    "verbatim_quote": "the verbatim quote here",
                    "verdict": "SUPPORTED",
                }
            ],
        }
        with (
            patch.object(rs, "load_prompt", fake_load_prompt),
            patch.object(rs, "make_backend", return_value=fake_backend),
        ):
            rs.round_synthesis_node(state)
        assert "provenance_block" in captured
        assert "VERIFIABLE" in captured["provenance_block"]


class TestCriticInjection:
    def test_render_prompt_includes_provenance_block(self):
        from aido.nodes.stage2_critics import _render_prompt

        block = "## Sources Fetched In-Session\n- https://a"
        out = _render_prompt(
            "skeptic", "q", "gap", web_search=False, max_searches=0, provenance_block=block
        )
        assert "https://a" in out
        assert "Sources Fetched In-Session" in out

    def test_render_prompt_omits_when_empty(self):
        from aido.nodes.stage2_critics import _render_prompt

        out = _render_prompt("skeptic", "q", "gap", web_search=False, max_searches=0)
        assert "Sources Fetched In-Session" not in out


# ---------------------------------------------------------------------------
# T-08: D7 cross-run persistence (sidecar + reconcile)
# ---------------------------------------------------------------------------

from aido.research.provenance_sidecar import (
    load_sidecar,
    reconcile,
    save_sidecar,
    sidecar_path,
)


class TestSidecarIO:
    def test_sidecar_path(self):
        assert sidecar_path("docs/research/foo.md") == "docs/research/foo.provenance.jsonl"

    def test_load_absent_returns_empty(self, tmp_path):
        assert load_sidecar(str(tmp_path / "nope.md")) == []

    def test_save_then_load_roundtrip(self, tmp_path):
        doc = str(tmp_path / "doc.md")
        ledger = [
            {"claim_hash": "h1", "claim": "c1", "verdict": "SUPPORTED"},
            {"claim_hash": "h2", "claim": "c2", "verdict": "CONTRADICTED"},
        ]
        save_sidecar(doc, ledger)
        assert (tmp_path / "doc.provenance.jsonl").exists()
        loaded = load_sidecar(doc)
        assert loaded == ledger

    def test_load_skips_corrupt_lines(self, tmp_path):
        p = tmp_path / "doc.provenance.jsonl"
        p.write_text('{"claim_hash": "h1"}\nnot json\n{"claim_hash": "h2"}\n', encoding="utf-8")
        loaded = load_sidecar(str(tmp_path / "doc.md"))
        assert [e["claim_hash"] for e in loaded] == ["h1", "h2"]


class TestReconcile:
    def test_carries_forward_validated_unchanged(self):
        prior = [
            {
                "claim_hash": "h1",
                "claim": "c",
                "verdict": "SUPPORTED",
                "model": "nli",
                "first_seen_commit": "aaa",
            }
        ]
        active = [{"claim_hash": "h1", "claim": "c", "verbatim_quote": "q"}]
        r = reconcile(prior, active, commit="bbb")
        assert len(r["carried"]) == 1
        c = r["carried"][0]
        assert c["verdict"] == "SUPPORTED"  # carried, not re-validated
        assert c["first_seen_commit"] == "aaa"  # earliest preserved
        assert c["last_seen_commit"] == "bbb"
        assert r["to_validate"] == []

    def test_new_claim_goes_to_validate(self):
        active = [{"claim_hash": "hNEW", "claim": "c", "verbatim_quote": "q"}]
        r = reconcile([], active, commit="bbb")
        assert len(r["to_validate"]) == 1
        assert r["to_validate"][0]["first_seen_commit"] == "bbb"
        assert "verdict" not in r["to_validate"][0]  # validator fills it

    def test_changed_claim_revalidates(self):
        # prior had a different hash (reworded) → active hash not found → to_validate
        prior = [{"claim_hash": "hOLD", "verdict": "SUPPORTED"}]
        active = [{"claim_hash": "hNEW", "claim": "reworded", "verbatim_quote": "q"}]
        r = reconcile(prior, active, commit="c2")
        assert [e["claim_hash"] for e in r["to_validate"]] == ["hNEW"]
        # the old one is dropped (no longer active)
        assert [e["claim_hash"] for e in r["dropped"]] == ["hOLD"]

    def test_dropped_retained_with_commit(self):
        prior = [{"claim_hash": "hGONE", "verdict": "SUPPORTED"}]
        r = reconcile(prior, [], commit="c3")
        assert r["dropped"][0]["dropped_commit"] == "c3"
        assert r["dropped"][0]["verdict"] == "SUPPORTED"  # history kept

    def test_already_dropped_keeps_original_commit(self):
        prior = [{"claim_hash": "hGONE", "verdict": "x", "dropped_commit": "c1"}]
        r = reconcile(prior, [], commit="c9")
        assert r["dropped"][0]["dropped_commit"] == "c1"  # not overwritten

    def test_prior_without_verdict_revalidated(self):
        # an active claim matching a prior entry that lacks a verdict must re-validate
        prior = [{"claim_hash": "h1"}]  # no verdict
        active = [{"claim_hash": "h1", "claim": "c", "verbatim_quote": "q"}]
        r = reconcile(prior, active, commit="c")
        assert len(r["to_validate"]) == 1
        assert r["carried"] == []


class TestReconcileNode:
    def test_carries_and_marks(self, tmp_path):
        from aido.nodes import provenance as pnode

        doc = str(tmp_path / "doc.md")
        save_sidecar(
            doc,
            [
                {"claim_hash": "hKEEP", "verdict": "SUPPORTED", "first_seen_commit": "a"},
                {"claim_hash": "hGONE", "verdict": "PLAUSIBLE"},
            ],
        )
        state = {
            "research_config": {},
            "report_path": doc,
            "provenance_ledger": [
                {"claim_hash": "hKEEP", "claim": "c", "verbatim_quote": "q"},
                {"claim_hash": "hNEW", "claim": "n", "verbatim_quote": "q2"},
            ],
        }
        with patch.object(pnode, "current_commit", return_value="z"):
            out = pnode.provenance_reconcile_node(state)
        ledger = out["provenance_ledger"]
        by_hash = {e["claim_hash"]: e for e in ledger}
        assert by_hash["hKEEP"]["verdict"] == "SUPPORTED"  # carried
        assert "verdict" not in by_hash["hNEW"]  # to validate
        assert by_hash["hGONE"]["dropped_commit"] == "z"  # dropped

    def test_noop_without_report_path(self, tmp_path):
        from aido.nodes import provenance as pnode

        out = pnode.provenance_reconcile_node(
            {"research_config": {}, "provenance_ledger": [{"claim_hash": "h"}]}
        )
        assert out == {}

    def test_noop_when_disabled(self, tmp_path):
        from aido.nodes import provenance as pnode

        out = pnode.provenance_reconcile_node(
            {
                "research_config": {"provenance": {"enabled": False}},
                "report_path": str(tmp_path / "d.md"),
                "provenance_ledger": [{"claim_hash": "h"}],
            }
        )
        assert out == {}


# ---------------------------------------------------------------------------
# T-09: render provenance appendix + sidecar hyperlink (commit path)
# ---------------------------------------------------------------------------

from aido.research.provenance import render_provenance_appendix

_DOC_1_1_0 = """\
---
title: "T"
category: research
template_version: "research-1.1.0"
---

<!-- doc:region name="context" kind="immutable" -->
ctx
<!-- /doc:region name="context" -->

<!-- doc:region name="body" kind="replaceable" -->
body
<!-- /doc:region name="body" -->

<!-- doc:region name="appendix_research_prompt" kind="immutable" -->
prompt
<!-- /doc:region name="appendix_research_prompt" -->

<!-- doc:region name="appendix_provenance" kind="replaceable" -->
(none yet)
<!-- /doc:region name="appendix_provenance" -->

<!-- doc:region name="run_history" kind="append_only" -->
## Run History
<!-- /doc:region name="run_history" -->
"""

_DOC_1_0_0_NO_PROV = """\
---
title: "T"
category: research
template_version: "research-1.0.0"
---

<!-- doc:region name="context" kind="immutable" -->
ctx
<!-- /doc:region name="context" -->

<!-- doc:region name="body" kind="replaceable" -->
body
<!-- /doc:region name="body" -->

<!-- doc:region name="appendix_research_prompt" kind="immutable" -->
prompt
<!-- /doc:region name="appendix_research_prompt" -->

<!-- doc:region name="run_history" kind="append_only" -->
## Run History
<!-- /doc:region name="run_history" -->
"""


class TestRenderProvenanceAppendix:
    def test_table_and_sidecar_link(self):
        ledger = [
            {
                "claim": "Claude emits OTel",
                "source_url": "https://a",
                "verbatim_quote": "emits OpenTelemetry",
                "verdict": "SUPPORTED",
            },
            {
                "claim": "phones mars",
                "source_url": "https://b",
                "verbatim_quote": "no",
                "verdict": "CONTRADICTED",
            },
        ]
        out = render_provenance_appendix(ledger, "foo.provenance.jsonl")
        assert "[foo.provenance.jsonl](foo.provenance.jsonl)" in out  # mandatory link
        assert "[VERIFIABLE]" in out  # SUPPORTED → tag
        assert "[CONTRADICTED]" in out
        assert "| Verdict | Claim | Source | Quote |" in out

    def test_escapes_pipes(self):
        ledger = [
            {"claim": "a | b", "source_url": "u", "verbatim_quote": "q", "verdict": "SUPPORTED"}
        ]
        out = render_provenance_appendix(ledger, "s.jsonl")
        assert "a \\| b" in out  # pipe escaped so table isn't broken

    def test_no_validated_entries_still_links_sidecar(self):
        out = render_provenance_appendix([{"claim": "c"}], "s.jsonl")  # no verdict
        assert "[s.jsonl](s.jsonl)" in out
        assert "no validated provenance" in out.lower()


class TestCommitProvenanceAppendix:
    def _ledger(self):
        return [
            {
                "claim_hash": "h1",
                "claim": "Claude emits OTel",
                "source_url": "https://a",
                "verbatim_quote": "emits OpenTelemetry",
                "verdict": "SUPPORTED",
            },
        ]

    def test_writes_region_and_sidecar_on_1_1_0_doc(self, tmp_path):
        from aido.doc_contract import parse_regions
        from aido.nodes.research import _commit_provenance_appendix

        doc = tmp_path / "r.md"
        doc.write_text(_DOC_1_1_0, encoding="utf-8")
        regions = parse_regions(doc.read_text())
        state = {"research_config": {}, "provenance_ledger": self._ledger()}
        _commit_provenance_appendix(str(doc), state, regions)

        final = doc.read_text()
        assert "[VERIFIABLE]" in final
        assert "r.provenance.jsonl" in final  # sidecar link rendered
        assert (tmp_path / "r.provenance.jsonl").exists()  # sidecar written

    def test_upgrades_1_0_0_doc_missing_region(self, tmp_path):
        from aido.doc_contract import parse_regions
        from aido.nodes.research import _commit_provenance_appendix

        doc = tmp_path / "r.md"
        doc.write_text(_DOC_1_0_0_NO_PROV, encoding="utf-8")
        regions = parse_regions(doc.read_text())  # no appendix_provenance
        state = {"research_config": {}, "provenance_ledger": self._ledger()}
        _commit_provenance_appendix(str(doc), state, regions)

        final = doc.read_text()
        assert 'name="appendix_provenance"' in final  # region inserted by guard
        assert "research-1.1.0" in final  # version bumped
        assert "[VERIFIABLE]" in final

    def test_noop_when_no_verdicts(self, tmp_path):
        from aido.doc_contract import parse_regions
        from aido.nodes.research import _commit_provenance_appendix

        doc = tmp_path / "r.md"
        doc.write_text(_DOC_1_1_0, encoding="utf-8")
        regions = parse_regions(doc.read_text())
        state = {"research_config": {}, "provenance_ledger": [{"claim_hash": "h", "claim": "c"}]}
        _commit_provenance_appendix(str(doc), state, regions)
        assert not (tmp_path / "r.provenance.jsonl").exists()  # nothing persisted

    def test_noop_when_disabled(self, tmp_path):
        from aido.doc_contract import parse_regions
        from aido.nodes.research import _commit_provenance_appendix

        doc = tmp_path / "r.md"
        doc.write_text(_DOC_1_1_0, encoding="utf-8")
        regions = parse_regions(doc.read_text())
        state = {
            "research_config": {"provenance": {"enabled": False}},
            "provenance_ledger": self._ledger(),
        }
        _commit_provenance_appendix(str(doc), state, regions)
        assert not (tmp_path / "r.provenance.jsonl").exists()


# ---------------------------------------------------------------------------
# T-10: false-downgrade regression + node-chain integration
# ---------------------------------------------------------------------------

import json as _json2


class _NLI:
    def __init__(self, label, score=0.9):
        self.label = label
        self.score = score


class TestFalseDowngradeRegression:
    """Reproduces the 2026-06-02 bug: a fetched + verified claim must end up
    tagged [VERIFIABLE] in synthesis, not downgraded — and critics must not
    raise a 'not fetched' challenge. Fails on pre-T-07 main (no provenance block).
    """

    _SOURCE = "Claude Code emits OpenTelemetry when CLAUDE_CODE_ENABLE_TELEMETRY=1 is set."

    def _state_after_research(self):
        return {
            "research_config": {},
            "researcher_draft": "Claude Code emits OpenTelemetry.",
            "fetched_sources": [
                {
                    "url": "https://docs/monitoring",
                    "title": "Monitoring",
                    "text": self._SOURCE,
                    "char_count": len(self._SOURCE),
                    "extractor_name": "trafilatura",
                    "extraction_ok": True,
                }
            ],
            "provenance_ledger": [],
        }

    def test_chain_yields_verifiable_fact_in_synthesis_prompt(self):
        from aido.nodes import provenance as pnode
        from aido.nodes import round_synthesis as rs

        state = self._state_after_research()

        # 1) extraction (mock the extractor LLM → claim→quote present in source)
        extract_json = _json2.dumps(
            [
                {
                    "claim": "Claude Code emits OpenTelemetry.",
                    "source_url": "https://docs/monitoring",
                    "verbatim_quote": "Claude Code emits OpenTelemetry when CLAUDE_CODE_ENABLE_TELEMETRY=1",
                }
            ]
        )
        with (
            patch.object(
                pnode,
                "_retry_claude_call",
                return_value=MagicMock(success=True, content=extract_json),
            ),
            patch.object(pnode, "make_backend", return_value=MagicMock()),
        ):
            ext = pnode.provenance_extraction_node(state)
        state["provenance_ledger"] = merge_provenance(
            state["provenance_ledger"], ext["provenance_ledger"]
        )
        assert state["provenance_ledger"], "extraction produced no entries"

        # 2) validation (mock NLI → ENTAILMENT → SUPPORTED)
        with patch.object(
            pnode, "_load_nli", return_value=(lambda p, h: _NLI("ENTAILMENT", 0.95), None)
        ):
            val = pnode.provenance_validation_node(state)
        state["provenance_ledger"] = merge_provenance(
            state["provenance_ledger"], val["provenance_ledger"]
        )
        verdicts = {e["claim_hash"]: e["verdict"] for e in state["provenance_ledger"]}
        assert "SUPPORTED" in verdicts.values(), "claim was not validated SUPPORTED"

        # 3) synthesis — capture the prompt; it must carry the VERIFIABLE block
        captured = {}

        def fake_load_prompt(name, /, **kwargs):
            captured.update(kwargs)
            return "PROMPT"

        blk = MagicMock(type="text", text="## Temporal Scope\nx")
        with (
            patch.object(rs, "load_prompt", fake_load_prompt),
            patch.object(
                rs,
                "make_backend",
                return_value=MagicMock(create=MagicMock(return_value=MagicMock(content=[blk]))),
            ),
        ):
            rs.round_synthesis_node(state)

        block = captured.get("provenance_block", "")
        assert "VERIFIABLE" in block  # synthesis instructed to tag, not downgrade
        assert "Claude Code emits OpenTelemetry" in block
        assert "do NOT downgrade" in block or "do not downgrade" in block.lower()

    def test_wired_critic_node_injects_provenance(self):
        # The WIRED critic (nodes/critics.critic_node, dispatched by the graph) must
        # see the fetched-source block so it doesn't raise a false "not fetched"
        # challenge. Tests the live path — fails on pre-fix code where critic_node
        # didn't inject provenance.
        from aido.nodes import critics as cm

        captured = {}

        class _FakeRunner:
            def run(self, prompt, spec, cfg):
                captured["prompt"] = prompt
                return '{"perspective": "skeptic", "findings": [], "challenge_count": 0}'

        state = {
            **self._state_after_research(),
            "research_prompt": "q",
            "current_critic_spec": {"perspective": "skeptic", "model": "sonnet"},
        }
        with patch.object(cm, "_make_runner", return_value=_FakeRunner()):
            cm.critic_node(state)
        prompt = captured["prompt"]
        assert "https://docs/monitoring" in prompt  # fetched URL surfaced to critic
        assert "not live-fetched" in prompt.lower() or "retrieved" in prompt.lower()

    def test_dropped_entries_excluded_from_synthesis_block(self):
        # A claim dropped in a prior run (dropped_commit set) must not appear in the
        # synthesis provenance block even though it has a verdict (M-03).
        from aido.research.provenance import format_synthesis_provenance_block

        ledger = [
            {"claim": "active", "source_url": "u", "verbatim_quote": "q", "verdict": "SUPPORTED"},
            {
                "claim": "gone",
                "source_url": "u2",
                "verbatim_quote": "q2",
                "verdict": "SUPPORTED",
                "dropped_commit": "abc",
            },
        ]
        block = format_synthesis_provenance_block(ledger)
        assert "active" in block
        assert "gone" not in block


class TestProvenanceNodesNoOpWhenDisabled:
    """The whole chain must be a safe no-op when provenance is disabled."""

    def test_all_nodes_noop(self):
        from aido.nodes import provenance as pnode

        cfg = {"provenance": {"enabled": False}}
        st = {
            "research_config": cfg,
            "fetched_sources": [{"url": "u", "text": "t", "extraction_ok": True}],
            "researcher_draft": "d",
            "provenance_ledger": [{"claim_hash": "h", "claim": "c"}],
            "report_path": "x.md",
        }
        assert pnode.provenance_extraction_node(st) == {}
        assert pnode.provenance_reconcile_node(st) == {}
        assert pnode.provenance_validation_node(st) == {}


class TestGraphWiring:
    def test_provenance_nodes_are_wired(self):
        from aido.graphs_research import build_research_graph

        nodes = set(build_research_graph().get_graph().nodes)
        assert {"provenance_extraction", "provenance_reconcile", "provenance_validation"} <= nodes
