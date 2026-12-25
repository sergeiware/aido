"""TASK-0 T-04: deterministic citation-format core (renumber + APA-normalize).

Verifies the format pass renumbers to document order, is idempotent, normalizes loose
source entries to APA, fails loud on orphan refs/defs, and reuses the TASK-0 footnote
parser rather than introducing a second one.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from aido.nodes import citation_format
from aido.nodes.citation_format import (
    CitationFormatError,
    normalize_source_entry,
    renumber_footnotes,
)

_OUT_OF_ORDER = (
    "Claim A [VERIFIABLE][^3]. Claim B [VERIFIABLE][^1].\n"
    "\n"
    "## Sources\n"
    "\n"
    "[^3]: [T3](https://t3).\n"
    "[^1]: [T1](https://t1).\n"
)


class TestRenumber:
    def test_renumbers_to_document_order(self):
        out = renumber_footnotes(_OUT_OF_ORDER)
        assert out == (
            "Claim A [VERIFIABLE][^1]. Claim B [VERIFIABLE][^2].\n"
            "\n"
            "## Sources\n"
            "\n"
            "[^1]: [T3](https://t3).\n"
            "[^2]: [T1](https://t1).\n"
        )

    def test_multicite_renders_ascending(self):
        body = "Both [VERIFIABLE][^2][^1].\n\n[^2]: [B](https://b).\n[^1]: [A](https://a).\n"
        out = renumber_footnotes(body)
        # first-appearance order on the line: 2 then 1 -> 1 then 2 (ascending in output)
        assert "[VERIFIABLE][^1][^2]." in out

    def test_idempotent(self):
        once = renumber_footnotes(_OUT_OF_ORDER)
        twice = renumber_footnotes(once)
        assert once == twice

    def test_no_footnotes_passthrough(self):
        body = "A plain doc with no footnotes.\n"
        assert renumber_footnotes(body) == body

    def test_reuses_aido132_footnote_parser(self):
        # Single-parser guarantee: the module imports the TASK-0 regex, not a new one.
        from aido.nodes import citation_enforcement

        assert citation_format._FOOTNOTE_DEF_RE is citation_enforcement._FOOTNOTE_DEF_RE


class TestOrphanFailurePaths:
    def test_orphan_ref_raises(self):
        body = "Dangling [VERIFIABLE][^9].\n\n[^1]: [A](https://a).\n"
        with pytest.raises(CitationFormatError, match=r"orphan footnote ref"):
            renumber_footnotes(body)

    def test_orphan_def_raises(self):
        body = "Only one ref [VERIFIABLE][^1].\n\n[^1]: [A](https://a).\n[^2]: [B](https://b).\n"
        with pytest.raises(CitationFormatError, match=r"orphan footnote def"):
            renumber_footnotes(body)


class TestNormalizeSourceEntry:
    def test_bullet_link_to_apa(self):
        raw = "- [Threads](https://docs.langchain.com/langsmith/threads) — LangChain docs"
        assert normalize_source_entry("1", raw) == (
            "[^1]: [Threads](https://docs.langchain.com/langsmith/threads). LangChain docs"
        )

    def test_bare_url_entry(self):
        assert normalize_source_entry("2", "Some Title https://example.com/p") == (
            "[^2]: [Some Title](https://example.com/p)."
        )

    def test_entry_without_url_raises(self):
        with pytest.raises(CitationFormatError, match=r"no URL or DOI"):
            normalize_source_entry("3", "A print-only book with no link")


class TestCitationFormatNode:
    def test_node_renumbers_body_in_state(self):
        from aido.nodes.citation_format import citation_format_node

        out = citation_format_node({"merged_report": _OUT_OF_ORDER})
        assert "[VERIFIABLE][^1]. Claim B [VERIFIABLE][^2]." in out["merged_report"]
        assert out["claude_findings"] == out["merged_report"]

    def test_node_noop_in_smoke_mode(self):
        from aido.nodes.citation_format import citation_format_node

        assert citation_format_node({"merged_report": _OUT_OF_ORDER, "smoke_mode": True}) == {}

    def test_node_noop_without_footnotes(self):
        from aido.nodes.citation_format import citation_format_node

        assert citation_format_node({"merged_report": "plain body, no footnotes"}) == {}

    def test_node_defers_orphan_to_gate(self):
        # Best-effort: an orphan ref does NOT crash the node (the gate flags it).
        from aido.nodes.citation_format import citation_format_node

        body = "Dangling [VERIFIABLE][^9].\n\n[^1]: [A](https://a).\n"
        assert citation_format_node({"merged_report": body}) == {}

    def test_node_wired_before_gate(self):
        # The format pass runs between verify_and_remediate and the enforcement gate.
        import aido.graphs_research as gr

        text = Path(gr.__file__).read_text(encoding="utf-8")
        assert 'graph.add_edge("verify_and_remediate", "citation_format")' in text
        assert 'graph.add_edge("citation_format", "citation_enforcement_gate")' in text


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
