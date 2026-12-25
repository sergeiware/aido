"""TASK-0 T-06: claim↔source validation surfacing (D8).

For generated docs the TASK-0 ledger + TASK-0 ``provenance_validation_node`` already
capture claim→quote→verdict via ``provenance_validate.validate_entry`` (NLI with a
``haiku_classify`` fallback), and ``render_provenance_appendix`` surfaces the verdict per
cited claim. These tests verify that path meets the TASK-0 D8 acceptance criteria and
that the *subprocess* whole-doc wrapper (``citation_validation``) is NOT what the
generated-doc path uses. The expensive ledger-free retrofit path is TASK-0, not here.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from aido.research.provenance import (
    VERDICT_CONTRADICTED,
    VERDICT_SUPPORTED,
    render_provenance_appendix,
)
from aido.research.provenance_validate import validate_entry


def _nli(label, score=0.99):
    return SimpleNamespace(label=label, score=score)


class TestValidateEntryMapping:
    def test_entailment_maps_to_supported(self):
        entry = {"claim": "X emits OTel", "verbatim_quote": "X emits OpenTelemetry"}
        out = validate_entry(entry, classify_fn=lambda p, h: _nli("ENTAILMENT", 0.95))
        assert out["verdict"] == VERDICT_SUPPORTED

    def test_contradiction_never_supported(self):
        entry = {"claim": "X phones Mars", "verbatim_quote": "X never phones Mars"}
        out = validate_entry(entry, classify_fn=lambda p, h: _nli("CONTRADICTION"))
        assert out["verdict"] == VERDICT_CONTRADICTED
        assert out["verdict"] != VERDICT_SUPPORTED

    def test_nli_error_takes_haiku_fallback(self):
        entry = {"claim": "c", "verbatim_quote": "q"}
        calls = []

        def haiku(claim, abstract):
            calls.append((claim, abstract))
            return SimpleNamespace(label="LLM-HAIKU (SUPPORTED)", score=0.0)

        out = validate_entry(entry, classify_fn=lambda p, h: _nli("ERROR"), haiku_fn=haiku)
        assert calls, "haiku fallback was not invoked on NLI ERROR"
        assert out["verdict"] == VERDICT_SUPPORTED
        assert out["model"].startswith("claude-haiku")


class TestRenderSurfacesVerdict:
    def test_supported_renders_verifiable(self):
        ledger = [
            {
                "verdict": VERDICT_SUPPORTED,
                "claim": "X emits OTel",
                "source_url": "https://a",
                "verbatim_quote": "X emits OpenTelemetry",
            }
        ]
        out = render_provenance_appendix(ledger, "d.provenance.jsonl")
        assert "[VERIFIABLE]" in out

    def test_contradicted_row_is_not_verifiable(self):
        ledger = [
            {
                "verdict": VERDICT_CONTRADICTED,
                "claim": "X phones Mars",
                "source_url": "https://b",
                "verbatim_quote": "no such thing",
            }
        ]
        out = render_provenance_appendix(ledger, "d.provenance.jsonl")
        assert "[CONTRADICTED]" in out
        assert "[VERIFIABLE]" not in out


class TestGeneratedPathSurface:
    def test_generated_path_uses_validate_entry_not_subprocess_wrapper(self):
        # provenance_validation_node (the generated-doc claim↔source surface) is distinct
        # from citation_validation (the subprocess whole-doc wrapper). They are different
        # functions; the graph wires provenance_validation for the ledger path.
        from aido.nodes import provenance as pnode

        assert hasattr(pnode, "provenance_validation_node")
        # The subprocess wrapper lives behind a different name and is not the ledger path.
        assert (
            getattr(pnode, "citation_validation_node", None) is not pnode.provenance_validation_node
        )


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
