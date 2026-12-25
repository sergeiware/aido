"""TASK-0: backend-routed haiku provenance validation + honest degradation.

Reproduction-first. The bug: on a metered worker roberta NLI is absent and the legacy
haiku fallback hard-wires the direct Anthropic API (no key here), so every
provenance entry validated as UNVERIFIABLE — cascading into false
``[NO SOURCE — likely fabricated]`` tags on genuinely-sourced claims. These tests
prove the fixed behavior with a backend stub (no network):

- a working backend yields the TRUE verdict (SUPPORTED for an entailing quote),
- a failing backend records ``model=nli-unavailable`` honestly (NOT a haiku
  content verdict), never a silent UNVERIFIABLE-as-if-validated.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from aido.research import provenance_haiku
from aido.research.provenance_haiku import (
    HaikuClassifierUnavailable,
    make_haiku_classifier,
)
from aido.research.provenance_validate import (
    MODEL_HAIKU,
    MODEL_UNAVAILABLE,
    validate_entry,
)


def _resp(*, success=True, content="SUPPORTED", error=None):
    return SimpleNamespace(success=success, content=content, error=error)


class _Roberta:
    """Duck-typed classify_fn returning a fixed label/score."""

    def __init__(self, label="ERROR", score=0.0):
        self._label, self._score = label, score

    def __call__(self, _premise, _hypothesis):
        return SimpleNamespace(label=self._label, score=self._score)


class TestMakeHaikuClassifier:
    def test_supported_verdict_from_backend(self, monkeypatch):
        monkeypatch.setattr(
            "aido.nodes.common._retry_claude_call", lambda *a, **k: _resp(content="SUPPORTED")
        )
        fn = make_haiku_classifier(object(), ["haiku", "sonnet"])
        result = fn("transformers improve NLP", "We propose transformers ...")
        assert result.label == "LLM-HAIKU (SUPPORTED)"
        assert result.score == 0.0

    def test_out_of_set_word_normalises_to_unverifiable(self, monkeypatch):
        monkeypatch.setattr(
            "aido.nodes.common._retry_claude_call", lambda *a, **k: _resp(content="MAYBE")
        )
        fn = make_haiku_classifier(object(), ["haiku"])
        assert fn("claim", "abstract").label == "LLM-HAIKU (UNVERIFIABLE)"

    def test_empty_inputs_short_circuit_without_backend_call(self, monkeypatch):
        called = {"n": 0}

        def _boom(*a, **k):
            called["n"] += 1
            raise AssertionError("backend should not be called for empty inputs")

        monkeypatch.setattr("aido.nodes.common._retry_claude_call", _boom)
        fn = make_haiku_classifier(object(), ["haiku"])
        assert fn("", "abstract").label == "LLM-HAIKU (UNVERIFIABLE)"
        assert fn("claim", "").label == "LLM-HAIKU (UNVERIFIABLE)"
        assert called["n"] == 0

    def test_backend_failure_raises_not_silent_unverifiable(self, monkeypatch):
        monkeypatch.setattr(
            "aido.nodes.common._retry_claude_call",
            lambda *a, **k: _resp(success=False, content="", error="model_access_denied"),
        )
        fn = make_haiku_classifier(object(), ["haiku"])
        with pytest.raises(HaikuClassifierUnavailable):
            fn("claim", "abstract")

    def test_empty_content_with_success_also_raises(self, monkeypatch):
        # success=True but no usable content is still a technical non-result.
        monkeypatch.setattr(
            "aido.nodes.common._retry_claude_call", lambda *a, **k: _resp(content="   ")
        )
        fn = make_haiku_classifier(object(), ["haiku"])
        with pytest.raises(HaikuClassifierUnavailable):
            fn("claim", "abstract")

    def test_module_does_not_import_direct_anthropic_or_dated_id(self):
        # The fix routes through aido's backend, never the direct SDK. Check the
        # module namespace (not the docstring, which describes the old bug).
        assert not hasattr(provenance_haiku, "anthropic")
        # The 403-ing dated snapshot must not be hard-coded anywhere in real code.
        import ast
        import inspect

        tree = ast.parse(inspect.getsource(provenance_haiku))
        literals = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)]
        assert not any(isinstance(s, str) and "claude-haiku-4-5-20251001" in s for s in literals)
        imported = [
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        ]
        assert "anthropic" not in imported


class TestValidateEntryDegradation:
    def _entry(self):
        return {"claim": "X improves Y", "verbatim_quote": "X improves Y by 10%"}

    def test_roberta_error_then_working_haiku_yields_true_verdict(self):
        # The TASK-0 scenario at the unit level: roberta ERROR -> haiku SUPPORTED.
        def haiku_fn(_c, _q):
            return SimpleNamespace(label="LLM-HAIKU (SUPPORTED)", score=0.0)

        out = validate_entry(self._entry(), classify_fn=_Roberta("ERROR"), haiku_fn=haiku_fn)
        assert out["verdict"] == "SUPPORTED"
        assert out["model"] == MODEL_HAIKU

    def test_raising_haiku_fn_records_nli_unavailable_not_haiku(self):
        def _raise(_c, _q):
            raise HaikuClassifierUnavailable("model_access_denied")

        out = validate_entry(self._entry(), classify_fn=_Roberta("ERROR"), haiku_fn=_raise)
        assert out["verdict"] == "UNVERIFIABLE"
        # The crux: honest "could not validate", NOT a haiku content judgment.
        assert out["model"] == MODEL_UNAVAILABLE
        assert out["model"] != MODEL_HAIKU

    def test_entailing_quote_via_roberta_still_supported(self):
        # Parity: when roberta IS available, its verdict path is unchanged.
        out = validate_entry(
            self._entry(),
            classify_fn=_Roberta("ENTAILMENT", 0.95),
            haiku_fn=None,
        )
        assert out["verdict"] == "SUPPORTED"


class TestNodeWiring:
    """End-to-end provenance_validation_node over a small ledger (backend stubbed)."""

    def _state(self, n=3):
        ledger = [
            {
                "claim": f"claim {i} holds",
                "verbatim_quote": f"claim {i} holds as shown",
                "source_url": f"https://example.com/{i}",
                "claim_hash": f"h{i}",
            }
            for i in range(n)
        ]
        return {"provenance_ledger": ledger, "research_config": {}}

    def _patch_common(self, monkeypatch):
        # Force roberta-unavailable so the node uses the backend haiku path, and
        # avoid constructing a real backend.
        monkeypatch.setattr("aido.nodes.provenance._load_nli", lambda: (None, None))
        monkeypatch.setattr("aido.nodes.provenance.make_backend", lambda _cfg: object())

    def test_repro_fixed_all_supported(self, monkeypatch):
        from aido.nodes import provenance as node_mod

        self._patch_common(monkeypatch)
        monkeypatch.setattr(
            "aido.nodes.common._retry_claude_call",
            lambda *a, **k: _resp(content="SUPPORTED"),
        )
        out = node_mod.provenance_validation_node(self._state(3))
        verdicts = {e["verdict"] for e in out["provenance_ledger"]}
        assert verdicts == {"SUPPORTED"}  # was {"UNVERIFIABLE"} before the fix
        assert all(e["model"] == MODEL_HAIKU for e in out["provenance_ledger"])

    def test_repro_degraded_is_honest(self, monkeypatch):
        from aido.nodes import provenance as node_mod

        self._patch_common(monkeypatch)
        monkeypatch.setattr(
            "aido.nodes.common._retry_claude_call",
            lambda *a, **k: _resp(success=False, content="", error="model_access_denied"),
        )
        out = node_mod.provenance_validation_node(self._state(3))
        entries = out["provenance_ledger"]
        assert {e["verdict"] for e in entries} == {"UNVERIFIABLE"}
        # Honest marker — NOT claude-haiku-4-5 (would falsely claim haiku judged it).
        assert all(e["model"] == MODEL_UNAVAILABLE for e in entries)


class TestScriptHaikuNoSilentSwallow:
    """The standalone CLI script (aido.citation_validator.nli) — T-03."""

    def test_exception_returns_error_label_and_logs(self, capsys):
        from unittest.mock import patch

        from aido.citation_validator import nli

        with patch("anthropic.Anthropic") as cls:
            cls.return_value.messages.create.side_effect = Exception("api error")
            result = nli.haiku_classify("claim", "abstract")
        assert result.label == "LLM-HAIKU (ERROR)"
        assert result.label != "LLM-HAIKU (UNVERIFIABLE)"
        assert "haiku_classify failed" in capsys.readouterr().err

    def test_empty_input_parity_preserved(self):
        from aido.citation_validator import nli

        assert nli.haiku_classify("", "abstract").label == "LLM-HAIKU (UNVERIFIABLE)"
