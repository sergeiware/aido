"""TASK-0 Phase 3 T-3.1 — the generative pass self-check + severity cap.

The exit-gate proof: an injected-fake analyst shows (1) a finding citing evidence
NOT in the trace is dropped as non-re-derivable, and (2) an un-corroborated finding
is capped at advisory regardless of the model's stated confidence/severity, while a
tier-1-corroborated finding keeps its stated severity.
"""

from __future__ import annotations

from aido.analyzer import generative as gen
from aido.analyzer.deterministic import ADVISORY, Finding


def _events(*run_ids):
    return [
        {"event_id": f"e{i}", "source": "runtrace", "type": "node", "run_id": rid}
        for i, rid in enumerate(run_ids)
    ]


def _cand(desc, severity="must_fix", conf=0.9, event_ids=(), run_ids=()):
    return gen.Candidate(
        description=desc,
        stated_severity=severity,
        stated_confidence=conf,
        evidence_event_ids=event_ids,
        evidence_run_ids=run_ids,
    )


def test_non_rederivable_finding_is_dropped():
    events = _events("r1", "r2")

    # cites a run_id that isn't in the trace → hallucination → dropped
    def analyst(evs):
        return [_cand("phantom issue", run_ids=("r-ghost",))]

    assert gen.run_tier2(events, analyst) == []


def test_finding_with_no_evidence_is_dropped():
    events = _events("r1")

    def analyst(evs):
        return [_cand("vibe-based critique")]  # no evidence

    assert gen.run_tier2(events, analyst) == []


def test_uncorroborated_finding_is_advisory_capped():
    events = _events("r1")

    # real evidence (r1 is in the trace) but NO tier-1 finding corroborates it
    def analyst(evs):
        return [_cand("maybe-real issue", severity="must_fix", run_ids=("r1",))]

    out = gen.run_tier2(events, analyst, tier1_findings=[])
    assert len(out) == 1
    assert out[0].severity == ADVISORY  # capped despite stated must_fix
    assert out[0].corroborated is False
    assert out[0].evidence["stated_severity"] == "must_fix"  # preserved for audit


def test_corroborated_finding_keeps_stated_severity():
    events = _events("r1")
    tier1 = [
        Finding(
            metric="verifier_failure_cluster",
            severity="must_fix",
            title="t",
            fingerprint="fp",
            evidence={"run_ids": ["r1"]},
        )
    ]

    def analyst(evs):
        return [_cand("corroborated issue", severity="must_fix", run_ids=("r1",))]

    out = gen.run_tier2(events, analyst, tier1_findings=tier1)
    assert len(out) == 1
    assert out[0].severity == "must_fix"
    assert out[0].corroborated is True
    assert out[0].tier == "generative"


def test_is_rederivable_checks_event_ids():
    events = [{"event_id": "e1", "run_id": "r1"}]
    assert gen.is_rederivable(_cand("x", event_ids=("e1",)), events) is True
    assert gen.is_rederivable(_cand("x", event_ids=("e-nope",)), events) is False


def test_run_tier2_empty_analyst_yields_nothing():
    assert gen.run_tier2(_events("r1"), lambda evs: []) == []
