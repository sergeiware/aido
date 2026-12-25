"""TASK-0 Phases 2+3 — the two-tier sweep orchestrator.

Tier-1 runs and its findings corroborate tier-2, so a generative finding on a run
that tier-1 also flagged keeps its severity, while one on an unflagged run is
advisory-capped — proving tier-1 output actually reaches tier-2 through the sweep.
"""

from __future__ import annotations

from aido.analyzer import generative as gen
from aido.analyzer.deterministic import ADVISORY, MUST_FIX
from aido.analyzer.sweep import run_sweep


def _verifier_fail(run_id, node="checks"):
    return {
        "event_id": f"v:{run_id}",
        "source": "runtrace",
        "type": "verifier",
        "run_id": run_id,
        "attributes": {
            "gen_ai.node.name": node,
            "gen_ai.verifier.outcome": "fail",
            "gen_ai.verifier.tier": 1,
        },
    }


def test_sweep_deterministic_only_without_analyst():
    events = [_verifier_fail(f"r{i}") for i in range(3)]
    findings = run_sweep(events)
    assert {f.tier for f in findings} == {"deterministic"}
    assert any(f.metric == "verifier_failure_cluster" for f in findings)


def test_sweep_empty_log_yields_nothing():
    assert run_sweep([]) == []
    assert run_sweep([], analyst=lambda evs: [gen.Candidate("x", MUST_FIX, 0.9)]) == []


def test_sweep_feeds_tier1_corroboration_to_tier2():
    # 3 verifier failures on r0/r1/r2 → a tier-1 cluster covering those runs.
    events = [_verifier_fail(f"r{i}") for i in range(3)]
    # add an event for an un-flagged run so its evidence is re-derivable but uncorroborated
    events.append({"event_id": "n:r9", "source": "runtrace", "type": "node", "run_id": "r9"})

    def analyst(evs):
        return [
            gen.Candidate("corroborated", MUST_FIX, 0.9, evidence_run_ids=("r0",)),
            gen.Candidate("uncorroborated", MUST_FIX, 0.9, evidence_run_ids=("r9",)),
        ]

    out = run_sweep(events, analyst=analyst)
    gens = {f.title: f for f in out if f.tier == "generative"}
    assert gens["corroborated"].severity == MUST_FIX  # tier-1 covered r0
    assert gens["uncorroborated"].severity == ADVISORY  # r9 had no tier-1 finding
