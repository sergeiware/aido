"""TASK-0 Phase 2 T-2.1 — the tier-1 deterministic metrics pass.

Each metric emits a must-fix / advisory finding on a synthetic event log that
contains its signal, and emits NOTHING on an empty log (no zero-valued false
finding — design §"Noise control").
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

from sqlalchemy import create_engine, text
from sqlalchemy.pool import StaticPool

from aido.analyzer import deterministic as det
from aido.db_engine import init_schema


def _ev(source, type_, run_id=None, doc_id=None, **attrs):
    return {
        "event_id": f"{source}:{run_id or doc_id}:{type_}:{len(attrs)}",
        "source": source,
        "type": type_,
        "run_id": run_id,
        "doc_id": doc_id,
        "ts": None,
        "attributes": attrs,
    }


def _verifier_fail(run_id, node="checks", tier=1):
    return _ev(
        "runtrace",
        "verifier",
        run_id=run_id,
        **{
            "gen_ai.node.name": node,
            "gen_ai.verifier.outcome": "fail",
            "gen_ai.verifier.tier": tier,
        },
    )


def test_verifier_failure_cluster_fires_at_threshold():
    events = [_verifier_fail(f"r{i}") for i in range(3)]
    findings = det.verifier_failure_clusters(events, det.Tier1Config())
    assert len(findings) == 1
    f = findings[0]
    assert f.metric == "verifier_failure_cluster"
    assert f.severity == det.MUST_FIX
    assert f.evidence["count"] == 3
    assert f.tier == "deterministic" and f.confidence == 1.0


def test_verifier_failure_below_threshold_is_silent():
    events = [_verifier_fail("r1"), _verifier_fail("r2")]  # only 2 < min 3
    assert det.verifier_failure_clusters(events, det.Tier1Config()) == []


def test_escalation_hotspot():
    events = [
        _ev("runtrace", "escalation", run_id=f"r{i}", **{"gen_ai.node.name": "plan"})
        for i in range(3)
    ]
    findings = det.escalation_hotspots(events, det.Tier1Config())
    assert len(findings) == 1
    assert findings[0].severity == det.MUST_FIX
    assert findings[0].evidence["node"] == "plan"


def test_budget_waste_flags_over_ceiling():
    cfg = det.Tier1Config(budget_waste_tokens=1000)
    events = [
        _ev("runtrace", "agent_call", run_id="r1", **{"gen_ai.usage.total_tokens": 800}),
        _ev("runtrace", "agent_call", run_id="r1", **{"gen_ai.usage.total_tokens": 800}),
    ]
    findings = det.budget_waste(events, cfg)
    assert len(findings) == 1
    assert findings[0].evidence["total_tokens"] == 1600
    assert findings[0].severity == det.WORTH_CONSIDERING


def test_budget_waste_under_ceiling_silent():
    cfg = det.Tier1Config(budget_waste_tokens=1000)
    events = [_ev("runtrace", "agent_call", run_id="r1", **{"gen_ai.usage.total_tokens": 500})]
    assert det.budget_waste(events, cfg) == []


def test_retry_storm():
    events = [_ev("runtrace", "agent_call", run_id="r1", **{"gen_ai.retry.count": 3})]
    findings = det.retry_storms(events, det.Tier1Config())
    assert len(findings) == 1
    assert findings[0].evidence["retries"] == 3


def test_oracle_pin_mismatch_any_occurrence_is_must_fix():
    events = [
        _ev(
            "runtrace",
            "node",
            run_id="r1",
            oracle_pin_mismatch=True,
            **{"gen_ai.node.name": "verify"},
        )
    ]
    findings = det.oracle_pin_mismatches(events, det.Tier1Config())
    assert len(findings) == 1
    assert findings[0].severity == det.MUST_FIX


def test_divergence_counts_group_by_type():
    events = [
        _ev("divergence", "decision.divergence", doc_id="D-1", decision_type="model_routing"),
        _ev("divergence", "decision.divergence", doc_id="D-2", decision_type="model_routing"),
    ]
    findings = det.divergence_counts(events, det.Tier1Config())
    assert len(findings) == 1
    assert findings[0].evidence["decision_type"] == "model_routing"
    assert findings[0].evidence["count"] == 2


def test_run_tier1_empty_log_yields_nothing():
    assert det.run_tier1([]) == []


def test_run_tier1_aggregates_all_metrics():
    events = [_verifier_fail(f"r{i}") for i in range(3)] + [
        _ev("runtrace", "node", run_id="rx", oracle_pin_mismatch=True)
    ]
    metrics = {f.metric for f in det.run_tier1(events)}
    assert "verifier_failure_cluster" in metrics
    assert "oracle_pin_mismatch" in metrics


def test_load_events_round_trips_through_the_db():
    engine = create_engine(
        "sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    try:
        init_schema(engine)
        rows = [
            {
                "event_id": "runtrace:r1:0001",
                "source": "runtrace",
                "type": "verifier",
                "run_id": "r1",
                "doc_id": None,
                "ts": None,
                "attributes": {"gen_ai.verifier.outcome": "fail"},
            }
        ]
        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO analyzer_events "
                    "(event_id, source, type, run_id, doc_id, ts, attributes, content_ref) "
                    "VALUES (:event_id, :source, :type, :run_id, :doc_id, :ts, :attributes, "
                    ":content_ref)"
                ),
                {
                    **rows[0],
                    "ts": datetime.now(UTC),
                    "attributes": json.dumps(rows[0]["attributes"]),
                    "content_ref": None,
                },
            )
        loaded = det.load_events(engine, "r1")
        assert len(loaded) == 1
        # attributes came back as a dict (parsed from SQLite JSON text)
        assert loaded[0]["attributes"]["gen_ai.verifier.outcome"] == "fail"
    finally:
        engine.dispose()
