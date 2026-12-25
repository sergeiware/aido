"""Tests for the RunTrace observability core (TASK-0 Phase 1 / T-1.3).

Reproduction-first behavioral tests against a real SQLite engine (the portable
backend; Postgres runs the same code path). Asserts the T-1.3 acceptance criteria:
typed observations with dotted_order + attributes are appended and queried as an
ordered subtree; run lifecycle + distilled summary; and the independent-integrity
invariant (a trace-append failure never raises into the loop).
"""

from __future__ import annotations

import sqlalchemy as sa

from aido.run_trace import OBSERVATION_KINDS, RunTrace, new_run_id


def _engine():
    # in-memory SQLite, shared across connections (StaticPool) so schema persists
    from sqlalchemy.pool import StaticPool

    return sa.create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )


def test_start_append_finish_run_lifecycle():
    rt = RunTrace(_engine())
    run_id = new_run_id()
    rt.start_run(run_id, "doc-audit", config={"depth": "quick"}, budget={"tokens": 1000})

    run = rt.get_run(run_id)
    assert run is not None
    assert run["contract_name"] == "doc-audit"
    assert run["status"] == "running"
    assert run["config"] == {"depth": "quick"}
    assert run["budget"] == {"tokens": 1000}
    assert run["finished_at"] is None

    rt.finish_run(run_id, "completed")
    run = rt.get_run(run_id)
    assert run["status"] == "completed"
    assert run["finished_at"] is not None


def test_append_typed_observation_with_attributes():
    rt = RunTrace(_engine())
    run_id = rt.start_run(new_run_id(), "doc-audit")
    order = rt.append(
        run_id,
        "verifier",
        "validate-doc",
        attributes={"gen_ai.system": "aido", "verdict": "pass", "tier": 1},
    )
    assert order is not None

    events = rt.get_events(run_id)
    assert len(events) == 1
    ev = events[0]
    assert ev.obs_type == "verifier"
    assert ev.name == "validate-doc"
    assert ev.attributes["verdict"] == "pass"
    assert ev.attributes["gen_ai.system"] == "aido"
    assert ev.dotted_order == order


def test_events_returned_in_dotted_order():
    rt = RunTrace(_engine())
    run_id = rt.start_run(new_run_id(), "research")
    for i in range(12):  # >9 so a naive string sort would misorder without zero-pad
        rt.append(run_id, "node", f"node-{i}")

    events = rt.get_events(run_id)
    assert len(events) == 12
    orders = [e.dotted_order for e in events]
    assert orders == sorted(orders), "events must come back in dotted_order sequence"
    # zero-padded so lexical order == numeric order past 9 events
    assert events[9].name == "node-9"
    assert events[10].name == "node-10"


def test_dotted_order_prefix_returns_ordered_subtree():
    rt = RunTrace(_engine())
    run_id = rt.start_run(new_run_id(), "research")
    # a parent with two children, plus an unrelated sibling
    rt.append(run_id, "node", "parent", dotted_order="0001")
    rt.append(run_id, "agent_call", "child-a", dotted_order="0001.0001")
    rt.append(run_id, "agent_call", "child-b", dotted_order="0001.0002")
    rt.append(run_id, "node", "sibling", dotted_order="0002")

    subtree = rt.get_events(run_id, prefix="0001")
    names = [e.name for e in subtree]
    assert names == ["parent", "child-a", "child-b"]
    assert "sibling" not in names


def test_distill_summarizes_verifier_and_autonomy_events():
    rt = RunTrace(_engine())
    run_id = rt.start_run(new_run_id(), "doc-audit")
    rt.append(run_id, "verifier", "v1", attributes={"verdict": "pass"})
    rt.append(run_id, "verifier", "v2", attributes={"verdict": "fail"})
    rt.append(run_id, "verifier", "v3", attributes={"verdict": "pass"})
    rt.append(run_id, "autonomy_decision", "route")
    rt.append(run_id, "escalation", "flag")

    summary = rt.distill(run_id)
    assert summary["verifier_pass_count"] == 2
    assert summary["verifier_fail_count"] == 1
    assert summary["autonomy_decision_count"] == 1
    assert summary["escalation_count"] == 1

    # persisted + idempotent
    persisted = rt.get_summary(run_id)
    assert persisted["verifier_pass_count"] == 2
    again = rt.distill(run_id)
    assert again["verifier_pass_count"] == 2


def test_finish_run_with_summary_writes_distilled_core():
    rt = RunTrace(_engine())
    run_id = rt.start_run(new_run_id(), "doc-audit")
    rt.finish_run(
        run_id,
        "completed",
        summary={"outcome": "clean", "verifier_pass_count": 5, "failure_taxonomy": {"none": 0}},
    )
    s = rt.get_summary(run_id)
    assert s["outcome"] == "clean"
    assert s["verifier_pass_count"] == 5
    assert s["failure_taxonomy"] == {"none": 0}


def test_append_is_best_effort_never_raises(caplog):
    """Independent-integrity invariant (T-1.3 failure path): a trace-append write
    failure must NOT raise into the loop — it is logged and swallowed."""
    rt = RunTrace(_engine())
    run_id = rt.start_run(new_run_id(), "doc-audit")

    # dispose the engine so the next append hits a dead connection
    rt._engine.dispose()

    class _BrokenEngine:
        dialect = rt._engine.dialect

        def begin(self):
            raise RuntimeError("simulated substrate outage")

        def connect(self):
            raise RuntimeError("simulated substrate outage")

    rt._engine = _BrokenEngine()  # type: ignore[assignment]
    # must not raise despite the broken engine
    result = rt.append(run_id, "node", "n", dotted_order="0001")
    assert result is None


def test_unknown_observation_kind_warns_but_appends(caplog):
    rt = RunTrace(_engine())
    run_id = rt.start_run(new_run_id(), "doc-audit")
    order = rt.append(run_id, "totally_new_kind", "x")
    # forward-compatible: unknown kind is a soft warning, still recorded
    assert order is not None
    assert rt.get_events(run_id)[0].obs_type == "totally_new_kind"
    assert "totally_new_kind" not in OBSERVATION_KINDS


def test_get_run_none_for_unknown():
    rt = RunTrace(_engine())
    assert rt.get_run("nope") is None
    assert rt.get_summary("nope") is None
    assert rt.get_events("nope") == []
