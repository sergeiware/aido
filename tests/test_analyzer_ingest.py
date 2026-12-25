"""TASK-0 Phase 1 T-1.1/T-1.2 — the analyzer_events ingestion contract.

Round-trips on hermetic SQLite (init_schema creates analyzer_events + loop_* in
the default schema): RunTrace observations normalize into analyzer_events, and the
divergence adapter emits/skips correctly.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import UTC, datetime
from importlib import import_module

import pytest
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from aido.analyzer import ingest
from aido.db_engine import init_schema
from aido.run_trace import RunTrace, new_run_id


def _engine():
    eng = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    init_schema(eng)
    return eng


class _WriteResult:
    def __init__(self, rowcount):
        self.rowcount = rowcount


class _Transaction:
    def __init__(self):
        self.calls = []

    def insert_rows(self, relation, rows):
        self.calls.append((relation, rows))
        return _WriteResult(len(rows))


def _patch_relational(monkeypatch):
    transaction = _Transaction()

    @contextmanager
    def fake_relational(handle):
        assert handle is analyzer_handle
        yield transaction

    analyzer_handle = object()
    relational_module = import_module("example_platform.substrate.relational")
    monkeypatch.setattr(relational_module, "relational", fake_relational)
    return analyzer_handle, transaction


class _Obs:
    """Minimal RunTrace-Observation stand-in for normalize_observation."""

    def __init__(self, run_id, dotted_order, obs_type, name, attributes=None, doc_id=None):
        self.run_id = run_id
        self.dotted_order = dotted_order
        self.obs_type = obs_type
        self.name = name
        self.attributes = attributes or {}
        self.doc_id = doc_id
        self.ts = datetime(2026, 7, 17, tzinfo=UTC)


def test_normalize_observation_shapes_a_runtrace_event():
    row = ingest.normalize_observation(_Obs("run-1", "0001", "node", "research"))
    assert row["source"] == "runtrace"
    assert row["run_id"] == "run-1"
    assert row["type"] == "node"
    assert row["event_id"] == "runtrace:run-1:0001"
    assert row["attributes"]["gen_ai.operation.name"] == "research"


def test_normalize_observation_missing_keys_raises():
    # T-1.1 failure path: no run_id and no doc_id → typed error, no null-keyed row.
    obs = _Obs(None, "0001", "node", "research")
    with pytest.raises(ingest.IngestError):
        ingest.normalize_observation(obs)


@pytest.mark.requires_platform_integration
def test_ingest_run_writes_one_event_per_observation(monkeypatch):
    engine = _engine()
    analyzer_handle, transaction = _patch_relational(monkeypatch)
    try:
        run_id = new_run_id()
        trace = RunTrace(engine, ensure=False)
        trace.start_run(run_id, "test-contract")
        trace.append(run_id, "node", "research")
        trace.append(run_id, "verifier", "tier1")
        n = ingest.ingest_run(engine, run_id, analyzer_handle=analyzer_handle)
        assert n == 2
        relation, rows = transaction.calls[0]
        assert relation == "analyzer_events"
        assert [row["source"] for row in rows] == ["runtrace", "runtrace"]
        assert [row["run_id"] for row in rows] == [run_id, run_id]
    finally:
        engine.dispose()


def test_divergence_event_emitted_for_diverged_row():
    ev = ingest.divergence_event(
        {
            "diverged": "yes",
            "doc_id": "D-9",
            "recommended": "(a)",
            "chosen": "(b)",
            "rationale": "cost",
        }
    )
    assert ev is not None
    assert ev["source"] == "divergence"
    assert ev["event_id"] == "divergence:D-9"
    assert ev["attributes"]["recommended"] == "(a)"
    assert ev["attributes"]["chosen"] == "(b)"


def test_divergence_event_skips_non_diverged():
    assert ingest.divergence_event({"diverged": "no", "doc_id": "D-1"}) is None


def test_divergence_event_skips_malformed():
    # T-1.2 failure path: Diverged=Yes but missing rationale → None (no malformed event).
    ev = ingest.divergence_event(
        {"diverged": "yes", "doc_id": "D-2", "recommended": "(a)", "chosen": "(b)"}
    )
    assert ev is None


def test_normalize_telemetry_usage_shapes_an_event():
    ts = datetime(2026, 7, 21, tzinfo=UTC)
    event = ingest.normalize_telemetry_event(
        "run_usage",
        {
            "thread_id": "thread-1",
            "model": "gemini-3.1-pro",
            "backend": "gemini-cli",
            "input_tokens": 120,
            "output_tokens": 40,
            "calls": 2,
            "errors": 1,
            "elapsed_s": 3.5,
            "cost_usd": 0.012,
            "ts": ts,
        },
    )
    assert event == {
        "event_id": "aido_telemetry:run_usage:thread-1:gemini-3.1-pro",
        "source": "aido_telemetry",
        "type": "gen_ai.usage",
        "run_id": "thread-1",
        "doc_id": None,
        "ts": ts,
        "attributes": {
            "gen_ai.operation.name": "usage",
            "gen_ai.request.model": "gemini-3.1-pro",
            "gen_ai.system": "gemini-cli",
            "gen_ai.usage.input_tokens": 120,
            "gen_ai.usage.output_tokens": 40,
            "gen_ai.usage.total_tokens": 160,
            "gen_ai.usage.calls": 2,
            "gen_ai.usage.errors": 1,
            "gen_ai.usage.elapsed_s": 3.5,
            "gen_ai.usage.cost_usd": 0.012,
        },
        "content_ref": None,
    }


def test_normalize_telemetry_skips_malformed(caplog):
    # Telemetry follows the divergence adapter failure path: warn and skip.
    event = ingest.normalize_telemetry_event("run_usage", {"thread_id": "thread-1"})
    assert event is None
    assert "run_usage telemetry row missing required identifier/timestamp" in caplog.text


@pytest.mark.requires_platform_integration
def test_load_telemetry_uses_declared_crud_relations(monkeypatch):
    from example_platform.substrate import relational_crud

    calls = []

    def fake_select_rows(handle, relation, **kwargs):
        calls.append((handle, relation, kwargs))
        return ()

    monkeypatch.setattr(relational_crud, "select_rows", fake_select_rows)
    aido_handle = object()
    aido_obs_handle = object()
    assert ingest.load_telemetry(aido_handle, aido_obs_handle) == []
    assert [(handle, relation) for handle, relation, _ in calls] == [
        (aido_handle, "run_status"),
        (aido_obs_handle, "run_usage"),
        (aido_obs_handle, "progress_events"),
        (aido_obs_handle, "cli_telemetry"),
    ]
    assert all(call[2]["limit"] == 1_000 for call in calls)


@pytest.mark.requires_platform_integration
def test_ingest_telemetry_writes_normalized_rows(monkeypatch):
    engine = _engine()
    analyzer_handle, transaction = _patch_relational(monkeypatch)
    ts = datetime(2026, 7, 21, tzinfo=UTC)
    monkeypatch.setattr(
        ingest,
        "load_telemetry",
        lambda *_args, **_kwargs: [
            (
                "progress_events",
                {
                    "id": 7,
                    "run_id": "thread-1",
                    "ts": ts,
                    "event_type": "node_completed",
                    "payload": {"node_name": "research"},
                },
            )
        ],
    )
    try:
        assert (
            ingest.ingest_telemetry(engine, object(), object(), analyzer_handle=analyzer_handle)
            == 1
        )
        assert transaction.calls == [
            (
                "analyzer_events",
                [
                    {
                        "event_id": "aido_telemetry:progress_events:7",
                        "source": "aido_telemetry",
                        "type": "node_completed",
                        "run_id": "thread-1",
                        "doc_id": None,
                        "ts": ts,
                        "attributes": {
                            "node_name": "research",
                            "gen_ai.operation.name": "research",
                            "gen_ai.usage.total_tokens": 0,
                        },
                        "content_ref": None,
                    }
                ],
            )
        ]
    finally:
        engine.dispose()


@pytest.mark.requires_platform_integration
def test_write_events_uses_declared_relational_insert(monkeypatch):
    engine = _engine()
    analyzer_handle, transaction = _patch_relational(monkeypatch)
    try:
        ev = ingest.divergence_event(
            {
                "diverged": "yes",
                "doc_id": "D-3",
                "recommended": "(a)",
                "chosen": "(b)",
                "rationale": "risk",
            }
        )
        assert ingest.write_events(engine, [ev], analyzer_handle=analyzer_handle) == 1
        assert transaction.calls == [
            (
                "analyzer_events",
                [
                    {
                        "event_id": "divergence:D-3",
                        "source": "divergence",
                        "type": "decision.divergence",
                        "run_id": None,
                        "doc_id": "D-3",
                        "ts": ev["ts"],
                        "attributes": {
                            "recommended": "(a)",
                            "chosen": "(b)",
                            "rationale": "risk",
                            "decision_type": "unclassified",
                        },
                        "content_ref": None,
                    }
                ],
            )
        ]
    finally:
        engine.dispose()


def test_write_events_empty_batch_returns_zero_without_registering_domain():
    engine = _engine()
    try:
        assert ingest.write_events(engine, []) == 0
    finally:
        engine.dispose()
