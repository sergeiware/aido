"""Tests for the progress event module (observability Layer 1).

The dataclass/serialization tests are storage-agnostic. The storage round-trips run
on the hermetic SQLite engine each test gets (``get_engine()`` runs Alembic
``init_schema`` on SQLite, so ``aido_obs.progress_events`` exists) — SQLite is being
deprecated (TASK-0 T-04), not forbidden for tests, so a round-trip that behaves
identically on both dialects SHOULD run here for real coverage rather than skip.
Genuinely Postgres-only behavior (SKIP LOCKED, BRIN, JSONB ops) is what stays gated.
"""

from __future__ import annotations

import uuid

import pytest


@pytest.fixture
def unique_run_id() -> str:
    """A unique run id per test so round-trips don't collide."""
    return f"test-{uuid.uuid4().hex[:12]}"


from aido.progress import (
    ProgressEvent,
    get_active_run,
    read_progress,
    write_event,
)

# --- ProgressEvent dataclass (storage-agnostic — always run) ---


def test_event_has_required_fields():
    e = ProgressEvent(run_id="abc", graph_type="research", event_type="run_started")
    assert e.run_id == "abc"
    assert e.graph_type == "research"
    assert e.event_type == "run_started"


def test_event_optional_fields_default_to_none():
    e = ProgressEvent(run_id="abc", graph_type="research", event_type="run_started")
    assert e.node_name is None
    assert e.node_duration_s is None
    assert e.input_tokens is None
    assert e.error is None
    assert e.triage_score is None


def test_event_to_dict_excludes_none_fields():
    e = ProgressEvent(run_id="abc", graph_type="research", event_type="run_started")
    d = e.to_dict()
    assert "node_name" not in d
    assert "run_id" in d
    assert "event_type" in d


def test_event_to_dict_serializes_dict_metadata():
    """`metadata` is `dict | None`, and to_dict must not hash the value.

    Regression guard: rewriting the emptiness check as `val not in {"", 0.0}`
    (a set-membership test) hashes the left operand and raises
    `TypeError: unhashable type: 'dict'` for any event carrying metadata.
    """
    e = ProgressEvent(
        run_id="abc",
        graph_type="research",
        event_type="node_completed",
        metadata={"model": "opus", "attempt": 2},
    )

    d = e.to_dict()

    assert d["metadata"] == {"model": "opus", "attempt": 2}


def test_event_to_dict_includes_set_fields():
    e = ProgressEvent(
        run_id="abc",
        graph_type="research",
        event_type="node_completed",
        node_name="gemini_research",
        node_duration_s=45.2,
        input_tokens=1234,
    )
    d = e.to_dict()
    assert d["node_name"] == "gemini_research"
    assert d["node_duration_s"] == 45.2
    assert d["input_tokens"] == 1234


# --- storage round-trip (runs on the hermetic SQLite engine) ---


def test_write_then_read_roundtrips(unique_run_id):
    for etype in ("run_started", "node_completed", "run_completed"):
        write_event(ProgressEvent(run_id=unique_run_id, graph_type="research", event_type=etype))
    events = read_progress(unique_run_id)
    assert [e["event_type"] for e in events] == ["run_started", "node_completed", "run_completed"]
    assert events[0]["run_id"] == unique_run_id


def test_read_missing_run_returns_empty():
    assert read_progress("does-not-exist-xyz") == []


def test_get_active_run_returns_running(unique_run_id):
    write_event(
        ProgressEvent(run_id=unique_run_id, graph_type="research", event_type="run_started")
    )
    assert get_active_run() == unique_run_id


def test_get_active_run_ignores_completed(unique_run_id):
    write_event(
        ProgressEvent(run_id=unique_run_id, graph_type="research", event_type="run_started")
    )
    write_event(
        ProgressEvent(run_id=unique_run_id, graph_type="research", event_type="run_completed")
    )
    assert get_active_run() != unique_run_id
