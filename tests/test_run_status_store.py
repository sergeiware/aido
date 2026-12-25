"""Tests for the run_status consolidation store (TASK-0 T-03).

One aido.run_status row per run consolidates status/ + runs.json + latest.json +
pause/ + hot-config/. These round-trips run on the hermetic SQLite engine each test
gets (get_engine() runs Alembic init_schema, so aido.run_status exists) — SQLite is
deprecated (T-04), not forbidden for tests. Genuinely Postgres-only behavior is not
exercised here.
"""

from __future__ import annotations

import os

from aido import run_status_store as store


def test_register_then_list_and_latest():
    store.register("t-1", "research", "first query", started_at=1000.0)
    store.register("t-2", "review", "second query", started_at=2000.0)

    runs = store.list_runs()
    # newest-first (by started_at)
    assert [r["thread_id"] for r in runs[:2]] == ["t-2", "t-1"]
    assert runs[0]["graph_type"] == "review"
    assert runs[0]["query"] == "second query"
    assert "started_at_human" in runs[0]
    assert store.latest_run()["thread_id"] == "t-2"


def test_register_is_idempotent_upsert():
    store.register("dup", "research", "q1", started_at=1000.0)
    store.register("dup", "research", "q2", started_at=1000.0)
    matches = [r for r in store.list_runs() if r["thread_id"] == "dup"]
    assert len(matches) == 1
    assert matches[0]["query"] == "q2"  # updated, not duplicated


def test_write_status_roundtrips_detail_verbatim():
    detail = {
        "graph_type": "research",
        "thread_id": "rt-1",
        "pid": os.getpid(),
        "query": "hello",
        "started_at": 1234.5,
        "plan": ["a", "b"],
        "completed_nodes": [{"name": "a", "duration_s": 1.0, "status": "ok"}],
        "active_nodes": {},
    }
    store.write_status(detail)
    running = store.read_running()
    assert len(running) == 1
    # detail returned verbatim (zero epoch/ISO parity drift)
    assert running[0] == detail


def test_read_running_excludes_completed():
    store.register("done-1", "research", "q", started_at=1000.0)
    store.write_status(
        {"thread_id": "done-1", "graph_type": "research", "pid": os.getpid(), "started_at": 1000.0}
    )
    assert any(r["thread_id"] == "done-1" for r in store.read_running())

    store.mark_completed("done-1")
    assert not any(r["thread_id"] == "done-1" for r in store.read_running())
    # ...but the row is KEPT for `aido runs` history
    assert any(r["thread_id"] == "done-1" for r in store.list_runs())


def test_pause_lifecycle():
    store.register("p-1", "research", "q", started_at=1000.0)
    assert store.is_paused("p-1") is False
    store.set_paused("p-1", True)
    assert store.is_paused("p-1") is True
    assert store.paused_at("p-1") > 0
    store.set_paused("p-1", False)
    assert store.is_paused("p-1") is False


def test_hot_config_lifecycle():
    assert store.load_hot_config("hc-1") == {}
    store.write_hot_config("hc-1", {"synthesis_call_s": 1800})
    assert store.load_hot_config("hc-1") == {"synthesis_call_s": 1800}
    assert store.clear_hot_config("hc-1") is True
    assert store.load_hot_config("hc-1") == {}
    assert store.clear_hot_config("hc-1") is False


def test_run_metadata_roundtrips_on_existing_run_lifecycle_row():
    """Cumulative pause/resume timing is durable run state, not a sidecar file."""
    metadata = {
        "thread_id": "metadata-1",
        "sessions": [{"started_at": "2026-07-20T10:00:00", "wall_clock_s": 12.5}],
        "pause_count": 2,
        "total_wall_clock_s": 12.5,
    }
    store.write_run_metadata("metadata-1", metadata)
    assert store.load_run_metadata("metadata-1") == metadata


def test_find_and_mark_orphaned():
    store.write_status(
        {"thread_id": "orphan", "graph_type": "research", "pid": 99999999, "started_at": 1.0}
    )
    store.write_status(
        {"thread_id": "alive", "graph_type": "research", "pid": os.getpid(), "started_at": 2.0}
    )
    assert store.find_orphaned() == ["orphan"]
    assert store.mark_orphaned_failed(["orphan"]) == 1
    assert store.find_orphaned() == []
    # the alive run is still running
    assert any(r["thread_id"] == "alive" for r in store.read_running())
