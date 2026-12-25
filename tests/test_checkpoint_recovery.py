"""Checkpoint-native replay, skip, and corruption-repair regression coverage.

The in-memory tests exercise LangGraph's public history/update semantics.  The
Postgres test is intentionally opt-in: it uses the real PostgresSaver tables and
corrupts a checkpoint row, so it must never silently fall back to SQLite or mocks.
"""

from __future__ import annotations

import os
import uuid

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from aido.checkpoint_recovery import find_recovery_point, list_recovery_points


class _State(TypedDict, total=False):
    count: int
    second_ran: bool


def _graph(checkpointer):
    def first(state: _State):
        return {"count": state.get("count", 0) + 1}

    def second(_state: _State):
        return {"second_ran": True}

    builder = StateGraph(_State)
    builder.add_node("first", first)
    builder.add_node("second", second)
    builder.add_edge(START, "first")
    builder.add_edge("first", "second")
    builder.add_edge("second", END)
    return builder.compile(checkpointer=checkpointer)


def test_checkpoint_history_replays_and_skips_from_durable_parent_state():
    """Replay and skip use parent/child checkpoints, not snapshot files."""
    graph = _graph(MemorySaver())
    config = {"configurable": {"thread_id": f"checkpoint-{uuid.uuid4().hex}"}}
    graph.invoke({"count": 0}, config)

    point = find_recovery_point(graph, config, "first")
    assert point is not None
    assert point.state == {"count": 1}
    assert list_recovery_points(graph, config)[0].node_name == "second"

    # Replay from the checkpoint immediately before first: first executes again.
    replayed = graph.invoke(None, point.parent_config)
    assert replayed == {"count": 1, "second_ran": True}

    # Skip recreates first's saved output from the same predecessor, then only second runs.
    graph.update_state(point.parent_config, values=point.state, as_node="first")
    skipped = graph.invoke(None, config)
    assert skipped == {"count": 1, "second_ran": True}


# Captured at collection time, BEFORE the autouse `_aido_db_env_isolation` fixture
# (conftest.py) strips AIDO_DB_DSN / AIDO_PLATFORM_DATABASE_URL and points AIDO_TEST_DB_URL
# at a hermetic per-test SQLite file. Without this, `resolve_app_url()` inside the
# test body always resolves the stripped/hermetic value -- the test could never pass
# in ANY environment, including a correctly-configured live substrate, because the
# isolation fixture runs before every test function unconditionally.
#
# `resolve_app_url()` (src/aido/db_engine.py) checks AIDO_DB_DSN first, then
# AIDO_PLATFORM_DATABASE_URL, then AIDO_TEST_DB_URL -- on the real deployment only
# AIDO_PLATFORM_DATABASE_URL is set (an explicit AIDO_DB_DSN override is the exception,
# not the norm), so both must be captured and restored, not just the override var.
_LIVE_DSN_AT_COLLECTION = os.environ.get("AIDO_DB_DSN", "")
_LIVE_SUBSTRATE_URL_AT_COLLECTION = os.environ.get("AIDO_PLATFORM_DATABASE_URL", "")


@pytest.mark.integration
def test_postgres_restore_repairs_a_deliberately_corrupt_latest_checkpoint(monkeypatch):
    """A real PostgresSaver can recover from history after newest-row corruption.

    Set ``AIDO_LIVE_POSTGRES_TESTS=1`` only with the live substrate configured.
    The test uses a unique thread and deletes only that thread's rows on teardown.
    """
    if os.environ.get("AIDO_LIVE_POSTGRES_TESTS") != "1":
        pytest.skip("set AIDO_LIVE_POSTGRES_TESTS=1 to run destructive live Postgres coverage")

    from aido.db_engine import resolve_app_url

    if _LIVE_DSN_AT_COLLECTION:
        monkeypatch.setenv("AIDO_DB_DSN", _LIVE_DSN_AT_COLLECTION)
    if _LIVE_SUBSTRATE_URL_AT_COLLECTION:
        monkeypatch.setenv("AIDO_PLATFORM_DATABASE_URL", _LIVE_SUBSTRATE_URL_AT_COLLECTION)
    dsn = resolve_app_url()
    if not dsn.startswith("postgresql"):
        pytest.skip("a Postgres AIDO_DB_DSN is required")
    dsn = dsn.replace("postgresql+psycopg://", "postgresql://").replace(
        "postgresql+psycopg2://", "postgresql://"
    )

    import psycopg
    from langgraph.checkpoint.postgres import PostgresSaver
    from psycopg.rows import dict_row

    thread_id = f"aido-241-restore-{uuid.uuid4().hex}"
    config = {"configurable": {"thread_id": thread_id}}
    try:
        conn = psycopg.connect(
            dsn,
            autocommit=True,
            prepare_threshold=0,
            row_factory=dict_row,
            options="-c search_path=aido_checkpoints",
        )
    except psycopg.OperationalError:
        pytest.skip("live Postgres is unreachable in this environment")
    try:
        graph = _graph(PostgresSaver(conn))
        graph.invoke({"count": 0}, config)

        # Deliberately make only the newest payload undecodable.  Parent links and
        # older versions remain in the saver, which is exactly the failure mode
        # ``--restore`` must repair without a separate snapshot file.
        conn.execute(
            "UPDATE checkpoints SET checkpoint = '{}'::jsonb "
            "WHERE thread_id = %s AND checkpoint_id = ("
            "SELECT MAX(checkpoint_id) FROM checkpoints WHERE thread_id = %s)",
            (thread_id, thread_id),
        )
        with pytest.raises(Exception):
            graph.get_state(config)

        point = find_recovery_point(graph, config, "first")
        assert point is not None
        graph.update_state(point.parent_config, values=point.state, as_node="first")

        repaired = graph.get_state(config)
        assert repaired.values["count"] == 1
        assert repaired.next == ("second",)
        assert graph.invoke(None, config) == {"count": 1, "second_ran": True}
    finally:
        conn.execute("DELETE FROM checkpoint_writes WHERE thread_id = %s", (thread_id,))
        conn.execute("DELETE FROM checkpoint_blobs WHERE thread_id = %s", (thread_id,))
        conn.execute("DELETE FROM checkpoints WHERE thread_id = %s", (thread_id,))
        conn.close()
