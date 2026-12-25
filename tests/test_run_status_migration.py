"""Migration 0019: run_status.status accepts the paused and timed_out end states.

Runs the real Alembic chain on a throwaway SQLite database: upgrade to head, write
the two new statuses, downgrade to 0018 and check the narrower constraint is back.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from sqlalchemy.exc import IntegrityError

import aido.db_engine as db_engine


def _alembic(engine, verb: str, revision: str) -> None:
    cfg = Config()
    cfg.set_main_option(
        "script_location", os.path.join(os.path.dirname(db_engine.__file__), "migrations")
    )
    with engine.begin() as conn:
        cfg.attributes["connection"] = conn
        getattr(command, verb)(cfg, revision)


def _insert(engine, thread_id: str, status: str) -> None:
    now = datetime.now(UTC).isoformat()
    with engine.begin() as conn:
        conn.execute(
            sa.text(
                "INSERT INTO run_status (thread_id, graph_type, status, started_at) "
                "VALUES (:t, 'go', :s, :now)"
            ),
            {"t": thread_id, "s": status, "now": now},
        )


def _statuses(engine) -> dict[str, str]:
    with engine.connect() as conn:
        rows = conn.execute(sa.text("SELECT thread_id, status FROM run_status")).fetchall()
    return dict(rows)


@pytest.fixture
def engine(tmp_path):
    eng = sa.create_engine(f"sqlite:///{tmp_path / 'migration.db'}")
    yield eng
    eng.dispose()


def test_head_schema_when_a_run_ends_paused_or_timed_out_then_the_row_stores_it(engine):
    _alembic(engine, "upgrade", "head")

    _insert(engine, "p", "paused")
    _insert(engine, "t", "timed_out")

    assert _statuses(engine) == {"p": "paused", "t": "timed_out"}


def test_head_schema_when_an_unknown_status_is_written_then_the_constraint_rejects_it(engine):
    _alembic(engine, "upgrade", "head")

    with pytest.raises(IntegrityError):
        _insert(engine, "x", "halted")


def test_downgrade_to_0018_when_rows_ended_paused_or_timed_out_then_they_read_completed(engine):
    _alembic(engine, "upgrade", "head")
    _insert(engine, "p", "paused")
    _insert(engine, "t", "timed_out")
    _insert(engine, "f", "failed")

    _alembic(engine, "downgrade", "0018")

    assert _statuses(engine) == {"p": "completed", "t": "completed", "f": "failed"}
    with pytest.raises(IntegrityError):
        _insert(engine, "p2", "paused")
