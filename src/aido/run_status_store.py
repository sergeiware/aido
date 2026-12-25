"""Postgres-backed run-lifecycle store (TASK-0 T-03 — run_status consolidation).

Consolidates FIVE ``~/.aido`` file stores into ONE ``aido.run_status`` row per
run thread:

- ``status/<thread>.json``     → the ``detail`` JSONB tail (the full ``ProgressTracker.to_dict()``)
- ``runs.json`` / ``latest.json`` → typed columns (``graph_type``/``query``/``pid``/``started_at``)
- ``pause/<thread>``           → the ``paused`` / ``paused_at`` columns
- ``hot-config/<thread>.json`` → the ``hot_config`` JSONB column

**detail-JSONB hybrid.** The live progress payload is stored verbatim in the
``detail`` JSONB column (the exact ``to_dict()`` dict, epoch timestamps and all),
so ``read_running()`` returns a byte-identical shape to the old status-file reader
— zero epoch/ISO parity drift. Typed hot columns are derived alongside for the
queryable fields (``aido status`` = ``WHERE status='running'`` + PID-alive; ``aido
runs``/``latest`` = ``ORDER BY started_at DESC``).

Writes are **best-effort** (mirrors the RunTrace / obs stores): a substrate outage
degrades an observability write to a warning and never crashes a run; reads degrade
to an empty/false result. SQL/programming errors still propagate (surface in tests).

Lifecycle: ``register`` (run start) → ``write_status`` (per progress tick, upsert)
→ ``mark_completed`` (run exit — the row is **kept**, never deleted, so ``aido runs``
can still list it). The exit status matches the run's ``run_completed`` progress
event: ``completed``, ``failed``, ``paused`` (``aido pause`` or a quota abort) or
``timed_out`` (the total run timeout). A paused or timed-out row is not ``running``,
so :func:`find_orphaned` never marks it failed; ``aido resume`` re-registers it as
``running`` through :func:`register`.
"""

from __future__ import annotations

import os
import time
from datetime import UTC, datetime

from sqlalchemy import select

from aido.db_engine import get_engine
from aido.store_backend import best_effort, store_table, utcnow


def _epoch_to_dt(epoch: float) -> datetime:
    return datetime.fromtimestamp(epoch, tz=UTC)


def _dt_to_epoch(value) -> float:
    """A DateTime column value → epoch seconds (parity with the old file stores)."""
    if value is None:
        return 0.0
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=UTC)
        return value.timestamp()
    return float(value)


def _upsert(conn, table, values: dict, update_cols: list[str]) -> None:
    """Dialect-aware ``INSERT ... ON CONFLICT (thread_id) DO UPDATE`` on ``table``."""
    dialect = conn.dialect.name
    if dialect == "postgresql":
        from sqlalchemy.dialects.postgresql import insert as _insert
    else:
        from sqlalchemy.dialects.sqlite import insert as _insert
    stmt = _insert(table).values(**values)
    stmt = stmt.on_conflict_do_update(
        index_elements=["thread_id"],
        set_={col: stmt.excluded[col] for col in update_cols},
    )
    conn.execute(stmt)


# --- lifecycle writes ---


def register(thread_id: str, graph_type: str, query: str, started_at: float) -> None:
    """Create/refresh the run row (``status='running'``) at run start.

    Parity with ``register_run`` (was ``runs.json`` + ``latest.json``): records the
    run in a registry that ``aido runs`` reads, newest-first. Idempotent upsert on
    ``thread_id`` — does not clobber a ``detail`` written by an earlier tick.
    """

    def _op() -> None:
        table = store_table("run_status")
        with get_engine().begin() as conn:
            _upsert(
                conn,
                table,
                {
                    "thread_id": thread_id,
                    "graph_type": graph_type,
                    "query": query[:200],
                    "pid": os.getpid(),
                    "status": "running",
                    "started_at": _epoch_to_dt(started_at),
                    "updated_at": utcnow(),
                    "detail": {},
                    "hot_config": {},
                },
                update_cols=["graph_type", "query", "pid", "status", "started_at", "updated_at"],
            )

    best_effort(_op, what="run_status.register")


def write_status(detail: dict) -> None:
    """Upsert the live progress payload for a run (``ProgressTracker._write_status``).

    Stores the full ``to_dict()`` in the ``detail`` JSONB tail (zero parity drift)
    and mirrors the queryable fields into typed columns.
    """

    def _op() -> None:
        table = store_table("run_status")
        thread_id = detail.get("thread_id")
        if not thread_id:
            return
        with get_engine().begin() as conn:
            _upsert(
                conn,
                table,
                {
                    "thread_id": thread_id,
                    "graph_type": detail.get("graph_type", ""),
                    "query": (detail.get("query") or "")[:200],
                    "pid": detail.get("pid"),
                    "status": "running",
                    "started_at": _epoch_to_dt(detail.get("started_at", time.time())),
                    "updated_at": utcnow(),
                    "detail": detail,
                    "hot_config": {},
                },
                update_cols=[
                    "graph_type",
                    "query",
                    "pid",
                    "status",
                    "started_at",
                    "updated_at",
                    "detail",
                ],
            )

    best_effort(_op, what="run_status.write_status")


def mark_completed(thread_id: str, status: str = "completed") -> None:
    """Mark a run finished on exit, row KEPT (never deleted).

    ``status`` is the run's final status, the same value as its ``run_completed``
    progress event: ``'completed'``; ``'failed'`` for a run that raised or ended with
    a ``halt_reason`` (the reason itself is in the ``detail`` payload); ``'paused'``
    for a run stopped by ``aido pause`` or a quota abort; ``'timed_out'`` for a run
    that exceeded its total timeout.
    """

    def _op() -> None:
        table = store_table("run_status")
        with get_engine().begin() as conn:
            conn.execute(
                table.update()
                .where(table.c.thread_id == thread_id)
                .values(status=status, ended_at=utcnow(), updated_at=utcnow())
            )

    best_effort(_op, what="run_status.mark_completed")


# --- reads ---


def read_running() -> list[dict]:
    """Live runs with a written progress payload, PID-alive, oldest-first.

    Parity with ``read_all_status`` (was the ``status/`` dir): returns the ``detail``
    dict verbatim (the old status-file shape). Rows registered but not yet ticked
    (empty ``detail``) are excluded here — the ``aido status`` "initializing" branch
    covers them via :func:`list_runs`.
    """
    from aido.cli_backends import _is_pid_alive

    def _op() -> list[dict]:
        table = store_table("run_status")
        with get_engine().connect() as conn:
            rows = conn.execute(
                select(table.c.detail, table.c.pid, table.c.started_at).where(
                    table.c.status == "running"
                )
            ).fetchall()
        results: list[dict] = []
        for detail, pid, _started in rows:
            if not detail:
                continue
            row_pid = detail.get("pid", pid)
            if row_pid is not None and not _is_pid_alive(row_pid):
                continue
            results.append(detail)
        return sorted(results, key=lambda r: r.get("started_at", 0))

    return best_effort(_op, what="run_status.read_running") or []


def list_runs(limit: int = 50) -> list[dict]:
    """Recent runs as registry entries, newest-first (parity with ``runs.json``).

    Reconstructs the old registry-entry shape (``thread_id``/``graph_type``/``query``/
    ``started_at`` epoch/``started_at_human``/``pid``) from the typed columns.
    """

    def _op() -> list[dict]:
        table = store_table("run_status")
        with get_engine().connect() as conn:
            rows = conn.execute(
                select(
                    table.c.thread_id,
                    table.c.graph_type,
                    table.c.query,
                    table.c.started_at,
                    table.c.pid,
                )
                .order_by(table.c.started_at.desc())
                .limit(limit)
            ).fetchall()
        entries: list[dict] = []
        for thread_id, graph_type, query, started_at, pid in rows:
            epoch = _dt_to_epoch(started_at)
            entries.append(
                {
                    "thread_id": thread_id,
                    "graph_type": graph_type,
                    "query": query or "",
                    "started_at": epoch,
                    "started_at_human": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(epoch)),
                    "pid": pid,
                }
            )
        return entries

    return best_effort(_op, what="run_status.list_runs") or []


def latest_run() -> dict | None:
    """The most recently started run (parity with ``latest.json``), or None."""
    runs = list_runs(limit=1)
    return runs[0] if runs else None


def find_orphaned() -> list[str]:
    """thread_ids of runs still marked ``running`` whose owning PID is dead.

    Parity with the former "orphaned status file" scan: a run whose
    process was SIGKILL'd leaves a ``status='running'`` row with a dead PID.
    """
    from aido.cli_backends import _is_pid_alive

    def _op() -> list[str]:
        table = store_table("run_status")
        with get_engine().connect() as conn:
            rows = conn.execute(
                select(table.c.thread_id, table.c.pid).where(table.c.status == "running")
            ).fetchall()
        return [tid for tid, pid in rows if pid is None or not _is_pid_alive(pid)]

    return best_effort(_op, what="run_status.find_orphaned") or []


def mark_orphaned_failed(thread_ids: list[str]) -> int:
    """Mark orphaned runs ``status='failed'`` (the row is kept for history). Returns count."""

    def _op() -> int:
        table = store_table("run_status")
        n = 0
        with get_engine().begin() as conn:
            for tid in thread_ids:
                conn.execute(
                    table.update()
                    .where(table.c.thread_id == tid)
                    .values(status="failed", ended_at=utcnow(), updated_at=utcnow())
                )
                n += 1
        return n

    return best_effort(_op, what="run_status.mark_orphaned_failed") or 0


# --- pause ---


def set_paused(thread_id: str, paused: bool) -> None:
    """Set/clear the pause flag for a run (parity with the ``pause/`` signal dir).

    Requesting a pause (``True``) upserts a row so the request is never lost even if
    it arrives before the run registers — mirroring the old unconditional signal-file
    write. Clearing (``False``) is an update-only no-op when no row exists.
    """
    now = utcnow()

    def _op() -> None:
        table = store_table("run_status")
        with get_engine().begin() as conn:
            if paused:
                _upsert(
                    conn,
                    table,
                    {
                        "thread_id": thread_id,
                        "graph_type": "",
                        "query": "",
                        "status": "running",
                        "started_at": now,
                        "updated_at": now,
                        "paused": True,
                        "paused_at": now,
                        "detail": {},
                        "hot_config": {},
                    },
                    update_cols=["paused", "paused_at", "updated_at"],
                )
            else:
                conn.execute(
                    table.update()
                    .where(table.c.thread_id == thread_id)
                    .values(paused=False, paused_at=None, updated_at=now)
                )

    best_effort(_op, what="run_status.set_paused")


def is_paused(thread_id: str) -> bool:
    """True if a pause has been requested for this run. Degrades to False on outage."""

    def _op() -> bool:
        table = store_table("run_status")
        with get_engine().connect() as conn:
            row = conn.execute(select(table.c.paused).where(table.c.thread_id == thread_id)).first()
        return bool(row and row[0])

    return best_effort(_op, what="run_status.is_paused") or False


def paused_at(thread_id: str) -> float:
    """Epoch seconds when the pause was requested (0.0 if not paused / no row).

    Replaces the former ``pause/`` signal-file mtime used to distinguish a fresh
    pause from a stale one left by a prior session.
    """

    def _op() -> float:
        table = store_table("run_status")
        with get_engine().connect() as conn:
            row = conn.execute(
                select(table.c.paused_at).where(table.c.thread_id == thread_id)
            ).first()
        return _dt_to_epoch(row[0]) if row and row[0] else 0.0

    return best_effort(_op, what="run_status.paused_at") or 0.0


# --- hot config ---


def load_hot_config(thread_id: str) -> dict:
    """Load the hot-config overrides for a run (empty dict if none)."""

    def _op() -> dict:
        table = store_table("run_status")
        with get_engine().connect() as conn:
            row = conn.execute(
                select(table.c.hot_config).where(table.c.thread_id == thread_id)
            ).first()
        return dict(row[0]) if row and row[0] else {}

    return best_effort(_op, what="run_status.load_hot_config") or {}


def write_hot_config(thread_id: str, overrides: dict) -> str:
    """Write hot-config overrides for a run. Returns a store-location identifier.

    Upserts a minimal row if the run has not registered yet (a hot-config can be
    written just before/around run start), so the override is never lost.
    """

    def _op() -> None:
        table = store_table("run_status")
        with get_engine().begin() as conn:
            _upsert(
                conn,
                table,
                {
                    "thread_id": thread_id,
                    "graph_type": "",
                    "query": "",
                    "status": "running",
                    "started_at": utcnow(),
                    "updated_at": utcnow(),
                    "detail": {},
                    "hot_config": overrides,
                },
                update_cols=["hot_config", "updated_at"],
            )

    best_effort(_op, what="run_status.write_hot_config")
    return f"aido.run_status[{thread_id}].hot_config"


def clear_hot_config(thread_id: str) -> bool:
    """Clear a run's hot-config. Returns True if it had a non-empty override."""

    def _op() -> bool:
        table = store_table("run_status")
        with get_engine().begin() as conn:
            row = conn.execute(
                select(table.c.hot_config).where(table.c.thread_id == thread_id)
            ).first()
            had = bool(row and row[0])
            if had:
                conn.execute(
                    table.update()
                    .where(table.c.thread_id == thread_id)
                    .values(hot_config={}, updated_at=utcnow())
                )
            return had

    return best_effort(_op, what="run_status.clear_hot_config") or False


# --- cumulative pause/resume timing ---


def load_run_metadata(thread_id: str) -> dict | None:
    """Load cumulative timing metadata, or ``None`` when no DB value exists.

    ``None`` is intentionally distinct from ``{}``: callers use it to retain the
    legacy file as a transition fallback until the checkpoint-native path has passed
    its live-Postgres corruption-repair test.
    """

    def _op() -> dict | None:
        table = store_table("run_status")
        with get_engine().connect() as conn:
            row = conn.execute(
                select(table.c.run_metadata).where(table.c.thread_id == thread_id)
            ).first()
        return dict(row[0]) if row and row[0] else None

    return best_effort(_op, what="run_status.load_run_metadata")


def write_run_metadata(thread_id: str, metadata: dict) -> None:
    """Upsert timing metadata into the existing run-status lifecycle row."""

    def _transactional_op() -> None:
        table = store_table("run_status")
        now = utcnow()
        with get_engine().begin() as conn:
            _upsert(
                conn,
                table,
                {
                    "thread_id": thread_id,
                    "graph_type": "",
                    "query": "",
                    "status": "running",
                    "started_at": now,
                    "updated_at": now,
                    "detail": {},
                    "hot_config": {},
                    "run_metadata": metadata,
                },
                update_cols=["run_metadata", "updated_at"],
            )

    best_effort(_transactional_op, what="run_status.write_run_metadata")
