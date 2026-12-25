"""Research run queue — Postgres-backed FIFO with SKIP LOCKED claiming.

TASK-0 T-03: the queue moves from per-run YAML files under ``~/.aido/queue/{pending,
active,completed}`` into the ``aido.queue_items`` table. Each item is one row (``run_id``
= the sequential run number, ``status`` = pending|active|completed, ``spec`` JSONB = the
full run spec). Multi-worker ``start`` claims items with ``SELECT … FOR UPDATE SKIP
LOCKED`` (Postgres) so no two workers ever claim the same run — the concurrency win the
file layout could not give. Writes are best-effort.

Note: the CHECK constraint allows pending|active|completed (terminal), so a *failed* run
is stored with row ``status='completed'`` (terminal) while its ``spec['status']`` records
the actual ``failed`` outcome — matching the old ``completed/`` dir that held both.
"""

from __future__ import annotations

import os
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

import structlog
from sqlalchemy import delete, func, select, update

from aido.db_engine import get_engine
from aido.store_backend import best_effort, store_table, utcnow

log = structlog.get_logger("aido.queue")

# Legacy on-disk location — retained for the one-shot file→Postgres backfill (T-05).
QUEUE_DIR = Path(os.environ.get("AIDO_QUEUE_DIR", Path.home() / ".aido" / "queue"))


def _slugify(text: str, max_len: int = 40) -> str:
    slug = text.lower().replace(" ", "-")
    slug = "".join(c for c in slug if c.isalnum() or c == "-")
    return slug[:max_len].rstrip("-")


def _next_id() -> int:
    """Next sequential run id = MAX(run_id)+1 over the queue (1 if empty)."""

    def _op() -> int:
        table = store_table("queue_items")
        with get_engine().connect() as conn:
            current = conn.execute(select(func.max(table.c.run_id))).scalar()
        return (current or 0) + 1

    return best_effort(_op, what="queue.next_id") or 1


def add(
    prompt: str,
    depth: str = "normal",
    *,
    config: str | None = None,
    output: str | None = None,
    created_by: str = "",
) -> dict:
    """Add a research run to the queue. Returns the created spec dict."""
    run_id = _next_id()
    slug = _slugify(prompt)
    spec = {
        "id": run_id,
        "prompt": prompt,
        "depth": depth,
        "config": config,
        "output": output,
        "created_at": datetime.now(UTC).isoformat(),
        "created_by": created_by or os.environ.get("CC_TMUX_SESSION", "unknown"),
        "status": "pending",
    }

    def _op() -> None:
        table = store_table("queue_items")
        with get_engine().begin() as conn:
            conn.execute(
                table.insert().values(
                    run_id=run_id,
                    slug=slug,
                    status="pending",
                    spec=spec,
                    created_at=utcnow(),
                    updated_at=utcnow(),
                )
            )

    best_effort(_op, what="queue.add")
    return spec


def _list(status: str) -> list[dict]:
    def _op() -> list[dict]:
        table = store_table("queue_items")
        with get_engine().connect() as conn:
            rows = conn.execute(
                select(table.c.spec).where(table.c.status == status).order_by(table.c.run_id)
            ).fetchall()
        return [r[0] for r in rows]

    return best_effort(_op, what=f"queue.list_{status}") or []


def list_pending() -> list[dict]:
    """List all pending runs, sorted by run id."""
    return _list("pending")


def list_active() -> list[dict]:
    """List currently active runs."""
    return _list("active")


def list_completed() -> list[dict]:
    """List completed runs (includes failed, per spec['status'])."""
    return _list("completed")


def remove(run_id: int) -> bool:
    """Remove a pending run. Returns True if found and removed."""

    def _op() -> bool:
        table = store_table("queue_items")
        with get_engine().begin() as conn:
            res = conn.execute(
                delete(table).where((table.c.run_id == run_id) & (table.c.status == "pending"))
            )
        return bool(res.rowcount)

    return best_effort(_op, what="queue.remove") or False


def clean() -> int:
    """Remove all completed run specs. Returns count removed."""

    def _op() -> int:
        table = store_table("queue_items")
        with get_engine().begin() as conn:
            res = conn.execute(delete(table).where(table.c.status == "completed"))
        return res.rowcount or 0

    return best_effort(_op, what="queue.clean") or 0


def _claim_next() -> dict | None:
    """Atomically claim the lowest-id pending item → active. Returns its spec or None.

    Postgres: ``SELECT … FOR UPDATE SKIP LOCKED`` so concurrent workers never claim the
    same row. SQLite (tests): a plain select+update inside one transaction.
    """

    def _op() -> dict | None:
        table = store_table("queue_items")
        engine = get_engine()
        with engine.begin() as conn:
            stmt = (
                select(table.c.id, table.c.spec)
                .where(table.c.status == "pending")
                .order_by(table.c.run_id)
                .limit(1)
            )
            if engine.dialect.name == "postgresql":
                stmt = stmt.with_for_update(skip_locked=True)
            row = conn.execute(stmt).first()
            if not row:
                return None
            pk, spec = row
            spec = {
                **spec,
                "status": "active",
                "started_at": datetime.now(UTC).isoformat(),
            }
            conn.execute(
                update(table)
                .where(table.c.id == pk)
                .values(status="active", spec=spec, updated_at=utcnow())
            )
            return spec

    return best_effort(_op, what="queue.claim")


def _complete(run_id: int, *, success: bool, duration_s: float) -> None:
    """Mark a claimed run terminal (row status='completed'; spec records the outcome)."""

    def _op() -> None:
        table = store_table("queue_items")
        with get_engine().begin() as conn:
            row = conn.execute(
                select(table.c.id, table.c.spec)
                .where(table.c.run_id == run_id)
                .order_by(table.c.id.desc())
                .limit(1)
            ).first()
            if not row:
                return
            pk, spec = row
            spec = {
                **spec,
                "status": "completed" if success else "failed",
                "completed_at": datetime.now(UTC).isoformat(),
                "duration_s": round(duration_s, 1),
            }
            conn.execute(
                update(table)
                .where(table.c.id == pk)
                .values(status="completed", spec=spec, updated_at=utcnow())
            )

    best_effort(_op, what="queue.complete")


def start(parallel: int = 1) -> list[dict]:
    """Process the queue. Returns list of completed run results.

    Args:
        parallel: Max concurrent runs. Default 1 (sequential). Workers each claim
            items via SKIP LOCKED until the pending queue drains.
    """
    pending = list_pending()
    if not pending:
        log.info("cli", msg="Queue is empty.")
        return []

    log.info("cli", msg=f"Starting queue: {len(pending)} runs (parallel={parallel})")

    def _worker() -> list[dict]:
        out: list[dict] = []
        while True:
            spec = _claim_next()
            if not spec:
                break
            out.append(_run_claimed(spec))
        return out

    results: list[dict] = []
    if parallel <= 1:
        results = _worker()
    else:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        with ThreadPoolExecutor(max_workers=parallel) as pool:
            futures = [pool.submit(_worker) for _ in range(parallel)]
            for future in as_completed(futures):
                results.extend(future.result())

    log.info("cli", msg=f"\nQueue complete: {len(results)} runs finished")
    return results


def _run_claimed(spec: dict) -> dict:
    """Execute a single already-claimed research run and mark it terminal."""
    import subprocess
    import sys

    run_id = spec["id"]
    prompt = spec["prompt"]
    depth = spec.get("depth", "normal")
    config = spec.get("config")
    output = spec.get("output")

    log.info("cli", msg=f"\n{'=' * 60}")
    log.info("cli", msg=f"[{run_id:03d}] Starting: {prompt[:60]}...")
    log.info("cli", msg=f"       Depth: {depth}")
    log.info("cli", msg=f"{'=' * 60}\n")

    # Build aido research command — use the aido entry point, not python -m
    aido_bin = shutil.which("aido")
    if not aido_bin:
        # Fallback: look in the same venv as the current python
        venv_bin = Path(sys.executable).parent / "aido"
        aido_bin = str(venv_bin) if venv_bin.exists() else "aido"

    cmd = [aido_bin, "research", prompt, "-d", depth]
    if config:
        cmd.extend(["--config", config])
    if output:
        cmd.extend(["--report", output])

    start_time = time.monotonic()
    try:
        result = subprocess.run(
            cmd,
            capture_output=False,
            text=True,
            timeout=7200,  # 2hr safety net
            check=False,
        )
        duration = time.monotonic() - start_time
        success = result.returncode == 0
    except subprocess.TimeoutExpired:
        duration = time.monotonic() - start_time
        success = False
    except Exception:  # noqa: BLE001 — CLI execution failure marks run as failed; queue worker continues
        duration = time.monotonic() - start_time
        success = False

    _complete(run_id, success=success, duration_s=duration)

    status_str = "completed" if success else "FAILED"
    log.info("cli", msg=f"\n[{run_id:03d}] {status_str} in {duration:.0f}s")

    return {**spec, "status": status_str, "duration_s": round(duration, 1)}
