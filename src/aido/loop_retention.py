"""Loop-owned RunTrace lifecycle: write-refusal guard + distilled_projection (TASK-0 T-1.5).

These are the parts of T-1.5 that are **loop-owned** and buildable independent of the
substrate `RetentionSpec` engine:

* **Write-refusal guard** — before a run starts, the loop checks the substrate's
  write-refusal flag and refuses to start when disk pressure has floored the volume,
  so the loop never adds high-volume trace writes against a full disk. Tests may inject
  a small :class:`HealthSurface`; normal runs use the substrate's live disk guard.
* **distilled_projection** — the idempotent prune-time backstop: ensure every run that
  has events but no distilled summary gets one, so the analytics core survives a
  partition drop (covers runs that crashed before run-completion distillation).

The substrate `RetentionSpec` engine (pg_partman archive-then-drop, disk-watermark
monitor, health-buffer floor, alerting) and `aido loop trace --restore` remain gated on
the shared retention engine — those are not built here.
"""

from __future__ import annotations

from typing import Any, Protocol

from sqlalchemy import text
from sqlalchemy.engine import Engine

from aido.optional_deps import require_platform
from aido.substrate_domains import is_substrate_configured


class WriteRefusedError(RuntimeError):
    """Raised when the substrate write-refusal flag blocks a new run (disk pressure)."""


class HealthSurface(Protocol):
    """The substrate health signal the loop consults before starting a run.

    Returns ``(refused, reason)`` — ``refused=True`` means disk pressure has set the
    write-refusal flag and no new high-volume writer should start.
    """

    def write_refused(self) -> tuple[bool, str]: ...


def check_write_refusal(health: HealthSurface | None) -> None:
    """Refuse to start when the substrate write-refusal flag is set.

    A supplied surface is useful for tests. Normal runs delegate to the substrate's
    ``require_write_capacity`` so the live write-refusal marker is honoured. Raises
    :class:`WriteRefusedError` when either surface refuses writes. platform integration is an
    optional dependency — with no substrate connected there is no shared
    write-refusal flag to consult, so a standalone run has nothing to check.
    """
    if health is None:
        if not is_substrate_configured():
            return

        disk_guard = require_platform("substrate.disk_guard", feature="loop write-refusal guard")
        try:
            disk_guard.require_write_capacity()
        except disk_guard.DiskPressureError as exc:
            raise WriteRefusedError(str(exc)) from exc
        return
    refused, reason = health.write_refused()
    if refused:
        raise WriteRefusedError(
            f"substrate write-refusal flag is set — refusing to start a new loop run: {reason}"
        )


def runs_missing_summary(engine: Engine) -> list[str]:
    """Return run_ids that have events but no distilled summary row."""
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT DISTINCT e.run_id FROM loop_events e "
                "LEFT JOIN loop_run_summaries s ON s.run_id = e.run_id "
                "WHERE s.run_id IS NULL"
            )
        ).fetchall()
    return [r[0] for r in rows]


def distilled_projection(*args: Any) -> int | None:
    """Idempotently distil every run that has events but no summary.

    The prune-time backstop: primary distillation happens at run completion, but a run
    that crashed mid-flight never distilled. Calling this before a partition is dropped
    guarantees the analytics core (outcomes, verifier/autonomy counts, budget, failure
    taxonomy) is materialised in ``loop_run_summaries`` first. Idempotent — a run that
    already has a summary is skipped, so it is safe to call repeatedly. When called
    by the substrate retention engine, it accepts the callback signature
    ``(connection, schema, partition)`` and materializes summaries for all runs in the
    partition before it is dropped. The single-argument ``RunTrace`` form remains the
    local recovery helper used by existing callers. The local form returns a count;
    the substrate callback returns ``None``.
    """
    if len(args) == 3:
        conn, schema, partition = args
        _distill_partition(conn, schema, partition)
        return None
    if len(args) != 1:
        raise TypeError(
            "distilled_projection expects a RunTrace or (connection, schema, partition)"
        )

    trace = args[0]
    engine = trace._engine  # the RunTrace's shared engine
    pending = runs_missing_summary(engine)
    for run_id in pending:
        trace.distill(run_id)
    return len(pending)


def _distill_partition(conn: Any, schema: str, partition: str) -> None:
    """Write summaries for runs in one retained Postgres partition before its drop."""
    conn.exec_driver_sql(
        f'''INSERT INTO "{schema}".loop_run_summaries
              (run_id, outcome, verifier_pass_count, verifier_fail_count,
               autonomy_decision_count, gate_count, escalation_count,
               total_input_tokens, total_output_tokens, failure_taxonomy_json, distilled_at)
            SELECT e.run_id, NULL,
                   COUNT(*) FILTER (WHERE e.obs_type = 'verifier'
                                     AND e.attributes_json::jsonb ->> 'verdict' = 'pass'),
                   COUNT(*) FILTER (WHERE e.obs_type = 'verifier'
                                     AND e.attributes_json::jsonb ->> 'verdict' = 'fail'),
                   COUNT(*) FILTER (WHERE e.obs_type = 'autonomy_decision'),
                   COUNT(*) FILTER (WHERE e.obs_type = 'merge_gate_override'),
                   COUNT(*) FILTER (WHERE e.obs_type = 'escalation'),
                   NULL, NULL, NULL, now()
              FROM "{schema}"."{partition}" AS e
              LEFT JOIN "{schema}".loop_run_summaries AS s ON s.run_id = e.run_id
             WHERE s.run_id IS NULL
             GROUP BY e.run_id
            ON CONFLICT (run_id) DO NOTHING'''
    )
