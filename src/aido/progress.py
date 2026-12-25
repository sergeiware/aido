"""Observability Layer 1 — structured progress events.

Persists ProgressEvent objects as append-only rows in ``aido_obs.progress_events``
(TASK-0 T-03 — was per-run JSONL under ~/.aido/progress/). Row-level appends are
concurrency-safe across parallel sessions; a write degrades gracefully (best-effort)
if the substrate is briefly unreachable, so it never crashes a run.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import UTC, datetime

from aido.db_engine import get_engine
from aido.store_backend import best_effort, store_table, utcnow


@dataclass
class ProgressEvent:
    """A single observability event from a graph run."""

    # Required
    run_id: str
    graph_type: str
    event_type: str  # run_started, node_started, node_completed, node_failed,
    #                  gate_waiting, gate_resolved, reflection_triggered, run_completed

    # Node context
    node_name: str | None = None

    # Timing
    timestamp: str = ""
    elapsed_s: float = 0.0
    node_duration_s: float | None = None

    # Resources
    input_tokens: int | None = None
    output_tokens: int | None = None

    # Status
    status: str = ""
    error: str | None = None

    # Phase context (go graph)
    phase: str | None = None

    # Quality (triage nodes)
    triage_score: float | None = None

    # Reflection
    reflection_level: str | None = None

    # Extensible
    metadata: dict | None = None

    def to_dict(self) -> dict:
        """Serialize to dict, excluding None fields for compact JSONL."""
        result = {}
        for f in fields(self):
            val = getattr(self, f.name)
            # NOTE: `val != "" and val != 0.0`, NOT `val not in {"", 0.0}`.
            # `metadata` is `dict | None`, and a set-membership test hashes the
            # left operand — so the set form raises `TypeError: unhashable type:
            # 'dict'` on any event carrying metadata. Do not "simplify" this to a
            # membership test (ruff PLR1714 suggests exactly that; it is wrong
            # here because the operands are not all hashable).
            if (val is not None and val != "" and val != 0.0) or f.name in (  # noqa: PLR1714
                "run_id",
                "graph_type",
                "event_type",
            ):
                result[f.name] = val
        return result


def write_event(event: ProgressEvent) -> None:
    """Append a progress event as a row in ``aido_obs.progress_events``.

    Best-effort: a substrate outage degrades (no crash). Auto-sets the timestamp.
    The full compact event dict is kept in the JSONB ``payload`` (so ``read_progress``
    returns exactly what was written); ``run_id``/``event_type``/``ts`` are also hot
    columns for querying.
    """
    if not event.timestamp:
        event.timestamp = datetime.now(UTC).isoformat()

    def _op() -> None:
        tbl = store_table("progress_events")
        with get_engine().begin() as conn:
            conn.execute(
                tbl.insert().values(
                    run_id=event.run_id,
                    ts=_parse_ts(event.timestamp),
                    event_type=event.event_type,
                    payload=event.to_dict(),
                )
            )

    best_effort(_op, what="progress.write_event")


def read_progress(run_id: str) -> list[dict]:
    """Read all progress events for a run, oldest-first. Returns [] if none."""
    tbl = store_table("progress_events")
    with get_engine().connect() as conn:
        rows = conn.execute(tbl.select().where(tbl.c.run_id == run_id).order_by(tbl.c.id)).all()
    return [r.payload for r in rows]


def get_active_run() -> str | None:
    """The most recently started run that has not completed, else None."""
    tbl = store_table("progress_events")
    with get_engine().connect() as conn:
        rows = conn.execute(
            tbl.select()
            .with_only_columns(tbl.c.run_id, tbl.c.event_type, tbl.c.id)
            .order_by(tbl.c.id)
        ).all()
    started: dict[str, int] = {}
    completed: set[str] = set()
    for run_id, event_type, row_id in rows:
        if event_type == "run_started":
            started[run_id] = row_id
        elif event_type == "run_completed":
            completed.add(run_id)
    active = [(row_id, run_id) for run_id, row_id in started.items() if run_id not in completed]
    if not active:
        return None
    return max(active)[1]  # newest by insertion order


def _parse_ts(value: str) -> datetime:
    """Parse an ISO timestamp; fall back to now() if malformed."""
    try:
        return datetime.fromisoformat(value)
    except (ValueError, TypeError):
        return utcnow()
