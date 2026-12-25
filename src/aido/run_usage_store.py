"""Materialize parsed run-log usage aggregates into ``aido_obs.run_usage`` (TASK-0 T-03).

D-5→(b): the raw ``~/.aido/logs/<thread>.log`` text **stays a file** (outage-resilient
diagnostics); only the parsed token/usage **aggregates** are materialized here, one row
per ``(thread_id, model)`` with summed tokens/calls/errors/elapsed + an estimated cost.
Complements RunTrace ``aido_obs.token_events`` (per-node telemetry) — this is the
log-derived view. Writes are best-effort (a substrate outage never breaks log reading).
"""

from __future__ import annotations

from datetime import UTC, datetime

from aido.db_engine import get_engine
from aido.store_backend import best_effort, store_table, utcnow


def _parse_started_at(value: str):
    """The log header's 'YYYY-MM-DD HH:MM:SS' (naive local) → aware datetime, or now."""
    try:
        return datetime.strptime(value, "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC)
    except (ValueError, TypeError):
        return utcnow()


def materialize(run) -> None:
    """Upsert per-(thread_id, model) usage aggregates for a parsed ``RunLog``.

    Idempotent: re-parsing the same log overwrites its rows (ON CONFLICT DO UPDATE),
    so materialization is safe to run every time ``parse_run_log`` reads the file.
    """
    from aido.cli_backends import _GEMINI_PRICING, _model_base_family

    if not run.calls:
        return

    # Aggregate the log's calls per model.
    per_model: dict[str, dict] = {}
    for call in run.calls:
        m = per_model.setdefault(
            call.model,
            {
                "backend": call.backend,
                "input_tokens": 0,
                "output_tokens": 0,
                "calls": 0,
                "errors": 0,
                "elapsed_s": 0.0,
            },
        )
        m["input_tokens"] += call.input_tokens
        m["output_tokens"] += call.output_tokens
        m["calls"] += 1
        m["elapsed_s"] += call.elapsed_s
        if not call.success:
            m["errors"] += 1

    ts = _parse_started_at(run.started_at)

    def _cost(model: str, agg: dict) -> float:
        family = _model_base_family(model)
        if not family:
            return 0.0  # Claude / unknown — no per-token cost
        in_price, out_price = _GEMINI_PRICING[family]
        return (
            agg["input_tokens"] / 1_000_000 * in_price
            + agg["output_tokens"] / 1_000_000 * out_price
        )

    def _op() -> None:
        table = store_table("run_usage")
        engine = get_engine()
        if engine.dialect.name == "postgresql":
            from sqlalchemy.dialects.postgresql import insert as _insert
        else:
            from sqlalchemy.dialects.sqlite import insert as _insert
        with engine.begin() as conn:
            for model, agg in per_model.items():
                values = {
                    "thread_id": run.thread_id,
                    "model": model,
                    "backend": agg["backend"],
                    "input_tokens": agg["input_tokens"],
                    "output_tokens": agg["output_tokens"],
                    "calls": agg["calls"],
                    "errors": agg["errors"],
                    "elapsed_s": round(agg["elapsed_s"], 2),
                    "cost_usd": round(_cost(model, agg), 6),
                    "ts": ts,
                }
                stmt = _insert(table).values(**values)
                stmt = stmt.on_conflict_do_update(
                    index_elements=["thread_id", "model"],
                    set_={c: stmt.excluded[c] for c in values if c not in ("thread_id", "model")},
                )
                conn.execute(stmt)

    best_effort(_op, what="run_usage.materialize")


def load_usage(thread_id: str) -> list[dict]:
    """Return the materialized per-model usage rows for a run (for queries/tests)."""
    from sqlalchemy import select

    def _op() -> list[dict]:
        table = store_table("run_usage")
        with get_engine().connect() as conn:
            rows = (
                conn.execute(
                    select(table).where(table.c.thread_id == thread_id).order_by(table.c.model)
                )
                .mappings()
                .fetchall()
            )
        return [dict(r) for r in rows]

    return best_effort(_op, what="run_usage.load") or []
