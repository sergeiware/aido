"""Gemini API spend reports — append-only Postgres store (TASK-0 T-03).

Was ~/.aido/spend-reports.jsonl. Each report is a row in ``aido_obs.spend_reports``
with the full entry in the JSONB ``detail`` (so the CLI view keeps exact parity) and
``ts``/``provider``/``amount_usd`` as hot columns. Best-effort on write.
"""

from __future__ import annotations

from aido.db_engine import get_engine
from aido.store_backend import best_effort, store_table, utcnow


def record_spend(*, amount_usd: float, budget_usd: float, note: str = "") -> dict:
    """Append a spend report row; return the recorded entry dict."""
    # `ts` must be the same tz-aware UTC instant as the `ts` hot column below.
    # It used to be a naive `datetime.now()` — local wall-clock with no offset —
    # so a single row carried two different clocks, and `load_spend_reports()`
    # returned timestamps that could not be ordered against the column or
    # compared across machines in different zones (DTZ005).
    entry = {
        "ts": utcnow().isoformat(),
        "amount_usd": amount_usd,
        "budget_usd": budget_usd,
        "remaining_usd": round(budget_usd - amount_usd, 2),
        "note": note or "",
    }

    def _op() -> None:
        tbl = store_table("spend_reports")
        with get_engine().begin() as conn:
            conn.execute(
                tbl.insert().values(
                    ts=utcnow(), provider="gemini", amount_usd=amount_usd, detail=entry
                )
            )

    best_effort(_op, what="spend_store.record_spend")
    return entry


def load_spend_reports() -> list[dict]:
    """All spend-report entries (the stored ``detail`` dicts), oldest-first."""
    tbl = store_table("spend_reports")
    with get_engine().connect() as conn:
        rows = conn.execute(tbl.select().with_only_columns(tbl.c.detail).order_by(tbl.c.id)).all()
    return [r.detail for r in rows]
