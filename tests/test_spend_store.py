"""Tests for the Gemini spend-report store (TASK-0 T-03).

The round-trip runs on the hermetic SQLite engine each test gets (``get_engine()``
runs Alembic ``init_schema`` on SQLite, so ``aido_obs.spend_reports`` exists).
SQLite is deprecated (T-04), not forbidden for tests — a round-trip identical on
both dialects runs here for real coverage instead of skipping.
"""

from aido.spend_store import load_spend_reports, record_spend


def test_record_spend_returns_computed_entry():
    # storage-agnostic: the returned entry has the computed remaining + note
    entry = record_spend(amount_usd=8.43, budget_usd=100.0, note="march")
    assert entry["amount_usd"] == 8.43
    assert entry["remaining_usd"] == 91.57
    assert entry["note"] == "march"


def test_record_then_load_roundtrip():
    marker = "roundtrip-note-xyz"
    record_spend(amount_usd=12.5, budget_usd=100.0, note=marker)
    mine = [e for e in load_spend_reports() if e.get("note") == marker]
    assert mine and mine[-1]["amount_usd"] == 12.5
    assert mine[-1]["remaining_usd"] == 87.5
