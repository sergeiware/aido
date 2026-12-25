"""Tests for run_usage materialization (TASK-0 T-03).

parse_run_log keeps the raw log a file (D-5→b) but materializes per-model usage
aggregates into aido_obs.run_usage. Runs on the hermetic SQLite engine each test gets.
"""

from __future__ import annotations

from aido.cli_backends import LogCallEntry, RunLog
from aido.run_usage_store import load_usage, materialize


def _run(thread_id: str, calls: list[LogCallEntry]) -> RunLog:
    return RunLog(
        thread_id=thread_id, started_at="2026-07-17 12:00:00", log_path="/x.log", calls=calls
    )


def test_materialize_aggregates_per_model():
    run = _run(
        "t-usage-1",
        [
            LogCallEntry("gemini-cli", "gemini-3.1-pro-low", 5.0, True, 100, 1000, 200),
            LogCallEntry("gemini-cli", "gemini-3.1-pro-low", 3.0, False, 50, 500, 100),
            LogCallEntry("claude-code", "sonnet", 2.0, True, 80, 300, 90),
        ],
    )
    materialize(run)
    rows = {r["model"]: r for r in load_usage("t-usage-1")}
    assert set(rows) == {"gemini-3.1-pro-low", "sonnet"}
    g = rows["gemini-3.1-pro-low"]
    assert g["input_tokens"] == 1500
    assert g["output_tokens"] == 300
    assert g["calls"] == 2
    assert g["errors"] == 1
    assert g["cost_usd"] > 0  # gemini-3.1-pro priced
    assert rows["sonnet"]["cost_usd"] == 0  # Claude has no per-token cost


def test_materialize_is_idempotent():
    run = _run(
        "t-usage-2", [LogCallEntry("gemini-cli", "gemini-3-flash-low", 1.0, True, 10, 100, 20)]
    )
    materialize(run)
    materialize(run)  # re-parse overwrites, does not duplicate
    rows = load_usage("t-usage-2")
    assert len(rows) == 1
    assert rows[0]["input_tokens"] == 100


def test_materialize_empty_run_is_noop():
    materialize(_run("t-usage-empty", []))
    assert load_usage("t-usage-empty") == []
