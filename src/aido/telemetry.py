"""CLI call telemetry — structured logging for Gemini CLI calls.

Tracks success/failure patterns by model, thinking level, prompt size, and time
of day. Data used to calibrate CLI usage strategies. Persisted as append-only
rows in ``aido_obs.cli_telemetry`` (TASK-0 T-03 — was ~/.aido/cli_telemetry.jsonl):
the full entry lives in the JSONB ``detail`` (so the summarizer keeps exact parity),
with ``ts``/``model``/``duration_s``/``prompt_chars`` also hot columns for querying.
"""

from __future__ import annotations

import time
from collections import defaultdict
from datetime import UTC, datetime, timedelta

import structlog

from aido.db_engine import get_engine
from aido.store_backend import best_effort, store_table, utcnow

log = structlog.get_logger("aido.telemetry")


def record_cli_call(
    *,
    model: str,
    thinking_level: str,
    prompt_length_chars: int,
    result: str,
    content_length: int,
    elapsed_s: float,
    node_name: str,
    thread_id: str,
) -> None:
    """Append a telemetry row to ``aido_obs.cli_telemetry`` (best-effort).

    Args:
        model: Full model name (e.g. "gemini-3-flash-medium").
        thinking_level: Extracted thinking level (e.g. "medium").
        prompt_length_chars: Length of the prompt in characters.
        result: One of "success", "quota", "timeout", "model_error", "other".
        content_length: Length of response content in characters.
        elapsed_s: Time taken for the call in seconds.
        node_name: Graph node name (e.g. "gemini_research").
        thread_id: Run thread ID.
    """
    epoch = time.time()
    entry = {
        # tz-aware UTC, matching the `ts` hot column written below. This was
        # `time.strftime(...)` — local wall-clock with no offset — while the
        # column has always been `utcnow()`, so one row carried two clocks and
        # `_hour_bucket` binned by the *writer's* zone (DTZ007).
        "ts": utcnow().isoformat(),
        "epoch": epoch,
        "model": model,
        "thinking_level": thinking_level,
        "prompt_chars": prompt_length_chars,
        "prompt_tokens_est": prompt_length_chars // 4,
        "result": result,
        "content_length": content_length,
        "elapsed_s": round(elapsed_s, 2),
        "node_name": node_name,
        "thread_id": thread_id or "",
    }

    def _op() -> None:
        tbl = store_table("cli_telemetry")
        with get_engine().begin() as conn:
            conn.execute(
                tbl.insert().values(
                    ts=datetime.fromtimestamp(epoch, tz=UTC),
                    command=node_name,
                    backend="gemini",
                    model=model,
                    duration_s=round(elapsed_s, 2),
                    prompt_chars=prompt_length_chars,
                    detail=entry,
                )
            )

    best_effort(_op, what="telemetry.record_cli_call")


def _load_entries(*, days: int = 0) -> list[dict]:
    """Load telemetry entries (the stored ``detail`` dicts), optionally by recency."""
    tbl = store_table("cli_telemetry")
    stmt = tbl.select().with_only_columns(tbl.c.detail)
    if days > 0:
        stmt = stmt.where(tbl.c.ts >= utcnow() - timedelta(days=days))
    with get_engine().connect() as conn:
        rows = conn.execute(stmt.order_by(tbl.c.id)).all()
    return [r.detail for r in rows]


def _prompt_size_bucket(chars: int) -> str:
    if chars < 2000:
        return "small (<2K)"
    if chars < 10000:
        return "medium (2-10K)"
    return "large (10K+)"


def _hour_bucket(ts: str) -> str:
    """Bin an ISO-8601 timestamp into a 6-hour UTC bucket.

    Accepts both the current tz-aware form written by `record_cli_call` and the
    naive `%Y-%m-%dT%H:%M:%S` form written by older rows already in the store;
    a naive value is read as UTC, which is what those rows meant even though
    they recorded local wall-clock.
    """
    try:
        dt = datetime.fromisoformat(ts)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        h = dt.astimezone(UTC).hour
        if h < 6:
            return "00-06"
        if h < 12:
            return "06-12"
        if h < 18:
            return "12-18"
        return "18-24"
    except (ValueError, TypeError):
        return "unknown"


def summarize_telemetry(*, days: int = 7) -> None:
    """Print a human-readable summary of CLI telemetry."""
    entries = _load_entries(days=days)
    if not entries:
        period = f"last {days} days" if days else "all time"
        log.info("cli", msg=f"\nNo CLI telemetry data found ({period}).\n")
        return

    total = len(entries)
    successes = sum(1 for e in entries if e["result"] == "success")
    rate = (successes / total * 100) if total else 0

    period = f"last {days} days" if days else "all time"
    log.info("cli", msg=f"\n=== CLI Telemetry — {total} calls, {period} ===\n")
    log.info("cli", msg=f"  Overall: {successes}/{total} success ({rate:.0f}%)\n")

    # By model
    by_model: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "success": 0})
    for e in entries:
        by_model[e["model"]]["total"] += 1
        if e["result"] == "success":
            by_model[e["model"]]["success"] += 1

    log.info("cli", msg="  By model:")
    for model, stats in sorted(by_model.items()):
        r = (stats["success"] / stats["total"] * 100) if stats["total"] else 0
        log.info("cli", msg=f"    {model}: {stats['success']}/{stats['total']} ({r:.0f}%)")

    # By thinking level
    by_level: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "success": 0})
    for e in entries:
        by_level[e.get("thinking_level", "unknown")]["total"] += 1
        if e["result"] == "success":
            by_level[e.get("thinking_level", "unknown")]["success"] += 1

    log.info("cli", msg="\n  By thinking level:")
    for level, stats in sorted(by_level.items()):
        r = (stats["success"] / stats["total"] * 100) if stats["total"] else 0
        log.info("cli", msg=f"    {level}: {stats['success']}/{stats['total']} ({r:.0f}%)")

    # By prompt size
    by_size: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "success": 0})
    for e in entries:
        bucket = _prompt_size_bucket(e.get("prompt_chars", 0))
        by_size[bucket]["total"] += 1
        if e["result"] == "success":
            by_size[bucket]["success"] += 1

    log.info("cli", msg="\n  By prompt size:")
    for bucket, stats in sorted(by_size.items()):
        r = (stats["success"] / stats["total"] * 100) if stats["total"] else 0
        log.info("cli", msg=f"    {bucket}: {stats['success']}/{stats['total']} ({r:.0f}%)")

    # By time of day
    by_time: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "success": 0})
    for e in entries:
        bucket = _hour_bucket(e.get("ts", ""))
        by_time[bucket]["total"] += 1
        if e["result"] == "success":
            by_time[bucket]["success"] += 1

    log.info("cli", msg="\n  By time of day:")
    for bucket, stats in sorted(by_time.items()):
        r = (stats["success"] / stats["total"] * 100) if stats["total"] else 0
        log.info("cli", msg=f"    {bucket}: {stats['success']}/{stats['total']} ({r:.0f}%)")

    # By result type
    by_result: dict[str, int] = defaultdict(int)
    for e in entries:
        by_result[e["result"]] += 1

    log.info("cli", msg="\n  By result type:")
    for result, count in sorted(by_result.items(), key=lambda x: -x[1]):
        log.info("cli", msg=f"    {result}: {count} ({count / total * 100:.0f}%)")

    # Recent failures
    recent_failures = [e for e in entries[-20:] if e["result"] != "success"]
    if recent_failures:
        log.info("cli", msg=f"\n  Recent failures (last {len(recent_failures)} of 20):")
        for e in recent_failures[-5:]:
            log.info(
                "cli",
                msg=f"    {e['ts']} {e['model']} → {e['result']} ({e['elapsed_s']}s, {e['node_name']})",
            )

    log.info("cli", msg="")
