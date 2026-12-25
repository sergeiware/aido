"""Tests for CLI call telemetry.

Bucketing is storage-agnostic. The record→load round-trip runs on the hermetic
SQLite engine each test gets (``get_engine()`` runs Alembic ``init_schema`` on
SQLite, so ``aido_obs.cli_telemetry`` exists) — SQLite is being deprecated
(TASK-0 T-04), not forbidden for tests, so a round-trip identical on both
dialects runs here for real coverage instead of skipping.
"""

import uuid
from datetime import datetime, timedelta

import pytest

from aido.telemetry import (
    _hour_bucket,
    _load_entries,
    _prompt_size_bucket,
    record_cli_call,
    summarize_telemetry,
)


@pytest.fixture
def marker() -> str:
    return f"test-{uuid.uuid4().hex[:12]}"


class TestHourBucket:
    """`_hour_bucket` bins by UTC, and tolerates the older naive rows in the store."""

    @pytest.mark.parametrize(
        ("hour", "expected"),
        [(0, "00-06"), (5, "00-06"), (6, "06-12"), (11, "06-12"), (12, "12-18"), (18, "18-24")],
    )
    def test_bins_by_six_hour_utc_window(self, hour, expected):
        assert _hour_bucket(f"2026-08-04T{hour:02d}:30:00+00:00") == expected

    def test_naive_timestamp_is_read_as_utc(self):
        # Rows written before the DTZ007 fix have no offset. They meant UTC.
        assert _hour_bucket("2026-08-04T03:30:00") == _hour_bucket("2026-08-04T03:30:00+00:00")

    def test_offset_timestamp_is_converted_not_truncated(self):
        # 02:30+05:00 is 21:30 UTC the previous day — the bucket must follow the
        # instant, not the local hour digits. This is the assertion that fails if
        # the offset is dropped.
        assert _hour_bucket("2026-08-04T02:30:00+05:00") == "18-24"

    def test_unparseable_timestamp_degrades(self):
        assert _hour_bucket("not-a-timestamp") == "unknown"
        assert _hour_bucket("") == "unknown"


class TestRecordedTimestampIsUtcAware:
    """A telemetry row's `detail.ts` must be the same clock as its `ts` column."""

    def test_detail_ts_is_timezone_aware_utc(self, marker):
        record_cli_call(
            model="gemini-3-flash-low",
            thinking_level="low",
            prompt_length_chars=10,
            result="success",
            content_length=10,
            elapsed_s=0.1,
            node_name="test",
            thread_id=marker,
        )
        entry = next(e for e in _load_entries() if e.get("thread_id") == marker)
        parsed = datetime.fromisoformat(entry["ts"])
        assert parsed.tzinfo is not None, f"detail.ts is naive local time: {entry['ts']!r}"
        assert parsed.utcoffset() == timedelta(0)


class TestPromptSizeBucket:
    def test_small_bucket(self):
        assert _prompt_size_bucket(500) == "small (<2K)"
        assert _prompt_size_bucket(1999) == "small (<2K)"

    def test_medium_bucket(self):
        assert _prompt_size_bucket(2000) == "medium (2-10K)"
        assert _prompt_size_bucket(9999) == "medium (2-10K)"

    def test_large_bucket(self):
        assert _prompt_size_bucket(10000) == "large (10K+)"
        assert _prompt_size_bucket(100000) == "large (10K+)"


class TestRecordCliCall:
    def test_record_then_load_roundtrip(self, marker):
        record_cli_call(
            model="gemini-3.1-pro-high",
            thinking_level="high",
            prompt_length_chars=8000,
            result="quota",
            content_length=0,
            elapsed_s=20.5,
            node_name="claude_research/search",
            thread_id=marker,
        )
        mine = [e for e in _load_entries() if e.get("thread_id") == marker]
        assert len(mine) == 1
        entry = mine[0]
        for field in (
            "ts",
            "epoch",
            "model",
            "thinking_level",
            "prompt_chars",
            "prompt_tokens_est",
            "result",
            "content_length",
            "elapsed_s",
            "node_name",
            "thread_id",
        ):
            assert field in entry, f"Missing field: {field}"
        assert entry["model"] == "gemini-3.1-pro-high"
        assert entry["prompt_chars"] == 8000
        assert entry["prompt_tokens_est"] == 2000
        assert entry["result"] == "quota"
        assert entry["elapsed_s"] == 20.5


class TestSummarizeTelemetry:
    def test_summarize_runs_without_error(self):
        # Smoke: the summarizer consumes _load_entries and must not raise.
        summarize_telemetry(days=7)
