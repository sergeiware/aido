"""Tests for hot config reload — load, apply, write, clear.

TASK-0 T-03: hot config now lives in the ``hot_config`` JSONB column on the
``aido.run_status`` row (was ``~/.aido/hot-config/<thread>.json``). The storage
round-trips run on the hermetic SQLite engine each test gets (get_engine() runs
Alembic init_schema, so run_status exists) — SQLite is deprecated (T-04), not
forbidden for tests. ``apply_hot_config`` is pure logic and storage-agnostic.
"""

from aido.cli_backends import (
    _HOT_RELOADABLE_RETRY_KEYS,
    _HOT_RELOADABLE_TIMEOUT_KEYS,
    apply_hot_config,
    clear_hot_config,
    load_hot_config,
    write_hot_config,
)


class TestLoadHotConfig:
    """Tests for load_hot_config()."""

    def test_returns_empty_when_no_row(self):
        assert load_hot_config("nonexistent") == {}

    def test_loads_written_overrides(self):
        write_hot_config("test-thread", {"synthesis_call_s": 1800})
        assert load_hot_config("test-thread") == {"synthesis_call_s": 1800}


class TestApplyHotConfig:
    """Tests for apply_hot_config()."""

    def test_applies_timeout_overrides(self):
        config = {"timeouts": {"claude_call_s": 120}}
        updated, applied = apply_hot_config(config, {"synthesis_call_s": 1800})
        assert updated["timeouts"]["synthesis_call_s"] == 1800
        assert updated["timeouts"]["claude_call_s"] == 120  # preserved
        assert "timeouts.synthesis_call_s=1800" in applied

    def test_applies_retry_overrides(self):
        config = {"retries": {"researcher": 2}}
        updated, applied = apply_hot_config(config, {"researcher": 5})
        assert updated["retries"]["researcher"] == 5
        assert "retries.researcher=5" in applied

    def test_applies_input_cap(self):
        config = {}
        updated, applied = apply_hot_config(config, {"input_cap": 200000})
        assert updated["synthesis"]["input_cap"] == 200000
        assert "synthesis.input_cap=200000" in applied

    def test_applies_gap_analysis_input_cap(self):
        config = {}
        updated, applied = apply_hot_config(config, {"gap_analysis_input_cap": 60000})
        assert updated["synthesis"]["gap_analysis_input_cap"] == 60000

    def test_ignores_non_allowlisted_keys(self):
        config = {"mode": "solo"}
        updated, applied = apply_hot_config(config, {"mode": "dual", "depth": "deep"})
        assert updated["mode"] == "solo"  # unchanged
        assert applied == []

    def test_multiple_overrides(self):
        config = {}
        overrides = {"synthesis_call_s": 1800, "gemini_call_s": 300, "researcher": 4}
        updated, applied = apply_hot_config(config, overrides)
        assert updated["timeouts"]["synthesis_call_s"] == 1800
        assert updated["timeouts"]["gemini_call_s"] == 300
        assert updated["retries"]["researcher"] == 4
        assert len(applied) == 3

    def test_empty_overrides(self):
        config = {"timeouts": {"claude_call_s": 120}}
        updated, applied = apply_hot_config(config, {})
        assert updated == config
        assert applied == []


class TestWriteAndClearHotConfig:
    """Tests for write_hot_config() and clear_hot_config()."""

    def test_write_then_load_roundtrips(self):
        write_hot_config("abc123", {"synthesis_call_s": 1800})
        assert load_hot_config("abc123") == {"synthesis_call_s": 1800}

    def test_write_returns_store_identifier(self):
        ident = write_hot_config("abc", {"x": 1})
        assert "abc" in ident

    def test_clear_removes_overrides(self):
        write_hot_config("del-me", {"x": 1})
        assert clear_hot_config("del-me") is True
        assert load_hot_config("del-me") == {}

    def test_clear_returns_false_when_no_row(self):
        assert clear_hot_config("nonexistent") is False


class TestAllowlistedKeys:
    """Verify that the allowlisted keys match the TimeoutConfig and RetryConfig fields."""

    def test_timeout_keys_are_valid(self):
        from dataclasses import fields

        from aido.research_config import TimeoutConfig

        timeout_fields = {f.name for f in fields(TimeoutConfig)}
        assert _HOT_RELOADABLE_TIMEOUT_KEYS.issubset(timeout_fields)

    def test_retry_keys_are_valid(self):
        from dataclasses import fields

        from aido.research_config import RetryConfig

        retry_fields = {f.name for f in fields(RetryConfig)}
        assert _HOT_RELOADABLE_RETRY_KEYS.issubset(retry_fields)
