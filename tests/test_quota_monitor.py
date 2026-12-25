"""Tests for TASK-0 T-01: quota_monitor.py pure-function module.

ACs verified:
- Tier boundary tests (69.9 → NORMAL, 70.0 → CAUTIOUS, 84.9 → CAUTIOUS,
  85.0 → RESTRICTED, 94.9 → RESTRICTED, 95.0 → EXHAUSTED)
- Delta estimation correctness with/without weekly_cap
- Proximity detection above and below boundary
- should_trigger_scrape: cadence + dedup + proximity paths
- tokens_since_timestamp: filters by ts, handles missing ts key
- render_status_line: ANSI tier color present, fields in output
- should_interrupt: ascending RESTRICTED/EXHAUSTED only; no false positives
- tier_transition_banner: ascending/descending, same-tier returns ""
- 90%+ line coverage on the module
"""

from __future__ import annotations

import time

import pytest

from aido.research.quota_monitor import (
    _DOWNGRADE_DEFAULTS,
    _EDIT_CONFIG_WHITELIST,
    PreflightError,
    QuotaAbortError,
    ScrapeMissError,
    cadence_seconds_for_tier,
    estimate_current_pct,
    get_latest_snapshot,
    handle_interrupt_response,
    handle_scrape_miss,
    pct_to_tier,
    render_status_line,
    run_preflight_checks,
    should_interrupt,
    should_trigger_scrape,
    tier_transition_banner,
    tokens_since_timestamp,
    trigger_scrape,
    wait_for_scrape_ack,
    within_proximity_buffer,
)

# ---------------------------------------------------------------------------
# pct_to_tier
# ---------------------------------------------------------------------------


class TestPctToTier:
    @pytest.mark.parametrize(
        "pct,expected",
        [
            (0.0, "NORMAL"),
            (50.0, "NORMAL"),
            (69.9, "NORMAL"),
            (70.0, "CAUTIOUS"),
            (72.0, "CAUTIOUS"),
            (84.9, "CAUTIOUS"),
            (85.0, "RESTRICTED"),
            (90.0, "RESTRICTED"),
            (94.9, "RESTRICTED"),
            (95.0, "EXHAUSTED"),
            (99.9, "EXHAUSTED"),
            (100.0, "EXHAUSTED"),
        ],
    )
    def test_tier_boundaries(self, pct, expected):
        assert pct_to_tier(pct) == expected

    def test_returns_normal_for_zero(self):
        assert pct_to_tier(0.0) == "NORMAL"

    def test_returns_exhausted_at_exactly_95(self):
        assert pct_to_tier(95.0) == "EXHAUSTED"

    def test_returns_cautious_at_exactly_70(self):
        assert pct_to_tier(70.0) == "CAUTIOUS"

    def test_returns_restricted_at_exactly_85(self):
        assert pct_to_tier(85.0) == "RESTRICTED"

    def test_negative_pct_returns_normal(self):
        # Negative isn't expected but should not crash
        assert pct_to_tier(-5.0) == "NORMAL"


# ---------------------------------------------------------------------------
# estimate_current_pct
# ---------------------------------------------------------------------------


class TestEstimateCurrentPct:
    def test_no_tokens_returns_scrape_pct(self):
        assert estimate_current_pct(50.0, 0, 10_000_000) == pytest.approx(50.0)

    def test_delta_adds_to_scrape_pct(self):
        # 1_000_000 tokens out of 10_000_000 cap = 10% → 60% + 10% = 70%
        result = estimate_current_pct(60.0, 1_000_000, 10_000_000)
        assert result == pytest.approx(70.0)

    def test_caps_at_100(self):
        result = estimate_current_pct(90.0, 5_000_000, 10_000_000)
        assert result == 100.0

    def test_zero_cap_returns_scrape_pct_unchanged(self):
        # No division by zero; safe fallback
        assert estimate_current_pct(75.0, 500_000, 0) == pytest.approx(75.0)

    def test_negative_cap_returns_scrape_pct_unchanged(self):
        assert estimate_current_pct(75.0, 500_000, -1) == pytest.approx(75.0)

    def test_fractional_delta(self):
        # 100_000 tokens out of 1_000_000 cap = 10% → 5% + 10% = 15%
        result = estimate_current_pct(5.0, 100_000, 1_000_000)
        assert result == pytest.approx(15.0)

    def test_returns_float(self):
        result = estimate_current_pct(50.0, 1_000_000, 10_000_000)
        assert isinstance(result, float)


# ---------------------------------------------------------------------------
# cadence_seconds_for_tier
# ---------------------------------------------------------------------------


class TestCadenceSecondsForTier:
    def test_normal_is_5_min(self):
        assert cadence_seconds_for_tier("NORMAL") == 300

    def test_cautious_is_3_min(self):
        assert cadence_seconds_for_tier("CAUTIOUS") == 180

    def test_restricted_is_2_min(self):
        assert cadence_seconds_for_tier("RESTRICTED") == 120

    def test_exhausted_is_2_min(self):
        assert cadence_seconds_for_tier("EXHAUSTED") == 120

    def test_unknown_tier_falls_back_to_5_min(self):
        assert cadence_seconds_for_tier("UNKNOWN") == 300  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# within_proximity_buffer
# ---------------------------------------------------------------------------


class TestWithinProximityBuffer:
    def test_at_boundary_minus_1_is_in_buffer(self):
        # CAUTIOUS boundary = 70%, buffer 3% → 67–70% is the buffer zone
        assert within_proximity_buffer(69.0, "NORMAL", buffer_pct=3.0) is True

    def test_below_buffer_is_not_in_buffer(self):
        assert within_proximity_buffer(66.9, "NORMAL", buffer_pct=3.0) is False

    def test_at_boundary_itself_is_not_in_buffer(self):
        # At 70.0 the tier already flipped to CAUTIOUS; the buffer targets <70
        assert within_proximity_buffer(70.0, "NORMAL", buffer_pct=3.0) is False

    def test_exhausted_tier_always_returns_false(self):
        # No tier above EXHAUSTED
        assert within_proximity_buffer(99.0, "EXHAUSTED", buffer_pct=3.0) is False

    def test_cautious_buffer_near_restricted(self):
        # RESTRICTED boundary = 85%, buffer 3% → 82–85% is the buffer zone
        assert within_proximity_buffer(83.0, "CAUTIOUS", buffer_pct=3.0) is True

    def test_restricted_buffer_near_exhausted(self):
        # EXHAUSTED boundary = 95%, buffer 3% → 92–95% is the buffer zone
        assert within_proximity_buffer(93.5, "RESTRICTED", buffer_pct=3.0) is True

    def test_restricted_below_buffer_not_triggered(self):
        assert within_proximity_buffer(91.9, "RESTRICTED", buffer_pct=3.0) is False

    def test_custom_buffer_respected(self):
        assert within_proximity_buffer(68.0, "NORMAL", buffer_pct=5.0) is True
        assert within_proximity_buffer(64.9, "NORMAL", buffer_pct=5.0) is False


# ---------------------------------------------------------------------------
# should_trigger_scrape
# ---------------------------------------------------------------------------


class TestShouldTriggerScrape:
    def _base_ts(self) -> float:
        """A past timestamp — 10 minutes ago."""
        return time.time() - 600

    def test_triggers_when_cadence_elapsed(self):
        old_ts = time.time() - 400  # NORMAL cadence is 300s; 400s > 300s
        assert should_trigger_scrape("NORMAL", old_ts, 0) is True

    def test_does_not_trigger_before_cadence(self):
        recent_ts = time.time() - 60  # only 60s old; NORMAL cadence is 300s
        assert should_trigger_scrape("NORMAL", recent_ts, 0) is False

    def test_dedup_window_suppresses_trigger(self):
        # Cadence elapsed, but a request was already sent 10s ago (within dedup_window=30)
        old_scrape = time.time() - 400
        recent_request = time.time() - 10
        assert (
            should_trigger_scrape("NORMAL", old_scrape, recent_request, dedup_window_s=30) is False
        )

    def test_dedup_window_expired_allows_trigger(self):
        old_scrape = time.time() - 400
        old_request = time.time() - 60  # 60s > 30s dedup window
        assert should_trigger_scrape("NORMAL", old_scrape, old_request, dedup_window_s=30) is True

    def test_proximity_triggers_even_before_cadence(self):
        recent_scrape = time.time() - 60  # only 60s old; cadence not elapsed
        # But current_pct=68.5% is within 3% of CAUTIOUS boundary (70%)
        assert (
            should_trigger_scrape(
                "NORMAL", recent_scrape, 0, current_pct=68.5, proximity_buffer_pct=3.0
            )
            is True
        )

    def test_no_proximity_trigger_when_pct_not_near_boundary(self):
        recent_scrape = time.time() - 60
        assert (
            should_trigger_scrape(
                "NORMAL", recent_scrape, 0, current_pct=50.0, proximity_buffer_pct=3.0
            )
            is False
        )

    def test_triggers_when_never_scraped(self):
        # last_scrape_ts=0 means never scraped → should always trigger
        assert should_trigger_scrape("NORMAL", 0, 0) is True

    def test_proximity_suppressed_by_dedup(self):
        # Even if close to boundary, dedup window prevents trigger
        recent_scrape = time.time() - 60
        recent_request = time.time() - 5
        assert (
            should_trigger_scrape(
                "NORMAL",
                recent_scrape,
                recent_request,
                current_pct=68.5,
                dedup_window_s=30,
                proximity_buffer_pct=3.0,
            )
            is False
        )


# ---------------------------------------------------------------------------
# tokens_since_timestamp
# ---------------------------------------------------------------------------


class TestTokensSinceTimestamp:
    def test_returns_zero_for_empty_log(self):
        assert tokens_since_timestamp([], 0) == 0

    def test_sums_entries_at_or_after_ts(self):
        now = time.time()
        log = [
            {"ts": now - 100, "input_tokens": 50, "output_tokens": 25},
            {"ts": now - 50, "input_tokens": 100, "output_tokens": 50},
        ]
        result = tokens_since_timestamp(log, now - 75)
        # Only the second entry (now-50 >= now-75)
        assert result == 150

    def test_includes_entry_at_exactly_since_ts(self):
        ts = 1000.0
        log = [{"ts": ts, "input_tokens": 200, "output_tokens": 100}]
        assert tokens_since_timestamp(log, ts) == 300

    def test_excludes_entries_before_ts(self):
        log = [{"ts": 500.0, "input_tokens": 500, "output_tokens": 500}]
        assert tokens_since_timestamp(log, 501.0) == 0

    def test_missing_ts_treated_as_zero(self):
        # Entries without 'ts' key have ts=0; excluded when since_ts > 0
        log = [{"input_tokens": 100, "output_tokens": 50}]
        assert tokens_since_timestamp(log, 1.0) == 0

    def test_missing_ts_included_when_since_is_zero(self):
        log = [{"input_tokens": 100, "output_tokens": 50}]
        assert tokens_since_timestamp(log, 0) == 150

    def test_missing_token_fields_default_to_zero(self):
        log = [{"ts": 0.0}]
        assert tokens_since_timestamp(log, 0) == 0

    def test_sums_all_when_since_ts_is_zero(self):
        log = [
            {"ts": 100.0, "input_tokens": 50, "output_tokens": 20},
            {"ts": 200.0, "input_tokens": 80, "output_tokens": 30},
        ]
        assert tokens_since_timestamp(log, 0) == 180


# ---------------------------------------------------------------------------
# render_status_line
# ---------------------------------------------------------------------------


class TestRenderStatusLine:
    def test_contains_node_name(self):
        line = render_status_line("gap_analysis", 65.0, "NORMAL")
        assert "gap_analysis" in line

    def test_contains_percentage(self):
        line = render_status_line("gap_analysis", 65.0, "NORMAL")
        assert "65.0" in line

    def test_contains_tier_name(self):
        line = render_status_line("gap_analysis", 65.0, "NORMAL")
        assert "NORMAL" in line

    def test_contains_ansi_green_for_normal(self):
        line = render_status_line("node", 50.0, "NORMAL")
        assert "\033[32m" in line

    def test_contains_ansi_yellow_for_cautious(self):
        line = render_status_line("node", 72.0, "CAUTIOUS")
        assert "\033[33m" in line

    def test_contains_ansi_red_for_restricted(self):
        line = render_status_line("node", 88.0, "RESTRICTED")
        assert "\033[31m" in line

    def test_contains_ansi_magenta_for_exhausted(self):
        line = render_status_line("node", 96.0, "EXHAUSTED")
        assert "\033[35m" in line

    def test_fresh_flag_shown(self):
        line = render_status_line("node", 50.0, "NORMAL", fresh=True)
        assert "[fresh]" in line

    def test_non_fresh_shows_age_and_tokens(self):
        line = render_status_line(
            "node", 50.0, "NORMAL", fresh=False, last_scrape_age_s=120.0, tokens_since_scrape=1000
        )
        assert "120" in line
        assert "1,000tok" in line

    def test_returns_string(self):
        assert isinstance(render_status_line("n", 0.0, "NORMAL"), str)

    def test_contains_reset_code(self):
        line = render_status_line("node", 50.0, "NORMAL")
        assert "\033[0m" in line


# ---------------------------------------------------------------------------
# should_interrupt
# ---------------------------------------------------------------------------


class TestShouldInterrupt:
    def test_ascending_into_restricted_triggers(self):
        assert should_interrupt("RESTRICTED", "NORMAL") is True
        assert should_interrupt("RESTRICTED", "CAUTIOUS") is True

    def test_ascending_into_exhausted_triggers(self):
        assert should_interrupt("EXHAUSTED", "NORMAL") is True
        assert should_interrupt("EXHAUSTED", "RESTRICTED") is True

    def test_ascending_into_cautious_does_not_trigger(self):
        # CAUTIOUS entry is banner-only, no interrupt
        assert should_interrupt("CAUTIOUS", "NORMAL") is False

    def test_descending_tier_does_not_trigger(self):
        # Descending transitions are silent (D9)
        assert should_interrupt("NORMAL", "CAUTIOUS") is False
        assert should_interrupt("CAUTIOUS", "RESTRICTED") is False
        assert should_interrupt("RESTRICTED", "EXHAUSTED") is False  # not descending, ascending
        assert should_interrupt("NORMAL", "RESTRICTED") is False  # descending
        assert should_interrupt("CAUTIOUS", "EXHAUSTED") is False  # ascending but... wait

    def test_same_tier_does_not_trigger(self):
        assert should_interrupt("NORMAL", "NORMAL") is False
        assert should_interrupt("RESTRICTED", "RESTRICTED") is False

    def test_descending_from_exhausted_does_not_trigger(self):
        assert should_interrupt("RESTRICTED", "EXHAUSTED") is False

    def test_invalid_tier_returns_false(self):
        assert should_interrupt("UNKNOWN", "NORMAL") is False  # type: ignore[arg-type]
        assert should_interrupt("NORMAL", "UNKNOWN") is False  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# tier_transition_banner
# ---------------------------------------------------------------------------


class TestTierTransitionBanner:
    def test_ascending_banner_contains_from_and_to(self):
        banner = tier_transition_banner("NORMAL", "CAUTIOUS")
        assert "NORMAL" in banner
        assert "CAUTIOUS" in banner

    def test_ascending_contains_up_arrow(self):
        banner = tier_transition_banner("NORMAL", "CAUTIOUS")
        assert "▲" in banner

    def test_descending_contains_down_arrow(self):
        banner = tier_transition_banner("RESTRICTED", "CAUTIOUS")
        assert "▼" in banner

    def test_same_tier_returns_empty(self):
        assert tier_transition_banner("NORMAL", "NORMAL") == ""
        assert tier_transition_banner("RESTRICTED", "RESTRICTED") == ""

    def test_ascending_contains_ansi_color_for_target(self):
        # CAUTIOUS = yellow
        banner = tier_transition_banner("NORMAL", "CAUTIOUS")
        assert "\033[33m" in banner

    def test_restricted_ascending_uses_red(self):
        banner = tier_transition_banner("CAUTIOUS", "RESTRICTED")
        assert "\033[31m" in banner

    def test_exhausted_uses_magenta(self):
        banner = tier_transition_banner("RESTRICTED", "EXHAUSTED")
        assert "\033[35m" in banner

    def test_invalid_tier_returns_empty(self):
        assert tier_transition_banner("NORMAL", "UNKNOWN") == ""  # type: ignore[arg-type]
        assert tier_transition_banner("UNKNOWN", "NORMAL") == ""  # type: ignore[arg-type]

    def test_full_cycle_banners_nonempty(self):
        pairs = [
            ("NORMAL", "CAUTIOUS"),
            ("CAUTIOUS", "RESTRICTED"),
            ("RESTRICTED", "EXHAUSTED"),
            ("EXHAUSTED", "RESTRICTED"),
            ("RESTRICTED", "CAUTIOUS"),
            ("CAUTIOUS", "NORMAL"),
        ]
        for from_t, to_t in pairs:
            assert tier_transition_banner(from_t, to_t) != "", (
                f"Expected banner for {from_t}→{to_t}"
            )


# ---------------------------------------------------------------------------
# T-04: NATS scrape trigger + KV reader + preflight checks
# ---------------------------------------------------------------------------
# All NATS calls are mocked at the nats.connect boundary so tests run without
# a live NATS server. The @pytest.mark.slow integration test is excluded from
# the default suite.


def _make_nats_mock(*, connected: bool = True, kv_data: dict | None = None):
    """Build a minimal nats / JetStream / KV mock hierarchy."""
    from unittest.mock import AsyncMock, MagicMock

    mock_nc = AsyncMock()
    mock_nc.close = AsyncMock()
    mock_nc.publish = AsyncMock()
    mock_nc.flush = AsyncMock()

    mock_entry = MagicMock()

    async def fake_kv_get(key):
        data = kv_data or {}
        if key in data:
            import json

            mock_entry.value = json.dumps(data[key]).encode()
            return mock_entry
        raise Exception("KeyNotFoundError")

    mock_kv = AsyncMock()
    mock_kv.get = fake_kv_get

    async def fake_key_value(bucket):
        return mock_kv

    mock_js = AsyncMock()
    mock_js.key_value = fake_key_value
    mock_nc.jetstream = MagicMock(return_value=mock_js)

    return mock_nc


class TestTriggerScrape:
    def test_returns_immediately_without_blocking(self):
        """trigger_scrape() must complete quickly (non-blocking fire-and-forget)."""
        import time
        from unittest.mock import patch

        mock_nc = _make_nats_mock()

        with patch("nats.connect", return_value=mock_nc):
            t0 = time.time()
            trigger_scrape("host-a")
            elapsed = time.time() - t0

        assert elapsed < 5.0

    def test_publishes_to_correct_subject(self):
        """trigger_scrape() publishes to quota.scrape.request.{machine}."""
        import json
        from unittest.mock import patch

        published = []
        mock_nc = _make_nats_mock()

        async def capturing_publish(subject, data):
            published.append((subject, json.loads(data.decode())))

        mock_nc.publish = capturing_publish

        with patch("nats.connect", return_value=mock_nc):
            trigger_scrape("host-a")

        assert len(published) == 1
        assert published[0][0] == "quota.scrape.request.host-a"
        assert "ts" in published[0][1]

    def test_nats_unavailable_does_not_raise(self):
        """NATS connection failure must be silently swallowed."""
        from unittest.mock import patch

        with patch("nats.connect", side_effect=Exception("connection refused")):
            trigger_scrape("host-a")  # must not raise


class TestGetLatestSnapshot:
    def test_returns_snapshot_when_key_exists(self):
        """get_latest_snapshot() returns the KV payload when the key exists."""
        from unittest.mock import patch

        kv_data = {
            "quota.claude.current.host-a": {
                "usage_percent": 65.0,
                "ts": 1_700_000_000.0,
            }
        }
        mock_nc = _make_nats_mock(kv_data=kv_data)

        with patch("nats.connect", return_value=mock_nc):
            result = get_latest_snapshot("host-a")

        assert result is not None
        assert result["usage_percent"] == 65.0

    def test_returns_none_when_key_absent(self):
        """get_latest_snapshot() returns None when the KV key does not exist."""
        from unittest.mock import patch

        mock_nc = _make_nats_mock(kv_data={})

        with patch("nats.connect", return_value=mock_nc):
            result = get_latest_snapshot("host-a")

        assert result is None

    def test_returns_none_when_nats_unavailable(self):
        """NATS connection failure → returns None (never raises)."""
        from unittest.mock import patch

        with patch("nats.connect", side_effect=Exception("connection refused")):
            result = get_latest_snapshot("host-a")

        assert result is None


class TestWaitForScrapeAck:
    def test_returns_snapshot_when_ack_arrives_in_time(self):
        """wait_for_scrape_ack() returns snapshot when ack.scraped_at > last_request_ts."""
        import time
        from unittest.mock import patch

        last_ts = time.time() - 5.0
        ack_ts = time.time()

        kv_data = {
            "quota.scrape.ack.host-a": {"scraped_at": ack_ts},
            "quota.claude.current.host-a": {"usage_percent": 70.0, "ts": ack_ts},
        }
        mock_nc = _make_nats_mock(kv_data=kv_data)

        with patch("nats.connect", return_value=mock_nc):
            result = wait_for_scrape_ack("host-a", last_ts, timeout_s=10, poll_interval_s=0.01)

        assert result["usage_percent"] == 70.0

    def test_raises_scrape_miss_error_on_timeout(self):
        """wait_for_scrape_ack() raises ScrapeMissError when ack doesn't arrive."""
        import time
        from unittest.mock import patch

        last_ts = time.time()

        # Ack timestamp is OLDER than last_request_ts → stale, never fresh
        old_ack_ts = last_ts - 100.0
        kv_data = {"quota.scrape.ack.host-a": {"scraped_at": old_ack_ts}}
        mock_nc = _make_nats_mock(kv_data=kv_data)

        with patch("nats.connect", return_value=mock_nc), pytest.raises(ScrapeMissError):
            wait_for_scrape_ack("host-a", last_ts, timeout_s=1, poll_interval_s=0.05)

    def test_raises_scrape_miss_when_nats_unavailable(self):
        """wait_for_scrape_ack() raises ScrapeMissError when NATS is down."""
        import time
        from unittest.mock import patch

        with patch("nats.connect", side_effect=Exception("refused")):
            with pytest.raises(ScrapeMissError):
                wait_for_scrape_ack("host-a", time.time(), timeout_s=1, poll_interval_s=0.05)


class TestRunPreflightChecks:
    def _fresh_snapshot(self):
        import time

        return {"usage_percent": 60.0, "ts": time.time()}

    def _fresh_heartbeat(self):
        import time

        return {"ts": time.time()}

    def test_raises_preflight_error_when_nats_unreachable(self):
        """NATS connection failure raises PreflightError with descriptive message."""
        from unittest.mock import patch

        with patch("nats.connect", side_effect=Exception("connection refused")):
            with pytest.raises(PreflightError, match="NATS unreachable"):
                run_preflight_checks("host-a")

    def test_raises_preflight_error_when_heartbeat_absent(self):
        """Absent quota_watch heartbeat raises PreflightError naming quota_watch."""
        from unittest.mock import patch

        # NATS reachable but no heartbeat key
        kv_data = {
            "quota.claude.current.host-a": self._fresh_snapshot(),
        }
        mock_nc = _make_nats_mock(kv_data=kv_data)

        with patch("nats.connect", return_value=mock_nc):
            with pytest.raises(PreflightError, match="quota_watch"):
                run_preflight_checks("host-a")

    def test_raises_preflight_error_when_heartbeat_stale(self):
        """Stale heartbeat (>180s) raises PreflightError."""
        import time
        from unittest.mock import patch

        stale_heartbeat = {"ts": time.time() - 200.0}  # 200s old > 180s threshold
        kv_data = {
            "quota_watch.heartbeat.host-a": stale_heartbeat,
            "quota.claude.current.host-a": self._fresh_snapshot(),
        }
        mock_nc = _make_nats_mock(kv_data=kv_data)

        with patch("nats.connect", return_value=mock_nc):
            with pytest.raises(PreflightError, match="stale"):
                run_preflight_checks("host-a")

    def test_returns_snapshot_when_all_checks_pass(self):
        """run_preflight_checks() returns snapshot when NATS + heartbeat + snapshot are fresh."""
        from unittest.mock import patch

        kv_data = {
            "quota_watch.heartbeat.host-a": self._fresh_heartbeat(),
            "quota.claude.current.host-a": self._fresh_snapshot(),
        }
        mock_nc = _make_nats_mock(kv_data=kv_data)

        with patch("nats.connect", return_value=mock_nc):
            result = run_preflight_checks("host-a")

        assert result["usage_percent"] == 60.0

    def test_triggers_initial_scrape_when_snapshot_stale(self):
        """Stale snapshot (>15 min) triggers a sync scrape instead of returning stale data."""
        import time
        from unittest.mock import patch

        stale_ts = time.time() - 1000.0  # >15 min stale
        fresh_ts = time.time()

        stale_snapshot = {"usage_percent": 50.0, "ts": stale_ts}
        fresh_snapshot = {"usage_percent": 72.0, "ts": fresh_ts}

        kv_data = {
            "quota_watch.heartbeat.host-a": self._fresh_heartbeat(),
            "quota.claude.current.host-a": stale_snapshot,
        }
        mock_nc = _make_nats_mock(kv_data=kv_data)

        with (
            patch("nats.connect", return_value=mock_nc),
            patch("aido.research.quota_monitor.trigger_scrape") as mock_trigger,
            patch(
                "aido.research.quota_monitor.wait_for_scrape_ack",
                return_value=fresh_snapshot,
            ) as mock_ack,
        ):
            result = run_preflight_checks("host-a")

        mock_trigger.assert_called_once_with("host-a", None)
        mock_ack.assert_called_once()
        assert result["usage_percent"] == 72.0

    def test_no_import_from_ai_cli_utils(self):
        """quota_monitor.py must not import from ai_cli (ai-cli-utils)."""
        import ast
        from pathlib import Path

        src = Path(__file__).parent.parent / "src/aido/research/quota_monitor.py"
        tree = ast.parse(src.read_text())
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                if isinstance(node, ast.ImportFrom) and node.module:
                    assert not node.module.startswith("ai_cli"), (
                        f"Forbidden import from ai_cli at line {node.lineno}"
                    )
                for alias in getattr(node, "names", []):
                    assert not alias.name.startswith("ai_cli"), (
                        f"Forbidden import ai_cli at line {node.lineno}"
                    )


# ---------------------------------------------------------------------------
# T-05: handle_interrupt_response
# ---------------------------------------------------------------------------


class TestHandleInterruptResponse:
    def test_wrap_up_sets_converged_and_reason(self):
        result = handle_interrupt_response("wrap_up", current_tier="RESTRICTED")
        assert result["converged"] is True
        assert result["early_exit_reason"] == "quota_restricted"

    def test_wrap_up_via_dict(self):
        result = handle_interrupt_response({"option": "wrap_up"}, current_tier="EXHAUSTED")
        assert result["converged"] is True

    def test_downgrade_returns_config_overrides(self):
        result = handle_interrupt_response("downgrade", current_tier="RESTRICTED")
        assert "config_overrides" in result
        overrides = result["config_overrides"]
        assert overrides.get("moa_enabled") is False
        assert overrides.get("extensions_enabled") is False
        assert overrides.get("adversarial_model") == "gemini-flash"

    def test_downgrade_returns_copy_of_defaults(self):
        r1 = handle_interrupt_response("downgrade", current_tier="RESTRICTED")
        r2 = handle_interrupt_response("downgrade", current_tier="RESTRICTED")
        r1["config_overrides"]["moa_enabled"] = True
        assert r2["config_overrides"]["moa_enabled"] is False

    def test_continue_sets_quota_acknowledged_tier(self):
        result = handle_interrupt_response("continue", current_tier="RESTRICTED")
        assert result["quota_acknowledged_tier"] == "RESTRICTED"

    def test_continue_exhausted_tier(self):
        result = handle_interrupt_response("continue", current_tier="EXHAUSTED")
        assert result["quota_acknowledged_tier"] == "EXHAUSTED"

    def test_abort_raises_quota_abort_error(self):
        with pytest.raises(QuotaAbortError):
            handle_interrupt_response("abort", current_tier="RESTRICTED")

    def test_abort_via_dict_raises(self):
        with pytest.raises(QuotaAbortError):
            handle_interrupt_response({"option": "abort"}, current_tier="EXHAUSTED")

    def test_edit_config_known_field_inline(self):
        result = handle_interrupt_response(
            {"option": "edit_config", "edit_field": "moa_enabled", "edit_value": False},
            current_tier="RESTRICTED",
        )
        assert result.get("config_overrides") == {"moa_enabled": False}

    def test_edit_config_unknown_field_returns_empty(self):
        result = handle_interrupt_response(
            {"option": "edit_config", "edit_field": "unknown_field", "edit_value": 99},
            current_tier="RESTRICTED",
        )
        assert result == {}

    def test_edit_config_whitelist_completeness(self):
        expected = {
            "adversarial_model",
            "moa_enabled",
            "gap_analysis_enabled",
            "max_rounds",
            "extensions_enabled",
        }
        assert expected == _EDIT_CONFIG_WHITELIST

    def test_edit_config_sub_interrupt_chains(self):
        """edit_config with no inline field/value fires secondary interrupts."""
        from unittest.mock import patch

        interrupt_calls = []

        def fake_interrupt(payload):
            interrupt_calls.append(payload)
            if payload.get("type") == "edit_config_field":
                return "moa_enabled"
            return False  # value for moa_enabled

        with patch("langgraph.types.interrupt", side_effect=fake_interrupt):
            result = handle_interrupt_response(
                {"option": "edit_config"},
                current_tier="RESTRICTED",
            )

        assert result.get("config_overrides") == {"moa_enabled": False}
        assert len(interrupt_calls) == 2
        assert interrupt_calls[0]["type"] == "edit_config_field"
        assert interrupt_calls[1]["type"] == "edit_config_value"

    def test_unknown_option_returns_empty(self):
        result = handle_interrupt_response("fly_away", current_tier="RESTRICTED")
        assert result == {}

    def test_downgrade_defaults_match_spec(self):
        assert _DOWNGRADE_DEFAULTS == {
            "adversarial_model": "gemini-flash",
            "moa_enabled": False,
            "extensions_enabled": False,
        }


# ---------------------------------------------------------------------------
# T-05: handle_scrape_miss
# ---------------------------------------------------------------------------


class TestHandleScrapeMiss:
    def test_retry_scrape_success(self):
        """retry_scrape triggers new scrape and returns snapshot on ack."""
        from unittest.mock import patch

        snapshot = {"pct": 72.0, "scraped_at": time.time(), "weekly_cap_tokens": 1_000_000}

        def fake_interrupt(payload):
            return "retry_scrape"

        with (
            patch("aido.research.quota_monitor.trigger_scrape") as mock_trigger,
            patch("aido.research.quota_monitor.wait_for_scrape_ack", return_value=snapshot),
            patch("langgraph.types.interrupt", side_effect=fake_interrupt),
        ):
            result = handle_scrape_miss("test-machine")

        assert result["last_quota_snapshot"] == snapshot
        assert "last_scrape_request_ts" in result
        mock_trigger.assert_called_once_with("test-machine", None)

    def test_retry_scrape_second_timeout_re_presents_menu(self):
        """retry_scrape → second ScrapeMissError → menu shown again → disable_monitoring."""
        from unittest.mock import patch

        calls = []

        def fake_interrupt(payload):
            calls.append(payload.get("type"))
            if len(calls) == 1:
                return "retry_scrape"  # first: retry
            return "disable_monitoring"  # second: give up

        with (
            patch("aido.research.quota_monitor.trigger_scrape"),
            patch(
                "aido.research.quota_monitor.wait_for_scrape_ack",
                side_effect=ScrapeMissError("timeout"),
            ),
            patch("langgraph.types.interrupt", side_effect=fake_interrupt),
        ):
            result = handle_scrape_miss("test-machine")

        # Menu presented twice (retry_scrape then disable_monitoring)
        assert calls.count("scrape_miss") == 2
        assert result == {"quota_monitor_enabled": False}

    def test_enter_manually_with_pct_in_response(self):
        """enter_manually with manual_pct in response dict creates manual snapshot."""
        from unittest.mock import patch

        def fake_interrupt(payload):
            return {"option": "enter_manually", "manual_pct": 78.5}

        with patch("langgraph.types.interrupt", side_effect=fake_interrupt):
            result = handle_scrape_miss("test-machine")

        snap = result["last_quota_snapshot"]
        assert snap["pct"] == 78.5
        assert snap["manual"] is True
        assert snap["weekly_cap_tokens"] == 0

    def test_disable_monitoring_returns_enabled_false(self):
        from unittest.mock import patch

        def fake_interrupt(payload):
            return "disable_monitoring"

        with patch("langgraph.types.interrupt", side_effect=fake_interrupt):
            result = handle_scrape_miss("test-machine")

        assert result == {"quota_monitor_enabled": False}

    def test_abort_raises_quota_abort_error(self):
        from unittest.mock import patch

        def fake_interrupt(payload):
            return "abort"

        with patch("langgraph.types.interrupt", side_effect=fake_interrupt):
            with pytest.raises(QuotaAbortError):
                handle_scrape_miss("test-machine")
