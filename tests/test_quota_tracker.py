"""Tests for the global CLI quota tracker."""

import threading
from unittest.mock import patch

from aido.quota_tracker import CLIQuotaTracker, cli_quota_tracker


class TestCLIQuotaTracker:
    """Tests for CLIQuotaTracker."""

    def setup_method(self):
        self.tracker = CLIQuotaTracker()

    def test_initially_not_exhausted(self):
        assert not self.tracker.is_exhausted()

    def test_record_quota_hit_sets_exhausted(self):
        self.tracker.record_quota_hit()
        assert self.tracker.is_exhausted()

    def test_remaining_cooldown_positive_after_hit(self):
        self.tracker.record_quota_hit()
        remaining = self.tracker.remaining_cooldown()
        assert remaining > 0
        assert remaining <= self.tracker._BASE_COOLDOWN_S

    def test_remaining_cooldown_zero_when_not_exhausted(self):
        assert self.tracker.remaining_cooldown() == 0.0

    def test_is_exhausted_returns_false_after_cooldown_expires(self):
        with patch("aido.quota_tracker.time") as mock_time:
            mock_time.time.return_value = 1000.0
            self.tracker.record_quota_hit()
            assert self.tracker.is_exhausted()

            # Advance past cooldown
            mock_time.time.return_value = 1000.0 + self.tracker._BASE_COOLDOWN_S + 1
            assert not self.tracker.is_exhausted()

    def test_progressive_backoff_doubles_cooldown(self):
        with patch("aido.quota_tracker.time") as mock_time:
            mock_time.time.return_value = 1000.0

            # First hit: 120s cooldown
            self.tracker.record_quota_hit()
            cooldown_1 = self.tracker.remaining_cooldown()

            # Second hit: 240s cooldown
            self.tracker.record_quota_hit()
            cooldown_2 = self.tracker.remaining_cooldown()

            assert cooldown_2 > cooldown_1

    def test_cooldown_capped_at_max(self):
        with patch("aido.quota_tracker.time") as mock_time:
            mock_time.time.return_value = 1000.0

            # Hit many times to exceed cap
            for _ in range(20):
                self.tracker.record_quota_hit()

            remaining = self.tracker.remaining_cooldown()
            assert remaining <= self.tracker._MAX_COOLDOWN_S

    def test_record_success_resets_state(self):
        self.tracker.record_quota_hit()
        assert self.tracker.is_exhausted()

        self.tracker.record_success()
        assert not self.tracker.is_exhausted()
        assert self.tracker.remaining_cooldown() == 0.0

    def test_reset_clears_all_state(self):
        self.tracker.record_quota_hit()
        self.tracker.record_quota_hit()
        assert self.tracker.is_exhausted()

        self.tracker.reset()
        assert not self.tracker.is_exhausted()
        assert self.tracker.remaining_cooldown() == 0.0

    def test_thread_safety_concurrent_hits(self):
        errors = []

        def hit_n_times(n):
            try:
                for _ in range(n):
                    self.tracker.record_quota_hit()
            except Exception as e:  # noqa: BLE001 — test thread exception collector
                errors.append(e)

        threads = [threading.Thread(target=hit_n_times, args=(50,)) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        # Should be exhausted after many hits
        assert self.tracker.is_exhausted()


class TestPerFamilyTracking:
    """Tests for per-family quota tracking."""

    def setup_method(self):
        self.tracker = CLIQuotaTracker()

    def test_family_isolation_3x_does_not_block_25(self):
        self.tracker.record_quota_hit("3x")
        assert self.tracker.is_exhausted("3x")
        assert not self.tracker.is_exhausted("2.5")

    def test_family_isolation_25_does_not_block_3x(self):
        self.tracker.record_quota_hit("2.5")
        assert self.tracker.is_exhausted("2.5")
        assert not self.tracker.is_exhausted("3x")

    def test_no_arg_is_exhausted_checks_all(self):
        """Backward compat: is_exhausted() with no args returns True if ANY family exhausted."""
        assert not self.tracker.is_exhausted()
        self.tracker.record_quota_hit("3x")
        assert self.tracker.is_exhausted()  # Any family exhausted

    def test_success_resets_only_specified_family(self):
        self.tracker.record_quota_hit("3x")
        self.tracker.record_quota_hit("2.5")
        assert self.tracker.is_exhausted("3x")
        assert self.tracker.is_exhausted("2.5")

        self.tracker.record_success("3x")
        assert not self.tracker.is_exhausted("3x")
        assert self.tracker.is_exhausted("2.5")  # Still exhausted

    def test_success_no_arg_resets_all(self):
        self.tracker.record_quota_hit("3x")
        self.tracker.record_quota_hit("2.5")
        self.tracker.record_success()
        assert not self.tracker.is_exhausted("3x")
        assert not self.tracker.is_exhausted("2.5")

    def test_progressive_backoff_per_family(self):
        with patch("aido.quota_tracker.time") as mock_time:
            mock_time.time.return_value = 1000.0
            self.tracker.record_quota_hit("3x")
            cooldown_1 = self.tracker.remaining_cooldown("3x")

            self.tracker.record_quota_hit("3x")
            cooldown_2 = self.tracker.remaining_cooldown("3x")
            assert cooldown_2 > cooldown_1

            # 2.5 is independent — first hit should be base cooldown
            self.tracker.record_quota_hit("2.5")
            cooldown_25 = self.tracker.remaining_cooldown("2.5")
            assert cooldown_25 <= self.tracker._BASE_COOLDOWN_S

    def test_pre_seed_exhausted(self):
        self.tracker.pre_seed("3x", exhausted=True)
        assert self.tracker.is_exhausted("3x")
        assert self.tracker.remaining_cooldown("3x") > 0

    def test_pre_seed_not_exhausted(self):
        self.tracker.record_quota_hit("3x")
        assert self.tracker.is_exhausted("3x")
        self.tracker.pre_seed("3x", exhausted=False)
        assert not self.tracker.is_exhausted("3x")

    def test_pre_seed_does_not_affect_other_family(self):
        self.tracker.record_quota_hit("2.5")
        self.tracker.pre_seed("3x", exhausted=True)
        assert self.tracker.is_exhausted("3x")
        assert self.tracker.is_exhausted("2.5")  # Unchanged

    def test_remaining_cooldown_per_family(self):
        self.tracker.record_quota_hit("3x")
        assert self.tracker.remaining_cooldown("3x") > 0
        assert self.tracker.remaining_cooldown("2.5") == 0.0

    def test_remaining_cooldown_no_arg_returns_max(self):
        with patch("aido.quota_tracker.time") as mock_time:
            mock_time.time.return_value = 1000.0
            self.tracker.record_quota_hit("3x")  # 120s cooldown
            self.tracker.record_quota_hit("3x")  # 240s cooldown
            self.tracker.record_quota_hit("2.5")  # 120s cooldown

            total = self.tracker.remaining_cooldown()
            per_3x = self.tracker.remaining_cooldown("3x")
            per_25 = self.tracker.remaining_cooldown("2.5")
            assert total == max(per_3x, per_25)

    def test_unknown_family_not_exhausted(self):
        assert not self.tracker.is_exhausted("unknown")
        assert self.tracker.remaining_cooldown("unknown") == 0.0


class TestModuleSingleton:
    """Tests for the module-level singleton."""

    def setup_method(self):
        cli_quota_tracker.reset()

    def teardown_method(self):
        cli_quota_tracker.reset()

    def test_singleton_exists(self):
        assert cli_quota_tracker is not None
        assert isinstance(cli_quota_tracker, CLIQuotaTracker)

    def test_singleton_initially_not_exhausted(self):
        assert not cli_quota_tracker.is_exhausted()

    def test_singleton_tracks_state(self):
        cli_quota_tracker.record_quota_hit()
        assert cli_quota_tracker.is_exhausted()
        cli_quota_tracker.reset()
        assert not cli_quota_tracker.is_exhausted()
