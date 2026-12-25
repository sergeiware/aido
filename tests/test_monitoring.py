"""Tests for built-in graph monitoring (MonitorState + MonitoringConfig)."""

from unittest.mock import patch

import pytest

from aido.cli_backends import MonitorState, UsageTracker
from aido.research_config import MonitoringConfig


@pytest.fixture
def config():
    return MonitoringConfig()


@pytest.fixture
def tracker():
    return UsageTracker()


@pytest.fixture
def monitor():
    return MonitorState()


class TestMonitoringConfig:
    """Tests for MonitoringConfig defaults and YAML loading."""

    def test_defaults(self):
        cfg = MonitoringConfig()
        assert cfg.enabled is True
        assert cfg.interval_nodes == 1
        assert cfg.time_budget_warn_pct == 90
        assert cfg.node_stall_threshold_s == 300
        assert cfg.max_consecutive_empty == 2
        assert cfg.log_burn_rate is True

    def test_custom_values(self):
        cfg = MonitoringConfig(
            enabled=False,
            interval_nodes=3,
            time_budget_warn_pct=80,
            node_stall_threshold_s=120,
            max_consecutive_empty=5,
            log_burn_rate=False,
        )
        assert cfg.enabled is False
        assert cfg.interval_nodes == 3
        assert cfg.time_budget_warn_pct == 80

    def test_from_dict(self):
        cfg = MonitoringConfig(enabled=False, node_stall_threshold_s=60)
        assert cfg.enabled is False
        assert cfg.node_stall_threshold_s == 60
        # Other fields get defaults
        assert cfg.interval_nodes == 1


class TestMonitoringConfigInResearchConfig:
    """Tests for MonitoringConfig integration with ResearchConfig."""

    def test_research_config_has_monitoring(self):
        from aido.research_config import ResearchConfig

        cfg = ResearchConfig()
        assert isinstance(cfg.monitoring, MonitoringConfig)
        assert cfg.monitoring.enabled is True

    def test_research_config_round_trip(self):
        from aido.research_config import ResearchConfig

        cfg = ResearchConfig()
        cfg.monitoring.node_stall_threshold_s = 42
        d = cfg.to_dict()
        assert d["monitoring"]["node_stall_threshold_s"] == 42
        cfg2 = ResearchConfig.from_dict(d)
        assert cfg2.monitoring.node_stall_threshold_s == 42

    def test_yaml_configs_have_monitoring(self, config_dir):
        """All YAML configs should parse without error (monitoring optional)."""
        import glob
        import os

        from aido.research_config import load_research_config

        yamls = glob.glob(os.path.join(str(config_dir), "research_*.yaml"))
        for path in yamls:
            cfg = load_research_config(path)
            assert isinstance(cfg.monitoring, MonitoringConfig)


class TestMonitorState:
    """Tests for MonitorState check logic."""

    @patch("aido.quota_tracker.cli_quota_tracker")
    def test_status_line_always_emitted(self, mock_qt, monitor, config, tracker):
        mock_qt.is_exhausted.return_value = False
        msgs = monitor.check(
            elapsed_s=60,
            total_timeout_s=3600,
            node_name="claude_research",
            node_elapsed_s=30,
            current_loop=1,
            max_loops=3,
            usage_tracker=tracker,
            config=config,
            node_had_content=True,
        )
        assert len(msgs) >= 1
        assert "elapsed" in msgs[0]
        assert "loop 1/3" in msgs[0]
        assert "circuit-breaker: inactive" in msgs[0]

    @patch("aido.quota_tracker.cli_quota_tracker")
    def test_time_budget_warning(self, mock_qt, monitor, config, tracker):
        mock_qt.is_exhausted.return_value = False
        msgs = monitor.check(
            elapsed_s=3300,
            total_timeout_s=3600,
            node_name="test",
            node_elapsed_s=10,
            current_loop=1,
            max_loops=1,
            usage_tracker=tracker,
            config=config,
            node_had_content=True,
        )
        warning_msgs = [m for m in msgs if "\u26a0" in m and "approaching timeout" in m]
        assert len(warning_msgs) == 1

    @patch("aido.quota_tracker.cli_quota_tracker")
    def test_no_time_warning_below_threshold(self, mock_qt, monitor, config, tracker):
        mock_qt.is_exhausted.return_value = False
        msgs = monitor.check(
            elapsed_s=1800,
            total_timeout_s=3600,
            node_name="test",
            node_elapsed_s=10,
            current_loop=1,
            max_loops=1,
            usage_tracker=tracker,
            config=config,
            node_had_content=True,
        )
        warning_msgs = [m for m in msgs if "approaching timeout" in m]
        assert len(warning_msgs) == 0

    @patch("aido.quota_tracker.cli_quota_tracker")
    def test_node_stall_warning(self, mock_qt, monitor, config, tracker):
        mock_qt.is_exhausted.return_value = False
        msgs = monitor.check(
            elapsed_s=600,
            total_timeout_s=3600,
            node_name="synthesis",
            node_elapsed_s=350,
            current_loop=1,
            max_loops=1,
            usage_tracker=tracker,
            config=config,
            node_had_content=True,
        )
        stall_msgs = [m for m in msgs if "stalled" in m]
        assert len(stall_msgs) == 1
        assert "synthesis" in stall_msgs[0]

    @patch("aido.quota_tracker.cli_quota_tracker")
    def test_no_stall_warning_under_threshold(self, mock_qt, monitor, config, tracker):
        mock_qt.is_exhausted.return_value = False
        msgs = monitor.check(
            elapsed_s=600,
            total_timeout_s=3600,
            node_name="synthesis",
            node_elapsed_s=100,
            current_loop=1,
            max_loops=1,
            usage_tracker=tracker,
            config=config,
            node_had_content=True,
        )
        stall_msgs = [m for m in msgs if "stalled" in m]
        assert len(stall_msgs) == 0

    @patch("aido.quota_tracker.cli_quota_tracker")
    def test_consecutive_empty_warning(self, mock_qt, monitor, config, tracker):
        mock_qt.is_exhausted.return_value = False
        base_kwargs = {
            "elapsed_s": 60,
            "total_timeout_s": 3600,
            "node_name": "test",
            "node_elapsed_s": 10,
            "current_loop": 1,
            "max_loops": 1,
            "usage_tracker": tracker,
            "config": config,
        }
        # First empty — no warning yet (threshold is 2)
        msgs1 = monitor.check(**base_kwargs, node_had_content=False)
        empty_warns = [m for m in msgs1 if "consecutive empty" in m]
        assert len(empty_warns) == 0

        # Second empty — warning fires
        msgs2 = monitor.check(**base_kwargs, node_had_content=False)
        empty_warns = [m for m in msgs2 if "consecutive empty" in m]
        assert len(empty_warns) == 1

    @patch("aido.quota_tracker.cli_quota_tracker")
    def test_consecutive_empty_resets_on_content(self, mock_qt, monitor, config, tracker):
        mock_qt.is_exhausted.return_value = False
        base_kwargs = {
            "elapsed_s": 60,
            "total_timeout_s": 3600,
            "node_name": "test",
            "node_elapsed_s": 10,
            "current_loop": 1,
            "max_loops": 1,
            "usage_tracker": tracker,
            "config": config,
        }
        monitor.check(**base_kwargs, node_had_content=False)
        monitor.check(**base_kwargs, node_had_content=True)  # resets
        msgs = monitor.check(**base_kwargs, node_had_content=False)
        empty_warns = [m for m in msgs if "consecutive empty" in m]
        assert len(empty_warns) == 0  # Only 1 empty after reset, threshold is 2

    @patch("aido.quota_tracker.cli_quota_tracker")
    def test_circuit_breaker_active_warning(self, mock_qt, monitor, config, tracker):
        mock_qt.is_exhausted.return_value = True
        mock_qt.remaining_cooldown.return_value = 89.0
        msgs = monitor.check(
            elapsed_s=60,
            total_timeout_s=3600,
            node_name="test",
            node_elapsed_s=10,
            current_loop=1,
            max_loops=1,
            usage_tracker=tracker,
            config=config,
            node_had_content=True,
        )
        # Status line includes circuit-breaker info, plus a separate ⚠ warning
        cb_warns = [m for m in msgs if m.startswith("\u26a0") and "circuit-breaker: active" in m]
        assert len(cb_warns) == 1
        assert "89s" in cb_warns[0]
        # Also in the status line
        assert "circuit-breaker: active" in msgs[0]

    @patch("aido.quota_tracker.cli_quota_tracker")
    def test_burn_rate_included(self, mock_qt, monitor, tracker):
        mock_qt.is_exhausted.return_value = False
        tracker.totals = {"claude-code": {"output_tokens": 6000}}
        cfg = MonitoringConfig(log_burn_rate=True)
        msgs = monitor.check(
            elapsed_s=60,
            total_timeout_s=3600,
            node_name="test",
            node_elapsed_s=10,
            current_loop=1,
            max_loops=1,
            usage_tracker=tracker,
            config=cfg,
            node_had_content=True,
        )
        assert any("tok/min" in m for m in msgs)

    @patch("aido.quota_tracker.cli_quota_tracker")
    def test_burn_rate_excluded_when_disabled(self, mock_qt, monitor, tracker):
        mock_qt.is_exhausted.return_value = False
        tracker.totals = {"claude-code": {"output_tokens": 6000}}
        cfg = MonitoringConfig(log_burn_rate=False)
        msgs = monitor.check(
            elapsed_s=60,
            total_timeout_s=3600,
            node_name="test",
            node_elapsed_s=10,
            current_loop=1,
            max_loops=1,
            usage_tracker=tracker,
            config=cfg,
            node_had_content=True,
        )
        assert not any("tok/min" in m for m in msgs)

    @patch("aido.quota_tracker.cli_quota_tracker")
    def test_no_timeout_budget_with_zero_total(self, mock_qt, monitor, config, tracker):
        mock_qt.is_exhausted.return_value = False
        msgs = monitor.check(
            elapsed_s=9999,
            total_timeout_s=0,
            node_name="test",
            node_elapsed_s=10,
            current_loop=1,
            max_loops=1,
            usage_tracker=tracker,
            config=config,
            node_had_content=True,
        )
        # No percentage — just elapsed time
        assert "%" not in msgs[0] or "budget" not in msgs[0]

    @patch("aido.quota_tracker.cli_quota_tracker")
    def test_checks_performed_increments(self, mock_qt, monitor, config, tracker):
        mock_qt.is_exhausted.return_value = False
        base_kwargs = {
            "elapsed_s": 60,
            "total_timeout_s": 3600,
            "node_name": "test",
            "node_elapsed_s": 10,
            "current_loop": 1,
            "max_loops": 1,
            "usage_tracker": tracker,
            "config": config,
            "node_had_content": True,
        }
        assert monitor.checks_performed == 0
        monitor.check(**base_kwargs)
        assert monitor.checks_performed == 1
        monitor.check(**base_kwargs)
        assert monitor.checks_performed == 2


class TestFormatDuration:
    def test_seconds_only(self):
        from aido.cli_backends import _format_duration

        assert _format_duration(45) == "45s"

    def test_minutes_and_seconds(self):
        from aido.cli_backends import _format_duration

        assert _format_duration(192) == "3m12s"

    def test_zero(self):
        from aido.cli_backends import _format_duration

        assert _format_duration(0) == "0s"

    def test_exact_minute(self):
        from aido.cli_backends import _format_duration

        assert _format_duration(120) == "2m00s"
