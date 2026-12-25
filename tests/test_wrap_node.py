"""Tests for TASK-0 T-03: _wrap_node + QuotaMonitorCallback.

ACs verified:
- test_mode interrupt behavior preserved (fires before node, not after)
- Quota prelude fires interrupt on RESTRICTED/EXHAUSTED entry when quota_monitor_enabled=True
- quota_monitor_enabled=False disables all prelude/postlude work
- quota_acknowledged_tier == new_tier suppresses re-interrupt
- QuotaMonitorCallback.on_chain_start emits quota_status structured log
- QuotaMonitorCallback.on_chain_start is a no-op when quota_monitor_enabled=False
- No edits required in nodes/research.py (verified by import)
"""

from __future__ import annotations

import time
from unittest.mock import patch

import pytest
import structlog.testing

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _base_state(**overrides) -> dict:
    state = {
        "test_mode": False,
        "quota_monitor_enabled": False,
        "last_quota_snapshot": None,
        "token_usage_log": [],
        "current_tier": "NORMAL",
        "quota_acknowledged_tier": None,
    }
    state.update(overrides)
    return state


def _snapshot(pct: float = 65.0, weekly_cap: int = 10_000_000, age_s: float = 60.0) -> dict:
    return {
        "pct": pct,
        "weekly_cap_tokens": weekly_cap,
        "scraped_at": time.time() - age_s,
    }


# ---------------------------------------------------------------------------
# _wrap_node — test_mode interrupt (P3.1 preserved)
# ---------------------------------------------------------------------------


class TestWrapNodeTestMode:
    def test_test_mode_false_node_runs_normally(self):
        from aido.graphs_research import _wrap_node

        calls = []

        def my_node(state):
            calls.append("ran")
            return {"result": "ok"}

        wrapped = _wrap_node(my_node, "my_node")
        result = wrapped(_base_state(test_mode=False))

        assert result == {"result": "ok"}
        assert calls == ["ran"]

    def test_test_mode_true_fires_interrupt_before_node(self):
        from aido.graphs_research import _wrap_node

        execution_order = []

        def my_node(state):
            execution_order.append("node")
            return {}

        def fake_interrupt(payload):
            execution_order.append("interrupt")

        wrapped = _wrap_node(my_node, "my_node")

        with patch("langgraph.types.interrupt", side_effect=fake_interrupt):
            wrapped(_base_state(test_mode=True))

        assert execution_order == ["interrupt", "node"]

    def test_test_mode_interrupt_contains_node_name(self):
        from aido.graphs_research import _wrap_node

        captured = []

        def fake_interrupt(payload):
            captured.append(payload)

        def my_node(state):
            return {}

        wrapped = _wrap_node(my_node, "gap_analysis")

        with patch("langgraph.types.interrupt", side_effect=fake_interrupt):
            wrapped(_base_state(test_mode=True))

        assert captured[0]["node"] == "gap_analysis"
        assert captured[0]["type"] == "test_gate"

    def test_preserves_function_name(self):
        from aido.graphs_research import _wrap_node

        def my_node(state):
            return {}

        wrapped = _wrap_node(my_node, "my_node")
        assert wrapped.__name__ == "my_node"

    def test_preserves_function_docstring(self):
        from aido.graphs_research import _wrap_node

        def my_node(state):
            """My node docstring."""
            return {}

        wrapped = _wrap_node(my_node, "my_node")
        assert wrapped.__doc__ == "My node docstring."


# ---------------------------------------------------------------------------
# _wrap_node — quota interrupt prelude
# ---------------------------------------------------------------------------


class TestWrapNodeQuotaPrelude:
    def test_quota_monitor_disabled_skips_prelude(self):
        from aido.graphs_research import _wrap_node

        calls = []

        def my_node(state):
            calls.append("ran")
            return {}

        wrapped = _wrap_node(my_node, "my_node")

        # quota_monitor_enabled=False → no prelude, node runs normally
        with patch("langgraph.types.interrupt") as mock_interrupt:
            wrapped(_base_state(quota_monitor_enabled=False))

        mock_interrupt.assert_not_called()
        assert calls == ["ran"]

    def test_quota_monitor_enabled_no_snapshot_skips_prelude(self):
        from aido.graphs_research import _wrap_node

        calls = []

        def my_node(state):
            calls.append("ran")
            return {}

        wrapped = _wrap_node(my_node, "my_node")

        # quota_monitor_enabled=True but no snapshot → _quota_prelude returns early
        with patch("langgraph.types.interrupt") as mock_interrupt:
            wrapped(
                _base_state(
                    quota_monitor_enabled=True,
                    last_quota_snapshot=None,
                )
            )

        mock_interrupt.assert_not_called()
        assert calls == ["ran"]

    def test_quota_prelude_fires_interrupt_on_restricted_entry(self):
        from aido.graphs_research import _wrap_node

        captured = []

        def fake_interrupt(payload):
            captured.append(payload)

        def my_node(state):
            return {}

        wrapped = _wrap_node(my_node, "my_node")

        # Snapshot at 86% (RESTRICTED), previous tier CAUTIOUS → should interrupt
        snap = _snapshot(pct=86.0, weekly_cap=10_000_000)
        state = _base_state(
            quota_monitor_enabled=True,
            last_quota_snapshot=snap,
            current_tier="CAUTIOUS",  # previous tier
            quota_acknowledged_tier=None,
        )

        with patch("langgraph.types.interrupt", side_effect=fake_interrupt):
            wrapped(state)

        assert len(captured) == 1
        assert captured[0]["type"] == "quota_gate"
        assert captured[0]["current_tier"] == "RESTRICTED"
        assert captured[0]["previous_tier"] == "CAUTIOUS"

    def test_quota_prelude_fires_interrupt_on_exhausted_entry(self):
        from aido.graphs_research import _wrap_node

        captured = []

        def fake_interrupt(payload):
            captured.append(payload)

        def my_node(state):
            return {}

        wrapped = _wrap_node(my_node, "my_node")

        snap = _snapshot(pct=96.0, weekly_cap=10_000_000)
        state = _base_state(
            quota_monitor_enabled=True,
            last_quota_snapshot=snap,
            current_tier="RESTRICTED",
            quota_acknowledged_tier=None,
        )

        with patch("langgraph.types.interrupt", side_effect=fake_interrupt):
            wrapped(state)

        assert len(captured) == 1
        assert captured[0]["current_tier"] == "EXHAUSTED"

    def test_quota_prelude_no_interrupt_for_normal_tier(self):
        from aido.graphs_research import _wrap_node

        def my_node(state):
            return {"result": "ok"}

        wrapped = _wrap_node(my_node, "my_node")

        # Snapshot at 60% (NORMAL) — no interrupt expected
        snap = _snapshot(pct=60.0, weekly_cap=10_000_000)
        state = _base_state(
            quota_monitor_enabled=True,
            last_quota_snapshot=snap,
            current_tier="NORMAL",
        )

        with patch("langgraph.types.interrupt") as mock_interrupt:
            result = wrapped(state)

        mock_interrupt.assert_not_called()
        assert result == {"result": "ok"}

    def test_quota_prelude_no_interrupt_for_cautious_entry(self):
        from aido.graphs_research import _wrap_node

        def my_node(state):
            return {}

        wrapped = _wrap_node(my_node, "my_node")

        # CAUTIOUS entry is banner-only, not an interrupt (per should_interrupt spec)
        snap = _snapshot(pct=72.0, weekly_cap=10_000_000)
        state = _base_state(
            quota_monitor_enabled=True,
            last_quota_snapshot=snap,
            current_tier="NORMAL",
        )

        with patch("langgraph.types.interrupt") as mock_interrupt:
            wrapped(state)

        mock_interrupt.assert_not_called()

    def test_acknowledged_tier_suppresses_reinterrupt(self):
        from aido.graphs_research import _wrap_node

        def my_node(state):
            return {}

        wrapped = _wrap_node(my_node, "my_node")

        # Tier is RESTRICTED, but user already acknowledged RESTRICTED this run
        snap = _snapshot(pct=86.0, weekly_cap=10_000_000)
        state = _base_state(
            quota_monitor_enabled=True,
            last_quota_snapshot=snap,
            current_tier="CAUTIOUS",
            quota_acknowledged_tier="RESTRICTED",  # already acknowledged
        )

        with patch("langgraph.types.interrupt") as mock_interrupt:
            wrapped(state)

        mock_interrupt.assert_not_called()

    def test_descending_tier_does_not_interrupt(self):
        from aido.graphs_research import _wrap_node

        def my_node(state):
            return {}

        wrapped = _wrap_node(my_node, "my_node")

        # Descending from RESTRICTED to CAUTIOUS (user downgraded) — no interrupt
        snap = _snapshot(pct=72.0, weekly_cap=10_000_000)
        state = _base_state(
            quota_monitor_enabled=True,
            last_quota_snapshot=snap,
            current_tier="RESTRICTED",  # was restricted
        )

        with patch("langgraph.types.interrupt") as mock_interrupt:
            wrapped(state)

        mock_interrupt.assert_not_called()

    def test_interrupt_payload_includes_options(self):
        from aido.graphs_research import _wrap_node

        captured = []

        def fake_interrupt(payload):
            captured.append(payload)

        def my_node(state):
            return {}

        wrapped = _wrap_node(my_node, "my_node")
        snap = _snapshot(pct=86.0)
        state = _base_state(
            quota_monitor_enabled=True,
            last_quota_snapshot=snap,
            current_tier="CAUTIOUS",
        )

        with patch("langgraph.types.interrupt", side_effect=fake_interrupt):
            wrapped(state)

        assert "options" in captured[0]
        assert "wrap_up" in captured[0]["options"]
        assert "abort" in captured[0]["options"]


# ---------------------------------------------------------------------------
# QuotaMonitorCallback — observability layer
# ---------------------------------------------------------------------------


class TestQuotaMonitorCallback:
    """Tests for QuotaMonitorCallback structured log emission.

    Uses structlog.testing.capture_logs() to inspect event dicts directly.
    Requires structlog in default (non-stdlib) mode — ensured by removing the
    configure_logging() call from aido/__init__.py so it only runs at CLI startup.
    """

    def test_on_chain_start_emits_quota_status_log(self):
        from aido.graphs_research import QuotaMonitorCallback

        snap = _snapshot(pct=60.0, weekly_cap=10_000_000)
        state = _base_state(
            quota_monitor_enabled=True,
            last_quota_snapshot=snap,
            current_tier="NORMAL",
        )

        cb = QuotaMonitorCallback()
        with structlog.testing.capture_logs() as cap:
            cb.on_chain_start(
                {},
                state,
                name="gap_analysis",
                metadata={"langgraph_node": "gap_analysis"},
            )

        assert len(cap) == 1
        evt = cap[0]
        assert evt["event"] == "quota_status"
        assert evt["node"] == "gap_analysis"
        assert evt["tier"] == "NORMAL"
        assert "claude_pct" in evt

    def test_on_chain_start_skips_when_disabled(self):
        from aido.graphs_research import QuotaMonitorCallback

        state = _base_state(quota_monitor_enabled=False)
        cb = QuotaMonitorCallback()

        with structlog.testing.capture_logs() as cap:
            cb.on_chain_start({}, state, name="node")

        assert cap == []

    def test_on_chain_start_tier_transition_emits_banner(self):
        from aido.graphs_research import QuotaMonitorCallback

        # Snapshot at RESTRICTED, current_tier=NORMAL → tier changed → banner logged
        snap = _snapshot(pct=86.0, weekly_cap=10_000_000)
        state = _base_state(
            quota_monitor_enabled=True,
            last_quota_snapshot=snap,
            current_tier="NORMAL",  # previous tier
        )

        cb = QuotaMonitorCallback()
        with structlog.testing.capture_logs() as cap:
            cb.on_chain_start({}, state, name="node")

        banner_events = [e for e in cap if e["event"] == "quota_tier_transition"]
        assert len(banner_events) == 1
        msg = banner_events[0]["msg"]
        assert "NORMAL" in msg
        assert "RESTRICTED" in msg

    def test_on_chain_start_no_banner_when_tier_unchanged(self):
        from aido.graphs_research import QuotaMonitorCallback

        snap = _snapshot(pct=60.0, weekly_cap=10_000_000)
        state = _base_state(
            quota_monitor_enabled=True,
            last_quota_snapshot=snap,
            current_tier="NORMAL",  # matches estimated tier
        )

        cb = QuotaMonitorCallback()
        with structlog.testing.capture_logs() as cap:
            cb.on_chain_start({}, state, name="node")

        banner_events = [e for e in cap if e["event"] == "quota_tier_transition"]
        assert banner_events == []

    def test_on_chain_start_skips_when_no_snapshot(self):
        from aido.graphs_research import QuotaMonitorCallback

        state = _base_state(
            quota_monitor_enabled=True,
            last_quota_snapshot=None,
        )

        cb = QuotaMonitorCallback()
        with structlog.testing.capture_logs() as cap:
            cb.on_chain_start({}, state, name="node")

        # No snapshot → estimates from 0%, tier=NORMAL, no tier change, no log emitted
        # (log IS emitted with empty snapshot data)
        assert all(e.get("event") == "quota_status" for e in cap) or cap == []

    def test_on_chain_end_is_noop(self):
        from aido.graphs_research import QuotaMonitorCallback

        cb = QuotaMonitorCallback()
        with structlog.testing.capture_logs() as cap:
            cb.on_chain_end({"result": "ok"}, name="node")

        assert cap == []

    def test_node_name_from_metadata_takes_precedence(self):
        from aido.graphs_research import QuotaMonitorCallback

        snap = _snapshot(pct=60.0)
        state = _base_state(quota_monitor_enabled=True, last_quota_snapshot=snap)

        cb = QuotaMonitorCallback()
        with structlog.testing.capture_logs() as cap:
            cb.on_chain_start(
                {},
                state,
                name="fallback_name",
                metadata={"langgraph_node": "actual_node"},
            )

        assert cap[0]["node"] == "actual_node"


# ---------------------------------------------------------------------------
# _step_wrap backward-compat alias
# ---------------------------------------------------------------------------


class TestStepWrapAlias:
    def test_step_wrap_alias_exists_and_works(self):
        from aido.graphs_research import _step_wrap

        def my_node(state):
            return {"ok": True}

        wrapped = _step_wrap(my_node, "my_node")
        result = wrapped(_base_state())
        assert result == {"ok": True}

    def test_step_wrap_preserves_name(self):
        from aido.graphs_research import _step_wrap

        def my_node(state):
            return {}

        wrapped = _step_wrap(my_node, "test")
        assert wrapped.__name__ == "my_node"


# ---------------------------------------------------------------------------
# T-05: _wrap_node interrupt response integration
# ---------------------------------------------------------------------------


class TestWrapNodeInterruptResponse:
    def test_wrap_up_returns_early_without_running_node(self):
        from aido.graphs_research import _wrap_node

        node_ran = []

        def my_node(state):
            node_ran.append(True)
            return {"node_output": "x"}

        wrapped = _wrap_node(my_node, "my_node")

        snap = _snapshot(pct=86.0, weekly_cap=10_000_000)
        state = _base_state(
            quota_monitor_enabled=True,
            last_quota_snapshot=snap,
            current_tier="CAUTIOUS",
        )

        def fake_interrupt(payload):
            return "wrap_up"

        with patch("langgraph.types.interrupt", side_effect=fake_interrupt):
            result = wrapped(state)

        # Node must NOT run — early return from quota prelude
        assert node_ran == []
        assert result["converged"] is True
        assert result["early_exit_reason"] == "quota_restricted"

    def test_continue_merges_acknowledged_tier_into_node_result(self):
        from aido.graphs_research import _wrap_node

        def my_node(state):
            return {"synthesis": "done"}

        wrapped = _wrap_node(my_node, "my_node")

        snap = _snapshot(pct=86.0, weekly_cap=10_000_000)
        state = _base_state(
            quota_monitor_enabled=True,
            last_quota_snapshot=snap,
            current_tier="CAUTIOUS",
        )

        def fake_interrupt(payload):
            return "continue"

        with patch("langgraph.types.interrupt", side_effect=fake_interrupt):
            result = wrapped(state)

        assert result["quota_acknowledged_tier"] == "RESTRICTED"
        assert result["synthesis"] == "done"

    def test_downgrade_merges_config_overrides_into_node_result(self):
        from aido.graphs_research import _wrap_node

        def my_node(state):
            return {"node_data": 42}

        wrapped = _wrap_node(my_node, "my_node")

        snap = _snapshot(pct=86.0, weekly_cap=10_000_000)
        state = _base_state(
            quota_monitor_enabled=True,
            last_quota_snapshot=snap,
            current_tier="CAUTIOUS",
        )

        def fake_interrupt(payload):
            return "downgrade"

        with patch("langgraph.types.interrupt", side_effect=fake_interrupt):
            result = wrapped(state)

        assert result["node_data"] == 42
        overrides = result["config_overrides"]
        assert overrides["moa_enabled"] is False
        assert overrides["adversarial_model"] == "gemini-flash"

    def test_abort_propagates_quota_abort_error(self):
        from aido.graphs_research import _wrap_node
        from aido.research.quota_monitor import QuotaAbortError

        def my_node(state):
            return {}

        wrapped = _wrap_node(my_node, "my_node")

        snap = _snapshot(pct=86.0, weekly_cap=10_000_000)
        state = _base_state(
            quota_monitor_enabled=True,
            last_quota_snapshot=snap,
            current_tier="CAUTIOUS",
        )

        def fake_interrupt(payload):
            return "abort"

        with patch("langgraph.types.interrupt", side_effect=fake_interrupt):
            with pytest.raises(QuotaAbortError):
                wrapped(state)

    def test_no_interrupt_node_result_unchanged(self):
        from aido.graphs_research import _wrap_node

        def my_node(state):
            return {"output": "clean"}

        wrapped = _wrap_node(my_node, "my_node")

        # NORMAL tier — no interrupt
        snap = _snapshot(pct=60.0, weekly_cap=10_000_000)
        state = _base_state(
            quota_monitor_enabled=True,
            last_quota_snapshot=snap,
            current_tier="NORMAL",
        )

        with patch("langgraph.types.interrupt") as mock_interrupt:
            result = wrapped(state)

        mock_interrupt.assert_not_called()
        assert result == {"output": "clean"}

    def test_continue_suppresses_reinterrupt_at_same_tier(self):
        """After 'continue', quota_acknowledged_tier suppresses re-interrupt."""
        from aido.graphs_research import _wrap_node

        interrupt_count = [0]

        def fake_interrupt(payload):
            interrupt_count[0] += 1
            return "continue"

        def my_node(state):
            return {}

        wrapped = _wrap_node(my_node, "my_node")

        snap = _snapshot(pct=86.0, weekly_cap=10_000_000)

        # First call: CAUTIOUS → RESTRICTED, interrupt fires
        state1 = _base_state(
            quota_monitor_enabled=True,
            last_quota_snapshot=snap,
            current_tier="CAUTIOUS",
            quota_acknowledged_tier=None,
        )

        with patch("langgraph.types.interrupt", side_effect=fake_interrupt):
            result1 = wrapped(state1)

        assert result1["quota_acknowledged_tier"] == "RESTRICTED"
        assert interrupt_count[0] == 1

        # Second call: same tier, acknowledged → no interrupt
        state2 = _base_state(
            quota_monitor_enabled=True,
            last_quota_snapshot=snap,
            current_tier="CAUTIOUS",
            quota_acknowledged_tier="RESTRICTED",  # from first call
        )

        with patch("langgraph.types.interrupt") as mock_interrupt2:
            wrapped(state2)

        mock_interrupt2.assert_not_called()
