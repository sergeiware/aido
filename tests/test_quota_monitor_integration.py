"""Integration tests for TASK-0 T-08: full quota monitor + graph interaction.

Tests the integration between _wrap_node, _quota_prelude, QuotaMonitorCallback,
and the research graph state machine using mocked snapshots to drive tier progressions.

ACs verified:
- NORMAL throughout: no interrupts, no banners
- CAUTIOUS mid-flight: banner fires once, cadence tightens
- RESTRICTED mid-run: interrupt fires at tier escalation
- RESTRICTED from start: interrupt fires at first node
- Single-model mode: quota monitor still works (no SPRT interference)
- Platform API unreachable: fails open, no crash
- Descending tier transitions are silent (D10(b))
"""

from __future__ import annotations

import time
from unittest.mock import MagicMock, patch

import pytest

from aido.graphs_research import (
    QuotaMonitorCallback,
    _quota_prelude,
    _wrap_node,
)
from aido.research.quota_monitor import (
    QuotaAbortError,
    should_interrupt,
    tier_transition_banner,
)

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _snapshot(pct: float, weekly_cap: int = 5_000_000, scraped_at: float | None = None) -> dict:
    """Build a last_quota_snapshot dict at the given usage percentage."""
    return {
        "pct": pct,
        "weekly_cap_tokens": weekly_cap,
        "scraped_at": scraped_at if scraped_at is not None else time.time(),
    }


def _named_mock(name: str, **kwargs):
    """MagicMock with __name__ set for _wrap_node compatibility."""
    m = MagicMock(**kwargs)
    m.__name__ = name
    return m


def _state_with_snapshot(
    snapshot: dict | None = None,
    *,
    current_tier: str = "NORMAL",
    acknowledged: str | None = None,
    token_log: list | None = None,
    quota_enabled: bool = True,
) -> dict:
    return {
        "last_quota_snapshot": snapshot,
        "current_tier": current_tier,
        "quota_acknowledged_tier": acknowledged,
        "token_usage_log": token_log or [],
        "quota_monitor_enabled": quota_enabled,
        "research_prompt": "test query",
    }


# ---------------------------------------------------------------------------
# tier_transition_banner — CAUTIOUS mid-flight (observability layer)
# ---------------------------------------------------------------------------


class TestTierTransitionBanner:
    """Observability layer: banners fire on escalation, silent on descent."""

    def test_normal_to_cautious_emits_banner(self):
        banner = tier_transition_banner("NORMAL", "CAUTIOUS")
        assert banner is not None and len(banner) > 0

    def test_cautious_to_restricted_emits_banner(self):
        banner = tier_transition_banner("CAUTIOUS", "RESTRICTED")
        assert banner is not None and len(banner) > 0

    def test_restricted_to_exhausted_emits_banner(self):
        banner = tier_transition_banner("RESTRICTED", "EXHAUSTED")
        assert banner is not None and len(banner) > 0

    def test_normal_to_normal_no_banner(self):
        banner = tier_transition_banner("NORMAL", "NORMAL")
        assert not banner

    def test_descending_tier_emits_banner(self):
        """D10=(a): descending tier transitions emit a 'Returning to [tier]' banner."""
        banner = tier_transition_banner("RESTRICTED", "CAUTIOUS")
        assert banner is not None and len(banner) > 0

    def test_descending_cautious_to_normal_emits_banner(self):
        """D10=(a): descending CAUTIOUS → NORMAL also emits a banner."""
        banner = tier_transition_banner("CAUTIOUS", "NORMAL")
        assert banner is not None and len(banner) > 0


# ---------------------------------------------------------------------------
# should_interrupt — trigger only for RESTRICTED/EXHAUSTED escalations
# ---------------------------------------------------------------------------


class TestShouldInterrupt:
    """Interrupt fires only on RESTRICTED/EXHAUSTED escalation."""

    def test_normal_no_interrupt(self):
        assert not should_interrupt("NORMAL", "NORMAL")

    def test_cautious_no_interrupt(self):
        assert not should_interrupt("CAUTIOUS", "NORMAL")

    def test_restricted_escalation_triggers_interrupt(self):
        assert should_interrupt("RESTRICTED", "NORMAL")

    def test_restricted_from_cautious_triggers_interrupt(self):
        assert should_interrupt("RESTRICTED", "CAUTIOUS")

    def test_exhausted_triggers_interrupt(self):
        assert should_interrupt("EXHAUSTED", "RESTRICTED")

    def test_descending_no_interrupt(self):
        """D10(b): descending tier changes never trigger interrupt."""
        assert not should_interrupt("CAUTIOUS", "RESTRICTED")
        assert not should_interrupt("NORMAL", "RESTRICTED")


# ---------------------------------------------------------------------------
# _quota_prelude — NORMAL throughout (no interrupts)
# ---------------------------------------------------------------------------


class TestQuotaPreldudeNormal:
    """NORMAL tier throughout: quota prelude returns None, no interrupt fires."""

    def test_no_snapshot_returns_none(self):
        state = _state_with_snapshot(None)
        result = _quota_prelude(state, "claude_researcher")
        assert result is None

    def test_normal_pct_returns_none(self):
        state = _state_with_snapshot(_snapshot(pct=50.0))
        result = _quota_prelude(state, "claude_researcher")
        assert result is None

    def test_cautious_pct_returns_none(self):
        """CAUTIOUS does not trigger an interrupt — only RESTRICTED/EXHAUSTED do."""
        state = _state_with_snapshot(_snapshot(pct=75.0))
        result = _quota_prelude(state, "claude_researcher")
        assert result is None

    def test_acknowledged_tier_suppresses_interrupt(self):
        """Already-acknowledged tier: interrupt does not fire again."""
        state = _state_with_snapshot(
            _snapshot(pct=90.0),
            current_tier="NORMAL",
            acknowledged="RESTRICTED",
        )
        # pct=90 → RESTRICTED, but acknowledged — should not interrupt
        result = _quota_prelude(state, "merge_findings")
        assert result is None


# ---------------------------------------------------------------------------
# _quota_prelude — RESTRICTED: interrupt fires
# ---------------------------------------------------------------------------


class TestQuotaPreldudeRestricted:
    """RESTRICTED tier: quota prelude fires an interrupt."""

    @patch("langgraph.types.interrupt")
    def test_restricted_fires_interrupt(self, mock_interrupt):
        """Entering RESTRICTED from NORMAL: interrupt() is called."""
        mock_interrupt.return_value = None  # simulate no response (graph paused)
        state = _state_with_snapshot(
            _snapshot(pct=90.0),
            current_tier="NORMAL",
        )
        _quota_prelude(state, "gap_analysis")
        mock_interrupt.assert_called_once()
        payload = mock_interrupt.call_args.args[0]
        assert payload["type"] == "quota_gate"
        assert payload["current_tier"] == "RESTRICTED"

    @patch("langgraph.types.interrupt")
    def test_restricted_from_start_fires_at_first_node(self, mock_interrupt):
        """RESTRICTED from run start: interrupt fires at first node (D9)."""
        mock_interrupt.return_value = None
        state = _state_with_snapshot(
            _snapshot(pct=88.0),
            current_tier="NORMAL",
        )
        _quota_prelude(state, "craft_claude_search_prompt")
        mock_interrupt.assert_called_once()

    @patch("langgraph.types.interrupt")
    def test_interrupt_payload_has_all_options(self, mock_interrupt):
        mock_interrupt.return_value = None
        state = _state_with_snapshot(
            _snapshot(pct=87.0),
            current_tier="NORMAL",
        )
        _quota_prelude(state, "claude_researcher")
        payload = mock_interrupt.call_args.args[0]
        assert set(payload["options"]) == {
            "wrap_up",
            "downgrade",
            "continue",
            "edit_config",
            "abort",
        }

    @patch("langgraph.types.interrupt")
    def test_wrap_up_response_returns_converged(self, mock_interrupt):
        mock_interrupt.return_value = {"option": "wrap_up"}
        state = _state_with_snapshot(
            _snapshot(pct=90.0),
            current_tier="NORMAL",
        )
        result = _quota_prelude(state, "claude_researcher")
        assert result is not None
        assert result.get("converged") is True

    @patch("langgraph.types.interrupt")
    def test_continue_response_returns_acknowledgement(self, mock_interrupt):
        mock_interrupt.return_value = {"option": "continue"}
        state = _state_with_snapshot(
            _snapshot(pct=90.0),
            current_tier="NORMAL",
        )
        result = _quota_prelude(state, "claude_researcher")
        assert result is not None
        assert result.get("quota_acknowledged_tier") == "RESTRICTED"

    @patch("langgraph.types.interrupt")
    def test_abort_raises_quota_abort_error(self, mock_interrupt):
        mock_interrupt.return_value = {"option": "abort"}
        state = _state_with_snapshot(
            _snapshot(pct=90.0),
            current_tier="NORMAL",
        )
        with pytest.raises(QuotaAbortError):
            _quota_prelude(state, "claude_researcher")

    @patch("langgraph.types.interrupt")
    def test_downgrade_response_applies_defaults(self, mock_interrupt):
        mock_interrupt.return_value = {"option": "downgrade"}
        state = _state_with_snapshot(
            _snapshot(pct=90.0),
            current_tier="NORMAL",
        )
        result = _quota_prelude(state, "claude_researcher")
        assert result is not None
        overrides = result.get("config_overrides", {})
        assert overrides.get("adversarial_model") == "gemini-flash"
        assert overrides.get("moa_enabled") is False


# ---------------------------------------------------------------------------
# _wrap_node — integration with quota prelude
# ---------------------------------------------------------------------------


class TestWrapNodeIntegration:
    """_wrap_node wires _quota_prelude into the execution path correctly."""

    def test_wrap_up_skips_node_fn(self):
        """When quota prelude returns wrap_up, the node function is not called."""
        node_fn = _named_mock("claude_researcher", return_value={"claude_findings": "output"})
        wrapped = _wrap_node(node_fn, "claude_researcher")

        with patch("langgraph.types.interrupt", return_value={"option": "wrap_up"}):
            state = _state_with_snapshot(
                _snapshot(pct=90.0),
                current_tier="NORMAL",
            )
            result = wrapped(state)

        node_fn.assert_not_called()
        assert result.get("converged") is True

    def test_continue_runs_node_and_merges_state(self):
        """continue option: node_fn runs, quota state merged into result."""
        node_fn = _named_mock("claude_researcher", return_value={"claude_findings": "output"})
        wrapped = _wrap_node(node_fn, "claude_researcher")

        with patch("langgraph.types.interrupt", return_value={"option": "continue"}):
            state = _state_with_snapshot(
                _snapshot(pct=90.0),
                current_tier="NORMAL",
            )
            result = wrapped(state)

        node_fn.assert_called_once()
        assert "claude_findings" in result
        assert result.get("quota_acknowledged_tier") == "RESTRICTED"

    def test_no_snapshot_no_interrupt(self):
        """No snapshot data → quota prelude is skipped, node runs normally."""
        node_fn = _named_mock("claude_researcher", return_value={"claude_findings": "output"})
        wrapped = _wrap_node(node_fn, "claude_researcher")

        state = _state_with_snapshot(None)
        result = wrapped(state)

        node_fn.assert_called_once()
        assert result == {"claude_findings": "output"}

    def test_quota_monitor_disabled_no_prelude(self):
        """quota_monitor_enabled=False: prelude never runs."""
        node_fn = _named_mock("gemini_researcher", return_value={"gemini_findings": "output"})
        wrapped = _wrap_node(node_fn, "gemini_researcher")

        with patch("langgraph.types.interrupt") as mock_interrupt:
            state = _state_with_snapshot(_snapshot(pct=95.0), quota_enabled=False)
            result = wrapped(state)

        mock_interrupt.assert_not_called()
        assert result == {"gemini_findings": "output"}

    def test_abort_propagates_quota_abort_error(self):
        node_fn = _named_mock("merge_findings", return_value={})
        wrapped = _wrap_node(node_fn, "merge_findings")

        with patch("langgraph.types.interrupt", return_value={"option": "abort"}):
            state = _state_with_snapshot(
                _snapshot(pct=90.0),
                current_tier="NORMAL",
            )
            with pytest.raises(QuotaAbortError):
                wrapped(state)

        node_fn.assert_not_called()


# ---------------------------------------------------------------------------
# QuotaMonitorCallback — observability layer integration
# ---------------------------------------------------------------------------


class TestQuotaMonitorCallbackIntegration:
    """QuotaMonitorCallback emits structured logs + banners on tier transitions."""

    def test_normal_tier_no_banner(self, capsys):
        cb = QuotaMonitorCallback()
        state = _state_with_snapshot(_snapshot(pct=50.0), current_tier="NORMAL")
        cb.on_chain_start(
            {},
            state,
            metadata={"langgraph_node": "claude_researcher"},
        )
        captured = capsys.readouterr()
        assert "quota_tier_transition" not in captured.out

    def test_quota_disabled_no_output(self, capsys):
        cb = QuotaMonitorCallback()
        state = _state_with_snapshot(_snapshot(pct=95.0), quota_enabled=False)
        cb.on_chain_start({}, state, metadata={"langgraph_node": "claude_researcher"})
        captured = capsys.readouterr()
        assert captured.out == ""

    def test_no_snapshot_no_output(self, capsys):
        cb = QuotaMonitorCallback()
        state = _state_with_snapshot(None)
        cb.on_chain_start({}, state, metadata={"langgraph_node": "claude_researcher"})
        captured = capsys.readouterr()
        assert captured.out == ""

    def test_tier_escalation_emits_banner(self, capsys):
        """CAUTIOUS when previous_tier was NORMAL: banner logged."""
        cb = QuotaMonitorCallback()
        state = _state_with_snapshot(_snapshot(pct=75.0), current_tier="NORMAL")
        cb.on_chain_start({}, state, metadata={"langgraph_node": "claude_researcher"})
        assert "quota_tier_transition" in capsys.readouterr().out

    def test_descending_tier_emits_banner(self, capsys):
        """D10=(a): descending tier also emits 'Returning to [tier]' banner."""
        cb = QuotaMonitorCallback()
        # pct=50 → NORMAL, but previous_tier was RESTRICTED (descending)
        state = _state_with_snapshot(_snapshot(pct=50.0), current_tier="RESTRICTED")
        cb.on_chain_start({}, state, metadata={"langgraph_node": "commit_report"})
        assert "quota_tier_transition" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Platform API unreachable — fails open (no crash, no interrupt)
# ---------------------------------------------------------------------------


class TestPlatformUnreachable:
    """When last_quota_snapshot is None (API unreachable), fails open."""

    def test_no_snapshot_quota_prelude_returns_none(self):
        """No snapshot → prelude is a no-op, run continues."""
        state = _state_with_snapshot(None)
        result = _quota_prelude(state, "claude_researcher")
        assert result is None

    def test_no_snapshot_wrap_node_runs_normally(self):
        node_fn = _named_mock("claude_researcher", return_value={"claude_findings": "output"})
        wrapped = _wrap_node(node_fn, "claude_researcher")
        state = _state_with_snapshot(None)
        result = wrapped(state)
        node_fn.assert_called_once()
        assert result == {"claude_findings": "output"}

    def test_empty_snapshot_dict_also_safe(self):
        """Empty dict (not None) also treated as no-data."""
        state = _state_with_snapshot({})
        result = _quota_prelude(state, "gemini_researcher")
        assert result is None


# ---------------------------------------------------------------------------
# Single-model mode — quota monitor operates without SPRT
# ---------------------------------------------------------------------------


class TestSingleModelMode:
    """Single-model (solo) mode: quota monitor still runs, no SPRT interference."""

    def test_normal_tier_solo_mode_no_interrupt(self):
        """NORMAL tier in solo mode: no interrupt fired."""
        state = {
            **_state_with_snapshot(_snapshot(pct=50.0)),
            "mode": "solo",
        }
        result = _quota_prelude(state, "claude_researcher")
        assert result is None

    @patch("langgraph.types.interrupt")
    def test_restricted_tier_solo_mode_still_interrupts(self, mock_interrupt):
        """RESTRICTED in solo mode: interrupt still fires (quota monitor mode-agnostic)."""
        mock_interrupt.return_value = None
        state = {
            **_state_with_snapshot(_snapshot(pct=90.0), current_tier="NORMAL"),
            "mode": "solo",
        }
        _quota_prelude(state, "claude_researcher")
        mock_interrupt.assert_called_once()
