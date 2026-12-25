"""A run that stops at a human gate is recorded as paused, not completed."""

import argparse
from unittest.mock import MagicMock, patch

from tests.test_go_graph import _pause_cmd_go_at_plan_gate, _run_status_and_final_event


def _final_event(thread_id):
    from aido.progress import read_progress

    return [e for e in read_progress(thread_id) if e.get("event_type") == "run_completed"][-1]


def _stub_plan_node(_state, *, invoke=None):
    return {"plan": "1. Do the thing"}


def _run_cmd_implement_to_plan_gate():
    """Run `aido implement` with a stub plan node until it stops at plan_approval."""
    from aido import cli, graphs, run_status_store

    real_build = graphs.build_implement_graph
    args = argparse.Namespace(
        jira="PROJ-000", spec="Add feature", no_branch=True, skip_research=True
    )
    with (
        patch("aido.graphs.plan_node", _stub_plan_node),
        patch("aido.graphs.build_implement_graph", lambda: real_build(invoke=lambda *_a: None)),
        patch("aido.nodes.implement._run_shell", return_value=""),
        patch("aido.cli._preflight_quota_check"),
    ):
        cli.cmd_implement(args)
    return run_status_store.latest_run()["thread_id"]


class TestGateInterruptedRunIsPaused:
    """The run_completed event and run_status row read paused, and terminal reflection waits."""

    def _run_with_reflection_spy(self, run):
        l4 = MagicMock(return_value=[])
        with (
            patch("aido.reflection.should_reflect", return_value=True),
            patch("aido.reflection.run_l4_reflection", l4),
            patch("aido.cli._publish_nats_event"),
            patch("aido.go_graph.check_ai_cli_config"),
        ):
            thread_id = run()
        return thread_id, l4

    def test_go_run_stopped_at_plan_gate_then_it_is_recorded_paused_at_that_gate(self):
        thread_id, l4 = self._run_with_reflection_spy(
            lambda: _pause_cmd_go_at_plan_gate("TEST-GATE-PAUSED")
        )

        row_status, event_status = _run_status_and_final_event(thread_id)
        assert (event_status, row_status) == ("paused", "paused")
        assert _final_event(thread_id)["metadata"]["pause_reason"] == "gate:plan_gate"
        l4.assert_not_called()

    def test_implement_run_stopped_at_plan_approval_then_it_is_recorded_paused_at_that_gate(
        self,
    ):
        thread_id, l4 = self._run_with_reflection_spy(_run_cmd_implement_to_plan_gate)

        row_status, event_status = _run_status_and_final_event(thread_id)
        assert (event_status, row_status) == ("paused", "paused")
        assert _final_event(thread_id)["metadata"]["pause_reason"] == "gate:plan_approval"
        l4.assert_not_called()
