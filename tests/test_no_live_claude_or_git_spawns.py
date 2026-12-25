"""Regression tests for TASK-0: no live claude CLI or unpatched git shell spawns."""

from __future__ import annotations

import subprocess
from unittest.mock import patch

import pytest


def test_autouse_guard_blocks_live_claude_subprocess_run() -> None:
    with pytest.raises(AssertionError, match="live claude CLI"):
        subprocess.run(
            ["/nonexistent-dir/claude", "--version"],
            capture_output=True,
            text=True,
            check=False,
        )


def test_autouse_guard_blocks_live_claude_subprocess_popen() -> None:
    with pytest.raises(AssertionError, match="live claude CLI"):
        subprocess.Popen(["/nonexistent-dir/claude", "--version"])


def test_implement_research_graph_routing_spawns_no_real_git_subprocesses() -> None:
    from tests.test_implement_research import TestImplementGraphResearchRouting

    spawned: list[object] = []

    def _record(args, *a, **kw):
        spawned.append(args)
        return subprocess.CompletedProcess(args, 1, "", "blocked in test")

    suite = TestImplementGraphResearchRouting()
    with patch("subprocess.run", side_effect=_record):
        suite.test_graph_includes_research_node()
        suite.test_graph_skips_research_when_flagged()
        suite.test_no_branch_flow_includes_research()
    assert spawned == []


def test_fix_research_graph_routing_spawns_no_real_git_subprocesses() -> None:
    from tests.test_fix_research import TestFixGraphResearchRouting

    spawned: list[object] = []

    def _record(args, *a, **kw):
        spawned.append(args)
        return subprocess.CompletedProcess(args, 1, "", "blocked in test")

    suite = TestFixGraphResearchRouting()
    with patch("subprocess.run", side_effect=_record):
        suite.test_fix_graph_runs_research_in_parallel()
    assert spawned == []
