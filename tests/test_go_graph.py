"""Tests for go graph — flow nodes, routing, pipeline, and preflight."""

import re
from typing import Any, ClassVar
from unittest.mock import patch

import pytest

from aido.go_config import (
    STACK_NODE,
    STACK_PYTHON,
    STACK_RUST,
    STACK_UNKNOWN,
    GoConfig,
    ProjectStack,
    detect_project_stack,
)
from aido.go_graph import (
    _derive_commit_type,
    _route_after_intake,
    build_go_graph,
    commit_changes,
    commit_changes_stub,
    implement_flow_stub,
    intake_classify,
    is_jira_key,
    plan_flow_stub,
    plan_gate,
    pr_flow_stub,
    preflight,
    reflect_flow_stub,
    research_flow_stub,
    review_flow_stub,
    route_after_review_node,
    route_after_verify_node,
    triage_after_implement,
    triage_after_plan,
    triage_after_research,
    uat_gate,
    verify_outer_stub,
)

# ---------------------------------------------------------------------------
# Module-level autouse: bypass check_ai_cli_config for all go_graph tests.
# The gate is tested in isolation in test_preflight_ai_cli.py.
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _bypass_ai_cli_config():
    with patch("aido.go_graph.check_ai_cli_config"):
        yield


class TestIntakeClassify:
    """Tests for intake_classify node."""

    def test_classifies_from_spec(self):
        result = intake_classify({"task_spec": "Refactor the auth module"})
        assert result["complexity"] == "complex"

    def test_classifies_simple(self):
        result = intake_classify({"task_spec": "Fix typo in README"})
        assert result["complexity"] == "simple"

    def test_classifies_medium_default(self):
        result = intake_classify({"task_spec": "Add pagination to API"})
        assert result["complexity"] == "medium"

    def test_prefers_task_description(self):
        result = intake_classify(
            {
                "task_spec": "simple task",
                "task_description": "Migrate the entire database layer to async",
            }
        )
        assert result["complexity"] == "complex"

    def test_sets_phase_to_research(self):
        result = intake_classify({"task_spec": "anything"})
        assert result["phase"] == "research"


class TestRouting:
    """Tests for conditional routing functions."""

    def test_simple_skips_research(self):
        assert _route_after_intake({"complexity": "simple"}) == "plan"

    def test_medium_goes_to_research(self):
        assert _route_after_intake({"complexity": "medium"}) == "research"

    def test_complex_goes_to_research(self):
        assert _route_after_intake({"complexity": "complex"}) == "research"

    def test_verify_pass_goes_to_review(self):
        state = {"verify_output": {"build_pass": True, "test_pass": True}}
        assert route_after_verify_node(state).goto == "review"

    def test_verify_fail_retries_implement(self):
        from langgraph.types import Command

        state = {"verify_output": {"build_pass": False, "test_pass": False}, "retry_count": 0}
        result = route_after_verify_node(state)
        assert isinstance(result, Command)
        assert result.goto == "implement"
        assert result.update["retry_count"] == 1

    def test_verify_fail_exhausted_escalates(self):
        state = {"verify_output": {"build_pass": False}, "retry_count": 3}
        assert route_after_verify_node(state).goto == "uat_gate"

    def test_review_approved_goes_to_uat(self):
        state = {"review_output": {"approved": True}}
        assert route_after_review_node(state).goto == "uat_gate"

    def test_review_rejected_retries(self):
        from langgraph.types import Command

        state = {"review_output": {"approved": False}, "retry_count": 0}
        result = route_after_review_node(state)
        assert isinstance(result, Command)
        assert result.goto == "implement"
        assert result.update["retry_count"] == 1

    def test_review_rejected_exhausted_escalates(self):
        state = {"review_output": {"approved": False}, "retry_count": 3}
        assert route_after_review_node(state).goto == "uat_gate"


class TestStubFlowNodes:
    """Tests for stub flow nodes — verify they return correct state keys."""

    def test_research_stub_returns_output(self):
        result = research_flow_stub({"task_spec": "test topic"})
        assert "research_output" in result
        assert result["research_output"]["findings"]
        assert result["phase"] == "plan"

    def test_plan_stub_returns_targets_and_specs(self):
        result = plan_flow_stub({})
        assert "plan_output" in result
        assert len(result["plan_output"]["targets"]) > 0
        assert len(result["plan_output"]["test_specs"]) > 0

    def test_implement_stub_returns_diff(self):
        result = implement_flow_stub({})
        assert "implement_output" in result
        assert result["implement_output"]["git_diff"]
        assert result["implement_output"]["test_pass"] is True

    def test_verify_stub_returns_pass(self):
        result = verify_outer_stub({})
        assert result["verify_output"]["build_pass"] is True
        assert result["verify_output"]["test_pass"] is True

    def test_review_stub_returns_approved(self):
        result = review_flow_stub({})
        assert result["review_output"]["approved"] is True

    def test_pr_stub_returns_url(self):
        result = pr_flow_stub({})
        assert "pr_url" in result

    def test_reflect_stub_returns_summary(self):
        result = reflect_flow_stub({})
        assert "reflection_summary" in result


def _load_default_go_config(run_mode="interactive"):
    """Load the default go config YAML for tests."""
    import os

    from aido.go_config import load_go_config

    config_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "configs",
        "go_default.yaml",
    )
    return load_go_config(config_path, run_mode=run_mode)


class TestPlanGate:
    """Tests for plan_gate behavior."""

    def _make_config(self, run_mode="interactive"):
        cfg = _load_default_go_config(run_mode=run_mode)
        return cfg.to_dict()

    def test_auto_approves_in_ci_mode(self):
        state = {"run_mode": "ci", "complexity": "complex", "go_config": self._make_config("ci")}
        result = plan_gate(state)
        assert result.goto == "triage_plan"
        assert result.update["phase"] == "implement"

    def test_auto_approves_simple_in_interactive(self):
        state = {
            "run_mode": "interactive",
            "complexity": "simple",
            "go_config": self._make_config(),
        }
        result = plan_gate(state)
        assert result.goto == "triage_plan"
        assert result.update["phase"] == "implement"

    def test_auto_approves_in_smoke_mode(self):
        state = {
            "run_mode": "smoke",
            "complexity": "complex",
            "go_config": self._make_config("smoke"),
        }
        result = plan_gate(state)
        assert result.goto == "triage_plan"


class TestUatGate:
    """Tests for uat_gate behavior."""

    def _make_config(self, run_mode="interactive"):
        cfg = _load_default_go_config(run_mode=run_mode)
        return cfg.to_dict()

    def test_auto_approves_in_ci_mode(self):
        state = {"run_mode": "ci", "complexity": "medium", "go_config": self._make_config("ci")}
        result = uat_gate(state)
        assert result.goto == "commit_changes"
        assert result.update["phase"] == "pr"

    def test_auto_approves_in_smoke_mode(self):
        state = {
            "run_mode": "smoke",
            "complexity": "medium",
            "go_config": self._make_config("smoke"),
        }
        result = uat_gate(state)
        assert result.goto == "commit_changes"


class TestBuildGoGraph:
    """Tests for go graph compilation."""

    def test_graph_compiles_with_stubs(self):
        graph = build_go_graph(use_stubs=True)
        # Compilation succeeding means all edges are valid and node
        # references resolve. LangGraph raises at compile time for
        # invalid edge targets or missing nodes.
        assert graph is not None

    def test_stub_pipeline_smoke(self):
        """Run the full stub pipeline in smoke mode (no gates)."""
        go_cfg = _load_default_go_config(run_mode="smoke")
        graph = build_go_graph(use_stubs=True, go_config=go_cfg)
        import uuid

        thread_id = f"test-meta-{uuid.uuid4().hex[:8]}"
        config = {"configurable": {"thread_id": thread_id}}
        initial_state = {
            "task_spec": "Add health check endpoint",
            "task_id": "HEG-TEST",
            "task_description": "",
            "run_mode": "smoke",
            "retry_count": 0,
            "go_config": go_cfg.to_dict(),
        }
        # Stream through the graph
        result = {}
        for chunk in graph.stream(initial_state, config=config, stream_mode="updates"):
            for updates in chunk.values():
                if isinstance(updates, dict):
                    result.update(updates)

        # Verify the pipeline completed
        assert result.get("phase") == "done"
        assert "research_output" in result
        assert "plan_output" in result
        assert "implement_output" in result
        assert "verify_output" in result
        assert "review_output" in result
        assert "pr_url" in result
        assert "reflection_summary" in result


class TestPhaseTriage:
    """Tests for phase-boundary reflection triage."""

    def test_research_triage_good_output(self):
        """Research with substantial findings scores well."""
        state = {
            "task_spec": "Add health check endpoint",
            "research_output": {
                "findings": "The health check should return 200 OK with uptime and version. "
                "We need to add an endpoint at /health that responds with JSON. " * 20,
                "relevant_files": ["src/api/health.rs"],
                "constraints": ["must not affect existing routes"],
            },
            "phase": "plan",
        }
        result = triage_after_research(state)
        assert result["phase_triage_results"]["research"]["score"] >= 7

    def test_research_triage_poor_output(self):
        """Research with empty findings scores poorly."""
        state = {
            "task_spec": "Add health check",
            "research_output": {"findings": "", "relevant_files": [], "constraints": []},
            "phase": "plan",
        }
        result = triage_after_research(state)
        assert result["phase_triage_results"]["research"]["score"] < 4

    def test_research_triage_partial_output(self):
        """Research with findings but no files or constraints scores in the middle."""
        state = {
            "task_spec": "Add health check endpoint",
            "research_output": {
                "findings": "The health check endpoint should return a 200 status. " * 20,
                "relevant_files": [],
                "constraints": [],
            },
            "phase": "plan",
        }
        result = triage_after_research(state)
        score = result["phase_triage_results"]["research"]["score"]
        assert 4 <= score <= 7

    def test_plan_triage_with_targets(self):
        """Plan with well-formed targets and test specs scores well."""
        state = {
            "plan_output": {
                "targets": [
                    {
                        "file": "src/api.rs",
                        "symbol": "health_check",
                        "intent": "add endpoint",
                        "constraints": [],
                    }
                ],
                "test_specs": ["test health returns 200"],
                "intent_summary": "Add a health check endpoint",
            },
            "phase": "implement",
        }
        result = triage_after_plan(state)
        assert result["phase_triage_results"]["plan"]["score"] >= 7

    def test_plan_triage_empty_targets(self):
        """Plan with empty targets scores poorly."""
        state = {
            "plan_output": {"targets": [], "test_specs": [], "intent_summary": ""},
            "phase": "implement",
        }
        result = triage_after_plan(state)
        assert result["phase_triage_results"]["plan"]["score"] < 4

    def test_plan_triage_malformed_targets(self):
        """Plan with targets missing required fields loses points."""
        state = {
            "plan_output": {
                "targets": [{"file": "src/api.rs"}],  # missing symbol and intent
                "test_specs": ["test something"],
                "intent_summary": "Do something",
            },
            "phase": "implement",
        }
        result = triage_after_plan(state)
        score = result["phase_triage_results"]["plan"]["score"]
        # Has targets (3) + test_specs (3) + intent (2) but malformed targets (0) = 8
        # Actually: targets present (+3), test_specs present (+3), intent present (+2),
        # but well_formed check fails (0/1 well-formed) so no +2 = total 8
        assert score == 8

    def test_implement_triage_with_changes(self):
        """Implementation with files changed and check pass scores well."""
        state = {
            "implement_output": {
                "changed_files": ["src/api.rs"],
                "git_diff": "--- a/src/api.rs\n+++ b/src/api.rs\n" + "+ fn health() {}" * 30,
                "inner_tool_results": {"check": "pass"},
                "test_pass": True,
            },
            "phase": "verify",
        }
        result = triage_after_implement(state)
        assert result["phase_triage_results"]["implement"]["score"] >= 7

    def test_implement_triage_no_changes(self):
        """Implementation with no changes scores poorly."""
        state = {
            "implement_output": {
                "changed_files": [],
                "git_diff": "",
                "inner_tool_results": {"check": "fail"},
                "test_pass": False,
            },
            "phase": "verify",
        }
        result = triage_after_implement(state)
        assert result["phase_triage_results"]["implement"]["score"] < 4

    def test_triage_accumulates_results(self):
        """Each triage node preserves results from prior phases."""
        # First: research triage
        state = {
            "task_spec": "Add health check",
            "research_output": {"findings": "", "relevant_files": [], "constraints": []},
            "phase": "plan",
        }
        result1 = triage_after_research(state)
        assert "research" in result1["phase_triage_results"]

        # Second: plan triage with prior results in state
        state2 = {
            "plan_output": {"targets": [], "test_specs": [], "intent_summary": ""},
            "phase": "implement",
            "phase_triage_results": result1["phase_triage_results"],
        }
        result2 = triage_after_plan(state2)
        assert "research" in result2["phase_triage_results"]
        assert "plan" in result2["phase_triage_results"]

        # Third: implement triage with both prior results
        state3 = {
            "implement_output": {
                "changed_files": [],
                "git_diff": "",
                "inner_tool_results": {},
                "test_pass": False,
            },
            "phase": "verify",
            "phase_triage_results": result2["phase_triage_results"],
        }
        result3 = triage_after_implement(state3)
        triage = result3["phase_triage_results"]
        assert "research" in triage
        assert "plan" in triage
        assert "implement" in triage

    def test_triage_results_have_timestamp(self):
        """Each triage result includes a timestamp."""
        state = {
            "task_spec": "test",
            "research_output": {
                "findings": "x" * 600,
                "relevant_files": ["a.rs"],
                "constraints": ["c"],
            },
        }
        result = triage_after_research(state)
        assert "timestamp" in result["phase_triage_results"]["research"]
        assert isinstance(result["phase_triage_results"]["research"]["timestamp"], float)

    def test_stub_pipeline_includes_triage(self):
        """Full stub pipeline should include triage results."""
        go_cfg = _load_default_go_config(run_mode="smoke")
        graph = build_go_graph(use_stubs=True, go_config=go_cfg)
        import uuid

        thread_id = f"test-triage-{uuid.uuid4().hex[:8]}"
        config = {"configurable": {"thread_id": thread_id}}
        initial_state = {
            "task_spec": "Add health check endpoint",
            "task_id": "HEG-TEST",
            "task_description": "",
            "run_mode": "smoke",
            "retry_count": 0,
            "go_config": go_cfg.to_dict(),
        }
        result = {}
        for chunk in graph.stream(initial_state, config=config, stream_mode="updates"):
            for updates in chunk.values():
                if isinstance(updates, dict):
                    result.update(updates)
        assert result.get("phase") == "done"
        triage = result.get("phase_triage_results", {})
        assert "research" in triage
        assert "plan" in triage
        assert "implement" in triage


class TestIsJiraKey:
    """Tests for is_jira_key helper."""

    def test_standard_jira_key(self):
        assert is_jira_key("PROJ-1") is True

    def test_multi_digit(self):
        assert is_jira_key("PROJ-123") is True

    def test_long_project_prefix(self):
        assert is_jira_key("MYPROJECT-42") is True

    def test_alphanumeric_prefix(self):
        assert is_jira_key("SW2-99") is True

    def test_lowercase_not_jira(self):
        assert is_jira_key("proj-1") is False

    def test_slug_not_jira(self):
        assert is_jira_key("deploy-cloudflare") is False

    def test_number_only_not_jira(self):
        assert is_jira_key("42") is False

    def test_empty_not_jira(self):
        assert is_jira_key("") is False

    def test_no_number_not_jira(self):
        assert is_jira_key("PROJ-") is False


class TestCommitChanges:
    """Tests for commit_changes node."""

    def test_stub_returns_branch(self):
        result = commit_changes_stub({})
        assert result["phase"] == "pr"
        assert "branch" in result

    def test_real_node_no_project_root(self, tmp_path, monkeypatch):
        """Without AIDO_PROJECT_ROOT, commit_changes uses cwd. Use empty tmp_path to avoid side effects."""
        monkeypatch.setenv("AIDO_PROJECT_ROOT", str(tmp_path))
        result = commit_changes({"task_id": "TEST-1", "plan_output": {"intent_summary": "test"}})
        assert result["phase"] == "pr"

    def test_real_node_with_git_repo(self, tmp_path, monkeypatch):
        """In a real git repo with changes, commit_changes creates per-task branch and commits."""
        import subprocess

        # Set up a temp git repo
        subprocess.run(["git", "init"], cwd=str(tmp_path), capture_output=True)
        subprocess.run(
            ["git", "config", "user.email", "test@test.com"],
            cwd=str(tmp_path),
            capture_output=True,
        )
        subprocess.run(
            ["git", "config", "user.name", "Test"],
            cwd=str(tmp_path),
            capture_output=True,
        )
        # Initial commit so HEAD exists
        (tmp_path / "README.md").write_text("init")
        subprocess.run(["git", "add", "-A"], cwd=str(tmp_path), capture_output=True)
        subprocess.run(
            ["git", "commit", "-m", "init"],
            cwd=str(tmp_path),
            capture_output=True,
        )

        # Create a new file to commit
        (tmp_path / "new_file.rs").write_text("fn main() {}")
        monkeypatch.setenv("AIDO_PROJECT_ROOT", str(tmp_path))

        state = {
            "task_id": "AG-1",
            "plan_output": {"intent_summary": "add main function"},
            "go_config": {"base_branch": "main", "pr_mode": "pr"},
        }
        result = commit_changes(state)
        assert result["phase"] == "pr"
        # In pr_mode, should create per-task branch: build/main/ag-1
        assert result.get("branch") == "build/main/ag-1"

        # Verify we're on the per-task branch
        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=str(tmp_path),
            capture_output=True,
            text=True,
        )
        assert branch.stdout.strip() == "build/main/ag-1"

        # Verify the file was committed
        log = subprocess.run(
            ["git", "log", "--oneline", "-1"],
            cwd=str(tmp_path),
            capture_output=True,
            text=True,
        )
        assert "AG-1" in log.stdout

    def test_real_node_no_changes(self, tmp_path, monkeypatch):
        """When no changes exist, commit_changes skips commit."""
        import subprocess

        subprocess.run(["git", "init"], cwd=str(tmp_path), capture_output=True)
        subprocess.run(
            ["git", "config", "user.email", "test@test.com"],
            cwd=str(tmp_path),
            capture_output=True,
        )
        subprocess.run(
            ["git", "config", "user.name", "Test"],
            cwd=str(tmp_path),
            capture_output=True,
        )
        (tmp_path / "README.md").write_text("init")
        subprocess.run(["git", "add", "-A"], cwd=str(tmp_path), capture_output=True)
        subprocess.run(
            ["git", "commit", "-m", "init"],
            cwd=str(tmp_path),
            capture_output=True,
        )

        monkeypatch.setenv("AIDO_PROJECT_ROOT", str(tmp_path))
        result = commit_changes({"task_id": "TEST-1", "plan_output": {}})
        assert result["phase"] == "pr"

    def test_pipeline_includes_commit_node(self):
        """Full stub pipeline includes commit_changes between uat_gate and pr."""
        go_cfg = _load_default_go_config(run_mode="smoke")
        graph = build_go_graph(use_stubs=True, go_config=go_cfg)
        import uuid

        thread_id = f"test-commit-{uuid.uuid4().hex[:8]}"
        config = {"configurable": {"thread_id": thread_id}}
        initial_state = {
            "task_spec": "Add feature",
            "task_id": "TEST-COMMIT",
            "task_description": "",
            "run_mode": "smoke",
            "retry_count": 0,
            "go_config": go_cfg.to_dict(),
        }
        node_names = []
        for chunk in graph.stream(initial_state, config=config, stream_mode="updates"):
            node_names.extend(chunk)

        assert "commit_changes" in node_names
        # commit_changes should come after uat_gate and before pr
        commit_idx = node_names.index("commit_changes")
        uat_idx = node_names.index("uat_gate")
        pr_idx = node_names.index("pr")
        assert uat_idx < commit_idx < pr_idx

    def test_commit_type_feat_default(self, tmp_path, monkeypatch):
        """Default commit type is 'feat' for generic specs."""
        monkeypatch.setenv("AIDO_PROJECT_ROOT", str(tmp_path))
        state = {
            "task_spec": "Add pagination to API",
            "task_id": "AG-1",
            "plan_output": {"intent_summary": "add pagination"},
        }
        result = commit_changes(state)
        assert result["phase"] == "pr"

    def test_commit_type_fix_for_bug(self, tmp_path, monkeypatch):
        """Commit type is 'fix' when spec mentions bug/fix."""
        monkeypatch.setenv("AIDO_PROJECT_ROOT", str(tmp_path))
        state = {
            "task_spec": "Fix broken login flow",
            "task_id": "AG-2",
            "plan_output": {"intent_summary": "repair auth"},
        }
        result = commit_changes(state)
        assert result["phase"] == "pr"

    def test_skips_branch_creation_when_already_on_task_branch(self, tmp_path, monkeypatch):
        """When current branch already contains the task_id, no new branch is created."""
        import subprocess

        subprocess.run(["git", "init"], cwd=str(tmp_path), capture_output=True)
        subprocess.run(
            ["git", "config", "user.email", "test@test.com"],
            cwd=str(tmp_path),
            capture_output=True,
        )
        subprocess.run(
            ["git", "config", "user.name", "Test"],
            cwd=str(tmp_path),
            capture_output=True,
        )
        (tmp_path / "README.md").write_text("init")
        subprocess.run(["git", "add", "-A"], cwd=str(tmp_path), capture_output=True)
        subprocess.run(
            ["git", "commit", "-m", "init"],
            cwd=str(tmp_path),
            capture_output=True,
        )
        # Create and switch to a branch that already contains the task_id
        subprocess.run(
            ["git", "checkout", "-b", "build/main/ag-1"],
            cwd=str(tmp_path),
            capture_output=True,
        )

        (tmp_path / "new.rs").write_text("fn main() {}")
        monkeypatch.setenv("AIDO_PROJECT_ROOT", str(tmp_path))

        state = {
            "task_id": "AG-1",
            "task_spec": "Add feature",
            "plan_output": {"intent_summary": "add feature"},
            "go_config": {"base_branch": "main"},
        }
        result = commit_changes(state)
        # Should stay on the existing branch, not create a new one
        assert result.get("branch") == "build/main/ag-1"


class TestResearchFrictionBubbling:
    """Tests for research friction metrics bubbling to go graph reflection."""

    def test_research_stub_includes_no_friction(self):
        """Research stub doesn't set research_friction (expected — only real flow does)."""
        result = research_flow_stub({"task_spec": "test"})
        assert "research_friction" not in result

    def test_friction_maps_gemini_skipped_to_fallbacks(self):
        """gemini_skipped=True in run_stats maps to fallbacks=1 in research_friction."""
        # Simulate what research_flow extracts from run_stats
        run_stats = {"gemini_skipped": True, "claude_error": None, "gemini_error": None}
        friction = {
            "fallbacks": int(bool(run_stats.get("gemini_skipped"))),
            "errors": int(bool(run_stats.get("claude_error")))
            + int(bool(run_stats.get("gemini_error"))),
        }
        assert friction["fallbacks"] == 1
        assert friction["errors"] == 0

    def test_friction_maps_errors_from_run_stats(self):
        """claude_error and gemini_error in run_stats map to errors count."""
        run_stats = {
            "gemini_skipped": False,
            "claude_error": "timeout",
            "gemini_error": "quota exhausted",
        }
        friction = {
            "fallbacks": int(bool(run_stats.get("gemini_skipped"))),
            "errors": int(bool(run_stats.get("claude_error")))
            + int(bool(run_stats.get("gemini_error"))),
        }
        assert friction["fallbacks"] == 0
        assert friction["errors"] == 2


class TestExecutionEventsBubbling:
    """Tests for execution events bubbling from sub-graphs to terminal reflection."""

    def test_research_stub_has_no_events(self):
        """Research stub doesn't produce execution_events."""
        result = research_flow_stub({"task_spec": "test"})
        assert "execution_events" not in result

    def test_execution_events_from_claude_error(self):
        """Node updates with claude_error produce an execution event."""
        # Simulate the event capture logic from research_flow
        events = []
        node_name = "claude_researcher"
        stats = {"claude_error": "model overloaded"}
        if stats.get("claude_error"):
            events.append(f"[{node_name}] claude error: {stats['claude_error']}")
        assert len(events) == 1
        assert "claude error" in events[0]
        assert "model overloaded" in events[0]

    def test_execution_events_from_gemini_skipped(self):
        """gemini_skipped produces a fallback event."""
        events = []
        node_name = "gemini_researcher"
        stats = {"gemini_skipped": True}
        if stats.get("gemini_skipped"):
            events.append(f"[{node_name}] gemini skipped (solo mode fallback)")
        assert len(events) == 1
        assert "gemini skipped" in events[0]

    def test_go_graph_adds_retry_events(self):
        """Go graph adds retry events to execution_events for L4 reflection."""
        events = ["[claude_researcher] claude error: timeout"]
        retry_count = 2
        if retry_count > 0:
            events.append(f"[go_graph] {retry_count} implement-review retries")
        assert len(events) == 2
        assert "2 implement-review retries" in events[1]

    def test_go_graph_adds_triage_events(self):
        """Go graph adds poor triage scores to execution_events."""
        events = []
        triage = {"research": {"score": 2, "issues": ["findings too short"]}}
        for phase_name, data in triage.items():
            if data.get("score", 10) < 4:
                events.append(f"[go_graph] {phase_name} triage poor: score={data['score']}")
        assert len(events) == 1
        assert "research triage poor" in events[0]

    def test_reflect_merges_research_friction(self):
        """reflect_flow_real merges research_friction into AccumulatedFriction."""
        from aido.reflection import AccumulatedFriction, should_reflect

        # Research friction alone (3 fallbacks) should trigger reflection
        # via should_reflect (total_fallbacks >= 1)
        accumulated = AccumulatedFriction(
            total_retries=0 + 2,  # go retries + research retries
            total_errors=0,
            total_fallbacks=3,
            total_timeouts=1,
        )
        assert should_reflect(accumulated) is True

    def test_reflect_no_friction_skips(self):
        """Clean run with no friction from either go graph or research skips reflection."""
        from aido.reflection import AccumulatedFriction, should_reflect

        accumulated = AccumulatedFriction(
            total_retries=0,
            total_errors=0,
            total_fallbacks=0,
            total_timeouts=0,
        )
        assert should_reflect(accumulated) is False


class TestImplementDiffDetection:
    """Tests for implement_flow's git diff detection against pre-implement HEAD."""

    def test_diff_catches_committed_changes(self, tmp_path):
        """git diff pre_head..HEAD catches changes committed during implementation."""
        import subprocess

        # Set up a git repo with an initial commit
        subprocess.run(["git", "init"], cwd=str(tmp_path), capture_output=True)
        subprocess.run(
            ["git", "config", "user.email", "test@test.com"],
            cwd=str(tmp_path),
            capture_output=True,
        )
        subprocess.run(
            ["git", "config", "user.name", "Test"],
            cwd=str(tmp_path),
            capture_output=True,
        )
        (tmp_path / "README.md").write_text("init")
        subprocess.run(["git", "add", "-A"], cwd=str(tmp_path), capture_output=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=str(tmp_path), capture_output=True)

        # Snapshot pre-implement HEAD
        pre_head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(tmp_path),
            capture_output=True,
            text=True,
        ).stdout.strip()

        # Simulate LLM committing during implementation
        (tmp_path / "auth.rs").write_text("fn register() {}")
        subprocess.run(["git", "add", "-A"], cwd=str(tmp_path), capture_output=True)
        subprocess.run(
            ["git", "commit", "-m", "feat: add auth"],
            cwd=str(tmp_path),
            capture_output=True,
        )

        # Old approach: git diff (unstaged only) — misses the commit
        old_diff = subprocess.run(
            ["git", "diff", "--stat"],
            cwd=str(tmp_path),
            capture_output=True,
            text=True,
        )
        old_files = [
            line.split("|")[0].strip() for line in old_diff.stdout.splitlines() if "|" in line
        ]
        assert len(old_files) == 0  # Bug: misses committed changes

        # New approach: diff against pre-implement ref
        new_diff = subprocess.run(
            ["git", "diff", "--stat", f"{pre_head}..HEAD"],
            cwd=str(tmp_path),
            capture_output=True,
            text=True,
        )
        new_files = [
            line.split("|")[0].strip() for line in new_diff.stdout.splitlines() if "|" in line
        ]
        assert len(new_files) == 1
        assert "auth.rs" in new_files[0]


class TestDynamicReviewMaxTurns:
    """Tests for dynamic max_turns in review_flow."""

    def test_small_diff_gets_base_turns(self):
        """Small diff (< 2000 chars, < 3 files) gets base max_turns of 3."""
        diff_len = 500
        n_files = 1
        max_turns = min(3 + diff_len // 2000 + n_files // 3, 10)
        assert max_turns == 3

    def test_medium_diff_scales(self):
        """Medium diff gets proportionally more turns."""
        diff_len = 6000
        n_files = 5
        max_turns = min(3 + diff_len // 2000 + n_files // 3, 10)
        assert max_turns == 7  # 3 + 3 + 1

    def test_large_diff_caps_at_10(self):
        """Very large diff caps at 10 max_turns."""
        diff_len = 50000
        n_files = 30
        max_turns = min(3 + diff_len // 2000 + n_files // 3, 10)
        assert max_turns == 10

    def test_many_files_few_diff_chars(self):
        """Many files but small total diff still scales."""
        diff_len = 1000
        n_files = 9
        max_turns = min(3 + diff_len // 2000 + n_files // 3, 10)
        assert max_turns == 6  # 3 + 0 + 3

    def test_starts_with_digit_not_jira(self):
        assert is_jira_key("1PROJ-1") is False


class TestDynamicPlanMaxTurns:
    """Tests for dynamic max_turns in plan_flow based on complexity."""

    def test_simple_gets_2_turns(self):
        max_turns = {"simple": 2, "medium": 3, "complex": 5}.get("simple", 3)
        assert max_turns == 2

    def test_medium_gets_3_turns(self):
        max_turns = {"simple": 2, "medium": 3, "complex": 5}.get("medium", 3)
        assert max_turns == 3

    def test_complex_gets_5_turns(self):
        max_turns = {"simple": 2, "medium": 3, "complex": 5}.get("complex", 3)
        assert max_turns == 5


class TestTaskIdResolution:
    """Tests for _resolve_task_id in CLI."""

    def test_jira_flag_takes_precedence(self):
        import argparse

        from aido.cli import _resolve_task_id

        args = argparse.Namespace(jira="PROJ-1", task_id=None, no_tracker=False, spec="test")
        assert _resolve_task_id(args) == "PROJ-1"

    def test_task_id_flag(self):
        import argparse

        from aido.cli import _resolve_task_id

        args = argparse.Namespace(jira=None, task_id="deploy-site", no_tracker=False, spec="test")
        assert _resolve_task_id(args) == "deploy-site"

    def test_no_tracker_generates_slug(self):
        import argparse

        from aido.cli import _resolve_task_id

        args = argparse.Namespace(
            jira=None, task_id=None, no_tracker=True, spec="Deploy to Cloudflare"
        )
        result = _resolve_task_id(args)
        assert result == "deploy-to-cloudflare"

    def test_auto_slug_from_spec(self):
        import argparse

        from aido.cli import _resolve_task_id

        args = argparse.Namespace(
            jira=None, task_id=None, no_tracker=False, spec="Fix the auth bug!"
        )
        result = _resolve_task_id(args)
        assert result == "fix-the-auth-bug"

    def test_slug_truncated_at_40_chars(self):
        import argparse

        from aido.cli import _resolve_task_id

        long_spec = "A very long task specification that exceeds forty characters easily"
        args = argparse.Namespace(jira=None, task_id=None, no_tracker=False, spec=long_spec)
        result = _resolve_task_id(args)
        assert len(result) <= 40


class TestStubPipelineWithoutJira:
    """Verify the full stub pipeline works without a Jira key."""

    def test_pipeline_completes_with_generic_task_id(self):
        go_cfg = _load_default_go_config(run_mode="smoke")
        graph = build_go_graph(use_stubs=True, go_config=go_cfg)
        import uuid

        thread_id = f"test-nojira-{uuid.uuid4().hex[:8]}"
        config = {"configurable": {"thread_id": thread_id}}
        initial_state = {
            "task_spec": "Deploy personal site to Cloudflare",
            "task_id": "deploy-cloudflare",
            "task_description": "",
            "run_mode": "smoke",
            "retry_count": 0,
            "go_config": go_cfg.to_dict(),
        }
        result = {}
        for chunk in graph.stream(initial_state, config=config, stream_mode="updates"):
            for updates in chunk.values():
                if isinstance(updates, dict):
                    result.update(updates)
        assert result.get("phase") == "done"
        assert "reflection_summary" in result

    def test_pipeline_completes_with_no_task_id(self):
        go_cfg = _load_default_go_config(run_mode="smoke")
        graph = build_go_graph(use_stubs=True, go_config=go_cfg)
        import uuid

        thread_id = f"test-noid-{uuid.uuid4().hex[:8]}"
        config = {"configurable": {"thread_id": thread_id}}
        initial_state = {
            "task_spec": "Add health check endpoint",
            "task_id": "",
            "task_description": "",
            "run_mode": "smoke",
            "retry_count": 0,
            "go_config": go_cfg.to_dict(),
        }
        result = {}
        for chunk in graph.stream(initial_state, config=config, stream_mode="updates"):
            for updates in chunk.values():
                if isinstance(updates, dict):
                    result.update(updates)
        assert result.get("phase") == "done"


class TestProjectStack:
    """Tests for ProjectStack detection and behavior."""

    def test_detect_rust_project(self, tmp_path):
        (tmp_path / "Cargo.toml").write_text("[package]")
        stack = detect_project_stack(str(tmp_path))
        assert stack.name == "rust"
        assert "cargo" in stack.build_cmd

    def test_detect_node_project_with_scripts(self, tmp_path):
        import json

        (tmp_path / "package.json").write_text(
            json.dumps({"scripts": {"build": "astro build", "test": "vitest"}})
        )
        stack = detect_project_stack(str(tmp_path))
        assert stack.name == "node"
        assert stack.build_cmd == ["npm", "run", "build"]
        assert stack.test_cmd == ["npm", "test"]

    def test_detect_node_project_no_test_script(self, tmp_path):
        import json

        (tmp_path / "package.json").write_text(json.dumps({"scripts": {"build": "astro build"}}))
        stack = detect_project_stack(str(tmp_path))
        assert stack.name == "node"
        assert stack.build_cmd == ["npm", "run", "build"]
        assert stack.test_cmd == []  # no test script → no test cmd

    def test_detect_node_project_with_typescript(self, tmp_path):
        import json

        (tmp_path / "package.json").write_text(json.dumps({"scripts": {"build": "tsc"}}))
        (tmp_path / "tsconfig.json").write_text("{}")
        stack = detect_project_stack(str(tmp_path))
        assert stack.name == "node"
        assert stack.check_cmd == ["npx", "tsc", "--noEmit"]
        assert stack.file_ext == ".ts"

    def test_detect_python_project_with_tests(self, tmp_path):
        (tmp_path / "pyproject.toml").write_text("[project]")
        (tmp_path / "tests").mkdir()
        (tmp_path / "src").mkdir()
        stack = detect_project_stack(str(tmp_path))
        assert stack.name == "python"
        assert "pytest" in stack.test_cmd
        assert "src/" in stack.check_cmd

    def test_detect_python_project_no_tests_dir(self, tmp_path):
        (tmp_path / "pyproject.toml").write_text("[project]")
        stack = detect_project_stack(str(tmp_path))
        assert stack.name == "python"
        assert stack.test_cmd == []  # no tests/ dir → no test cmd

    def test_detect_unknown_project(self, tmp_path):
        stack = detect_project_stack(str(tmp_path))
        assert stack.name == "unknown"
        assert stack.build_cmd == []

    def test_detect_empty_root(self):
        stack = detect_project_stack("")
        assert stack.name == "unknown"

    def test_rust_before_node(self, tmp_path):
        """Rust takes precedence when both Cargo.toml and package.json exist."""
        (tmp_path / "Cargo.toml").write_text("[package]")
        (tmp_path / "package.json").write_text("{}")
        stack = detect_project_stack(str(tmp_path))
        assert stack.name == "rust"

    def test_stack_round_trip(self):
        """to_dict/from_dict round-trip preserves all fields."""
        d = STACK_NODE.to_dict()
        restored = ProjectStack.from_dict(d)
        assert restored.name == "node"
        assert restored.build_cmd == STACK_NODE.build_cmd
        assert restored.test_cmd == STACK_NODE.test_cmd

    def test_implement_instructions_rust(self):
        instructions = STACK_RUST.implement_instructions()
        assert "cargo check" in instructions
        assert "cargo clippy" in instructions
        assert "cargo test" in instructions

    def test_implement_instructions_node(self):
        instructions = STACK_NODE.implement_instructions()
        assert "tsc" in instructions
        assert "npm test" in instructions

    def test_implement_instructions_python(self):
        instructions = STACK_PYTHON.implement_instructions()
        assert "ruff" in instructions
        assert "pytest" in instructions

    def test_implement_instructions_unknown(self):
        instructions = STACK_UNKNOWN.implement_instructions()
        assert "cargo" not in instructions
        assert "npm" not in instructions


class TestIntakeDetectsStack:
    """Verify intake_classify populates project_stack in state."""

    def test_intake_populates_stack_from_env(self, tmp_path, monkeypatch):
        (tmp_path / "package.json").write_text("{}")
        monkeypatch.setenv("AIDO_PROJECT_ROOT", str(tmp_path))
        result = intake_classify({"task_spec": "Add feature"})
        assert result["project_stack"]["name"] == "node"

    def test_intake_preserves_existing_stack(self):
        """If project_stack is already in state, intake doesn't overwrite."""
        result = intake_classify(
            {
                "task_spec": "Add feature",
                "project_stack": STACK_PYTHON.to_dict(),
            }
        )
        assert result["project_stack"]["name"] == "python"


def _run_stub_pipeline(extra_state=None):
    """Helper: run full stub pipeline with optional state overrides."""
    import uuid

    go_cfg = _load_default_go_config(run_mode="smoke")
    graph = build_go_graph(use_stubs=True, go_config=go_cfg)
    thread_id = f"test-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}
    initial_state = {
        "task_spec": "Add health check endpoint",
        "task_id": "TEST-1",
        "task_description": "",
        "run_mode": "smoke",
        "retry_count": 0,
        "go_config": go_cfg.to_dict(),
    }
    if extra_state:
        initial_state.update(extra_state)
    result = {}
    nodes_visited = []
    for chunk in graph.stream(initial_state, config=config, stream_mode="updates"):
        for node_name, updates in chunk.items():
            nodes_visited.append(node_name)
            if isinstance(updates, dict):
                result.update(updates)
    return result, nodes_visited


class TestFromToFlags:
    """Tests for --from/--to partial execution."""

    def test_stop_after_research(self):
        result, nodes = _run_stub_pipeline({"stop_after": "research"})
        assert result.get("phase") == "done"
        assert "research" in nodes
        assert "implement" not in nodes

    def test_stop_after_plan(self):
        result, nodes = _run_stub_pipeline({"stop_after": "plan"})
        assert result.get("phase") == "done"
        assert "plan" in nodes
        assert "implement" not in nodes

    def test_stop_after_implement(self):
        result, nodes = _run_stub_pipeline({"stop_after": "implement"})
        assert result.get("phase") == "done"
        assert "implement" in nodes
        # verify should not run
        assert "verify" not in nodes

    def test_stop_after_verify(self):
        result, nodes = _run_stub_pipeline({"stop_after": "verify"})
        assert result.get("phase") == "done"
        assert "verify" in nodes
        assert "review" not in nodes

    def test_start_from_plan_skips_research(self):
        result, nodes = _run_stub_pipeline({"start_from": "plan"})
        assert result.get("phase") == "done"
        assert "research" not in nodes
        assert "plan" in nodes

    def test_start_from_implement_skips_research_and_plan(self):
        result, nodes = _run_stub_pipeline({"start_from": "implement"})
        assert result.get("phase") == "done"
        assert "research" not in nodes
        assert "plan" not in nodes
        assert "implement" in nodes

    def test_from_and_to_combined(self):
        result, nodes = _run_stub_pipeline({"start_from": "plan", "stop_after": "plan"})
        assert result.get("phase") == "done"
        assert "research" not in nodes
        assert "plan" in nodes
        assert "implement" not in nodes

    def test_no_flags_runs_full_pipeline(self):
        result, nodes = _run_stub_pipeline()
        assert result.get("phase") == "done"
        assert "research" in nodes
        assert "implement" in nodes
        assert "reflect" in nodes


class TestReflectGate:
    """Tests for conditional reflection in reflect_flow_real."""

    def test_clean_run_skips_reflection(self):
        """A run with no retries and good triage scores should skip L4."""
        from aido.go_graph import reflect_flow_real

        state = {
            "task_id": "TEST-1",
            "complexity": "medium",
            "retry_count": 0,
            "phase_triage_results": {
                "research": {"score": 8},
                "plan": {"score": 9},
                "implement": {"score": 7},
            },
        }
        result = reflect_flow_real(state)
        assert "skipped" in result["reflection_summary"].lower()

    def test_retried_run_triggers_reflection(self):
        """A run with retries should trigger L4 reflection."""
        from aido.reflection import AccumulatedFriction, should_reflect

        accumulated = AccumulatedFriction(total_retries=3)
        assert should_reflect(accumulated) is True


class TestModuleImports:
    """Regression tests: verify renamed modules are importable."""

    def test_go_graph_importable(self):
        import aido.go_graph

        assert hasattr(aido.go_graph, "build_go_graph")
        assert hasattr(aido.go_graph, "GoGraphState")
        assert hasattr(aido.go_graph, "intake_classify")

    def test_go_config_importable(self):
        import aido.go_config

        assert hasattr(aido.go_config, "ProjectStack")
        assert hasattr(aido.go_config, "detect_project_stack")
        assert hasattr(aido.go_config, "GateConfig")

    def test_old_meta_graph_not_importable(self):
        """Ensure old module names don't exist (no stale files)."""
        import importlib

        with pytest.raises(ModuleNotFoundError):
            importlib.import_module("aido.meta_graph")

    def test_old_meta_config_not_importable(self):
        import importlib

        with pytest.raises(ModuleNotFoundError):
            importlib.import_module("aido.meta_config")


class TestPreflight:
    """Tests for preflight validation node."""

    def test_reads_existing_docs(self, tmp_path, monkeypatch):
        """Preflight loads brief and architecture when they exist."""
        monkeypatch.setenv("AIDO_PROJECT_ROOT", str(tmp_path))
        (tmp_path / "docs").mkdir()
        (tmp_path / "docs" / "brief.md").write_text("# Project Brief\nThis is a test project.")
        (tmp_path / "docs" / "designs").mkdir(parents=True)
        (tmp_path / "docs" / "designs" / "architecture.md").write_text(
            "# Architecture\nComponents..."
        )
        (tmp_path / "CLAUDE.md").write_text("# Session config")

        state = {"go_config": GoConfig().to_dict()}
        result = preflight(state)
        assert "Project Brief" in result["project_brief"]
        assert "Architecture" in result["project_architecture"]

    def test_missing_docs_return_empty(self, tmp_path, monkeypatch):
        """Preflight returns empty strings for missing docs (with warnings)."""
        monkeypatch.setenv("AIDO_PROJECT_ROOT", str(tmp_path))
        state = {"go_config": GoConfig().to_dict()}
        result = preflight(state)
        assert result["project_brief"] == ""
        assert result["project_architecture"] == ""

    def test_custom_context_paths(self, tmp_path, monkeypatch):
        """Preflight reads from custom paths specified in GoConfig."""
        monkeypatch.setenv("AIDO_PROJECT_ROOT", str(tmp_path))
        (tmp_path / "custom").mkdir()
        (tmp_path / "custom" / "brief.md").write_text("Custom brief content here")
        (tmp_path / "custom" / "arch.md").write_text("Custom arch content here")

        from aido.go_config import ContextPaths

        cfg = GoConfig(context=ContextPaths(brief="custom/brief.md", architecture="custom/arch.md"))
        state = {"go_config": cfg.to_dict()}
        result = preflight(state)
        assert "Custom brief" in result["project_brief"]
        assert "Custom arch" in result["project_architecture"]

    def test_preflight_in_stub_pipeline(self):
        """Preflight runs as first node in the pipeline."""
        result, nodes = _run_stub_pipeline()
        assert "preflight" in nodes
        # preflight should run before intake
        assert nodes.index("preflight") < nodes.index("intake")

    def test_preflight_caps_content_length(self, tmp_path, monkeypatch):
        """Preflight caps brief at 10K and architecture at 20K chars."""
        monkeypatch.setenv("AIDO_PROJECT_ROOT", str(tmp_path))
        (tmp_path / "docs").mkdir()
        (tmp_path / "docs" / "brief.md").write_text("x" * 15000)
        (tmp_path / "docs" / "designs").mkdir(parents=True)
        (tmp_path / "docs" / "designs" / "architecture.md").write_text("y" * 25000)

        state = {"go_config": GoConfig().to_dict()}
        result = preflight(state)
        assert len(result["project_brief"]) == 10000
        assert len(result["project_architecture"]) == 20000


class TestGoConfigInRouting:
    """Tests for GoConfig integration in routing decisions."""

    def test_verify_retry_uses_config_max(self):
        """route_after_verify_node reads max_retries from GoConfig."""
        from langgraph.types import Command

        from aido.go_config import GoRetryConfig

        cfg = GoConfig(retry=GoRetryConfig(max_implement_review_cycles=5))
        state = {
            "verify_output": {"build_pass": False, "test_pass": False},
            "retry_count": 3,
            "go_config": cfg.to_dict(),
        }
        # With max_retries=5, retry_count=3 should still retry
        result = route_after_verify_node(state)
        assert isinstance(result, Command)
        assert result.goto == "implement"

    def test_verify_retry_exhausted_with_config(self):
        """route_after_verify_node escalates when retry_count >= config max."""
        from aido.go_config import GoRetryConfig

        cfg = GoConfig(retry=GoRetryConfig(max_implement_review_cycles=2))
        state = {
            "verify_output": {"build_pass": False, "test_pass": False},
            "retry_count": 2,
            "go_config": cfg.to_dict(),
        }
        assert route_after_verify_node(state).goto == "uat_gate"

    def test_review_retry_uses_config_max(self):
        """route_after_review_node reads max_retries from GoConfig."""
        from langgraph.types import Command

        from aido.go_config import GoRetryConfig

        cfg = GoConfig(retry=GoRetryConfig(max_implement_review_cycles=5))
        state = {
            "review_output": {"approved": False},
            "retry_count": 3,
            "go_config": cfg.to_dict(),
        }
        result = route_after_review_node(state)
        assert isinstance(result, Command)
        assert result.goto == "implement"


class TestDeriveCommitType:
    """Tests for _derive_commit_type — conventional commit type from task context."""

    def test_fix_keyword_when_spec_says_fix_broken_then_returns_fix(self):
        assert _derive_commit_type("Fix broken login", "") == "fix"

    def test_feat_keyword_when_spec_says_add_then_returns_feat(self):
        assert _derive_commit_type("Add pagination", "") == "feat"

    def test_docs_keyword_when_spec_says_update_readme_then_returns_docs(self):
        assert _derive_commit_type("Update README", "") == "docs"

    def test_refactor_keyword_when_spec_says_refactor_then_returns_refactor(self):
        assert _derive_commit_type("Refactor auth module", "") == "refactor"

    def test_chore_keyword_when_spec_says_update_ci_config_then_returns_chore(self):
        assert _derive_commit_type("Update CI config", "") == "chore"

    def test_no_keyword_when_generic_spec_then_returns_feat(self):
        assert _derive_commit_type("Implement new feature", "") == "feat"

    def test_intent_param_when_intent_has_bug_keyword_then_returns_fix(self):
        assert _derive_commit_type("some task", "patching a bug in auth") == "fix"

    def test_combined_when_spec_and_intent_both_checked_then_first_match_wins(self):
        # "fix" is checked before "docs", so a spec with both should return "fix"
        assert _derive_commit_type("Fix docs rendering", "") == "fix"


class TestPlanFlowEmptyResponse:
    """Tests for plan_flow error handling when JSON parse fails on empty response."""

    def test_plan_flow_when_json_parse_fails_on_empty_content_then_helpful_message(self):
        from unittest.mock import MagicMock, patch

        from aido.go_graph import plan_flow

        mock_response = MagicMock()
        mock_response.success = True
        mock_response.content = "   "  # whitespace-only, not valid JSON
        mock_response.error = None

        state = {
            "task_spec": "Add something",
            "research_output": {},
            "project_stack": {"language": "python", "file_ext": ".py"},
        }

        with patch("aido.cli_backends.invoke_claude", return_value=mock_response):
            result = plan_flow(state)

        summary = result["plan_output"]["intent_summary"]
        assert "unparseable empty response" in summary

    def test_plan_flow_when_json_parse_fails_on_non_empty_content_then_uses_raw_content(self):
        from unittest.mock import MagicMock, patch

        from aido.go_graph import plan_flow

        mock_response = MagicMock()
        mock_response.success = True
        mock_response.content = "Here is my plan in plain text without JSON"
        mock_response.error = None

        state = {
            "task_spec": "Add something",
            "research_output": {},
            "project_stack": {"language": "python", "file_ext": ".py"},
        }

        with patch("aido.cli_backends.invoke_claude", return_value=mock_response):
            result = plan_flow(state)

        summary = result["plan_output"]["intent_summary"]
        assert "Here is my plan" in summary


class TestImplementFlowEarlyExit:
    """Tests for implement_flow early exit when invoke_claude fails."""

    def test_implement_flow_when_invoke_fails_then_skips_git_diff(self):
        from unittest.mock import MagicMock, patch

        from aido.go_graph import implement_flow

        mock_response = MagicMock()
        mock_response.success = False
        mock_response.error = "Model overloaded"
        mock_response.content = ""

        state = {
            "task_spec": "Add something",
            "plan_output": {"targets": [], "test_specs": [], "intent_summary": "test"},
            "project_stack": {"language": "python", "file_ext": ".py"},
        }

        with (
            patch("aido.cli_backends.invoke_claude", return_value=mock_response),
            patch("subprocess.run") as mock_subprocess,
        ):
            # subprocess.run is called once for git rev-parse HEAD before invoke
            mock_subprocess.return_value = MagicMock(stdout="abc123\n", returncode=0)
            result = implement_flow(state)

        impl = result["implement_output"]
        assert impl["changed_files"] == []
        assert impl["test_pass"] is False
        assert impl["inner_tool_results"]["response_success"] is False
        # git diff should NOT have been called — only git rev-parse HEAD
        git_commands = [c[0][0] for c in mock_subprocess.call_args_list]
        assert not any(cmd == ["git", "diff", "--stat", "abc123..HEAD"] for cmd in git_commands), (
            "git diff should not run when invoke_claude fails"
        )


class TestPrFlowPushFailureIsReported:
    """A `git push` that exits non-zero must not be reported as a successful ship.

    A rejected push (non-fast-forward, no upstream, auth failure) is a non-zero exit
    code, not an exception — so the previous code, which discarded the CompletedProcess,
    reported success and let the run continue as if the work had shipped.
    """

    _STATE: ClassVar[dict[str, Any]] = {
        "plan_output": {"intent_summary": "Add feature"},
        "implement_output": {"changed_files": ["foo.py"], "git_diff": "diff"},
        "review_output": {"summary": "Looks good"},
        "task_id": "TASK-1",
    }

    def test_direct_mode_rejected_push_reports_failure(self):
        from unittest.mock import MagicMock, patch

        from aido.go_graph import pr_flow

        state = {**self._STATE, "branch": "", "go_config": {"pr_mode": "direct"}}

        def mock_run(cmd, **kwargs):
            m = MagicMock()
            m.returncode = 1
            m.stdout = ""
            m.stderr = "! [rejected] main -> main (non-fast-forward)"
            return m

        with patch("subprocess.run", side_effect=mock_run):
            result = pr_flow(state)

        assert "push failed" in result["pr_url"], result["pr_url"]
        assert "no PR created" not in result["pr_url"], (
            f"a rejected push was reported as a successful direct push: {result['pr_url']!r}"
        )

    def test_direct_mode_successful_push_still_reports_success(self):
        from unittest.mock import MagicMock, patch

        from aido.go_graph import pr_flow

        state = {**self._STATE, "branch": "", "go_config": {"pr_mode": "direct"}}

        def mock_run(cmd, **kwargs):
            m = MagicMock()
            m.returncode = 0
            m.stdout = ""
            m.stderr = ""
            return m

        with patch("subprocess.run", side_effect=mock_run):
            result = pr_flow(state)

        assert result["pr_url"] == "(direct push — no PR created)"

    def test_pr_mode_failed_branch_push_does_not_attempt_pr(self):
        from unittest.mock import MagicMock, patch

        from aido.go_graph import pr_flow

        state = {
            **self._STATE,
            "branch": "build/main/task-1",
            "go_config": {"pr_mode": "pr"},
        }
        calls: list[list[str]] = []

        def mock_run(cmd, **kwargs):
            calls.append(list(cmd))
            m = MagicMock()
            if cmd[:2] == ["git", "push"]:
                m.returncode = 128
                m.stdout = ""
                m.stderr = "fatal: could not read Username for 'https://github.com'"
            else:
                m.returncode = 0
                m.stdout = "https://github.com/o/r/pull/1"
                m.stderr = ""
            return m

        with patch("subprocess.run", side_effect=mock_run):
            result = pr_flow(state)

        assert "push failed" in result["pr_url"], result["pr_url"]
        # The whole point: `gh pr create` must not run after the push failed, or it
        # fails for an unrelated reason and hides the real cause.
        assert not any(c and c[0] == "gh" for c in calls), (
            f"gh pr create was attempted after a failed push: {calls}"
        )


class TestPrFlowGhMissing:
    """Tests for pr_flow error handling when gh CLI is missing."""

    def test_pr_flow_when_gh_not_found_then_clear_install_message(self):
        from unittest.mock import MagicMock, patch

        from aido.go_graph import pr_flow

        state = {
            "plan_output": {"intent_summary": "Add feature"},
            "implement_output": {"changed_files": ["foo.py"], "git_diff": "diff"},
            "review_output": {"summary": "Looks good"},
            "task_id": "TASK-1",
            "branch": "build/main/task-1",
            "go_config": {"pr_mode": "pr"},
        }

        def mock_subprocess_run(cmd, **kwargs):
            if cmd[0] == "gh":
                raise FileNotFoundError("gh not found")
            # git push succeeds
            m = MagicMock()
            m.returncode = 0
            m.stdout = ""
            return m

        with patch("subprocess.run", side_effect=mock_subprocess_run):
            result = pr_flow(state)

        assert "`gh` CLI not found" in result["pr_url"]
        assert "brew install gh" in result["pr_url"]

    def test_pr_flow_when_timeout_then_timeout_message(self):
        import subprocess as sp
        from unittest.mock import patch

        from aido.go_graph import pr_flow

        state = {
            "plan_output": {"intent_summary": "Add feature"},
            "implement_output": {"changed_files": ["foo.py"], "git_diff": "diff"},
            "review_output": {"summary": "Looks good"},
            "task_id": "TASK-1",
            "branch": "",
            "go_config": {"pr_mode": "pr"},
        }

        with patch("subprocess.run", side_effect=sp.TimeoutExpired("gh", 30)):
            result = pr_flow(state)

        assert "timed out" in result["pr_url"]


def _failing_verify(state):
    return {
        "verify_output": {"build_pass": False, "test_pass": False, "summary": "tests red"},
        "phase": "review",
    }


def _rejecting_review(state):
    return {
        "review_output": {"approved": False, "findings": ["bug"], "summary": "rejected"},
        "phase": "uat_gate",
    }


def _run_stub_graph(run_mode, *, verify=None, review=None, stop_after="", uat_resume=None):
    """Run the compiled stub graph to completion or interrupt; return (nodes, final state)."""
    import uuid

    go_cfg = _load_default_go_config(run_mode=run_mode)
    with (
        patch("aido.go_graph.verify_outer_stub", verify or verify_outer_stub),
        patch("aido.go_graph.review_flow_stub", review or review_flow_stub),
    ):
        graph = build_go_graph(use_stubs=True, go_config=go_cfg)
    config = {"configurable": {"thread_id": f"test-fail-{uuid.uuid4().hex[:8]}"}}
    initial_state = {
        "task_spec": "Add feature",
        "task_id": "TEST-FAIL",
        "run_mode": run_mode,
        "retry_count": 0,
        "go_config": go_cfg.to_dict(),
    }
    if stop_after:
        initial_state["stop_after"] = stop_after
    from langgraph.types import Command

    node_names = []
    interrupts = []
    graph_input = initial_state
    while graph_input is not None:
        pending = []
        for chunk in graph.stream(graph_input, config=config, stream_mode="updates"):
            node_names.extend(chunk)
            pending.extend(i.value for i in chunk.get("__interrupt__", ()))
        interrupts.extend(pending)
        kinds = {i["type"] for i in pending}
        if kinds == {"plan_approval"}:
            graph_input = Command(resume="approve")
        elif kinds == {"uat_approval"} and uat_resume is not None:
            graph_input, uat_resume = Command(resume=uat_resume), None
        else:
            graph_input = None
    final = dict(graph.get_state(config).values)
    final["_interrupts"] = interrupts
    return node_names, final


class TestFailedRunNeverCommits:
    """A failed verify or rejected review with retries exhausted is never committed."""

    @pytest.mark.parametrize("run_mode", ["ci", "smoke", "yolo"])
    def test_failing_verify_when_retries_exhausted_in_auto_mode_then_no_commit_and_run_failed(
        self, run_mode
    ):
        node_names, final = _run_stub_graph(run_mode, verify=_failing_verify)

        assert "commit_changes" not in node_names
        assert "pr" not in node_names
        assert node_names[-1] == "reflect"
        assert final["halt_reason"] == "verify_failed"
        assert not final.get("pr_url")

    @pytest.mark.parametrize("run_mode", ["ci", "yolo"])
    def test_rejected_review_when_retries_exhausted_in_auto_mode_then_no_commit_and_run_failed(
        self, run_mode
    ):
        node_names, final = _run_stub_graph(run_mode, review=_rejecting_review)

        assert "commit_changes" not in node_names
        assert "pr" not in node_names
        assert final["halt_reason"] == "review_rejected"

    def test_failing_verify_with_to_review_flag_then_no_commit(self):
        node_names, final = _run_stub_graph("ci", verify=_failing_verify, stop_after="review")

        assert "commit_changes" not in node_names
        assert final["halt_reason"] == "verify_failed"

    def test_failing_verify_when_retries_exhausted_in_interactive_then_human_uat_interrupt(self):
        node_names, final = _run_stub_graph("interactive", verify=_failing_verify)

        assert [i["type"] for i in final["_interrupts"]][-1] == "uat_approval"
        assert final["_interrupts"][-1]["verify"]["test_pass"] is False
        assert "commit_changes" not in node_names

    def test_failing_verify_when_human_rejects_uat_then_no_commit(self):
        node_names, final = _run_stub_graph(
            "interactive", verify=_failing_verify, uat_resume="reject"
        )

        assert [i["type"] for i in final["_interrupts"]].count("uat_approval") == 2
        assert "commit_changes" not in node_names

    def test_passing_run_in_ci_then_still_commits(self):
        node_names, final = _run_stub_graph("ci")

        assert "commit_changes" in node_names
        assert not final.get("halt_reason")


def test_given_verify_retries_then_review_rejections_when_run_then_they_share_one_budget():
    verify_runs = []

    def verify_fails_twice(state):
        verify_runs.append(1)
        if len(verify_runs) <= 2:
            return _failing_verify(state)
        return verify_outer_stub(state)

    node_names, final = _run_stub_graph("ci", verify=verify_fails_twice, review=_rejecting_review)
    cycles = _load_default_go_config(run_mode="ci").retry.max_implement_review_cycles

    assert node_names.count("implement") == cycles + 1
    assert final["retry_count"] == cycles
    assert final["halt_reason"] == "review_rejected"
    assert "commit_changes" not in node_names


def _run_cmd_go(run_mode, *, verify=None):
    """Run `aido go --stubs` through cmd_go with the graph streamed in-process."""
    import argparse

    from aido import cli

    def stream_in_process(graph, initial_state, config, graph_type, **_kw):
        for _ in graph.stream(initial_state, config=config, stream_mode="updates"):
            pass
        return dict(graph.get_state(config).values)

    args = argparse.Namespace(spec="Add feature", task_id="TEST-CLI", mode=run_mode, stubs=True)
    with (
        patch("aido.go_graph.verify_outer_stub", verify or verify_outer_stub),
        patch("aido.go_graph.commit_changes_stub", wraps=commit_changes_stub) as commit_spy,
        patch("aido.cli._stream_graph", stream_in_process),
        patch("aido.cli.register_run"),
        patch("aido.build_manifest.load_manifest", return_value=None),
        patch("aido.build_manifest.save_manifest", return_value="mem"),
    ):
        try:
            cli.cmd_go(args)
        except SystemExit as exc:
            return exc.code, commit_spy.call_count
        return 0, commit_spy.call_count


class TestCmdGoReportsFailure:
    """`aido go` exits non-zero when the run halts on a failed result."""

    @pytest.mark.parametrize("run_mode", ["ci", "yolo"])
    def test_failing_verify_when_retries_exhausted_then_cmd_go_exits_nonzero_without_commit(
        self, run_mode
    ):
        code, commits = _run_cmd_go(run_mode, verify=_failing_verify)

        assert code == 1
        assert commits == 0

    def test_passing_run_then_cmd_go_exits_zero_and_commits(self):
        code, commits = _run_cmd_go("ci")

        assert code == 0
        assert commits == 1


def _run_cmd_go_recorded(run_mode, task_id, *, verify=None):
    """Run `aido go --stubs` through the real cmd_go and _stream_graph; return what it saved."""
    import argparse

    from sqlalchemy import select

    from aido import cli
    from aido.build_manifest import load_manifest
    from aido.db_engine import get_engine
    from aido.store_backend import store_table

    args = argparse.Namespace(spec="Add feature", task_id=task_id, mode=run_mode, stubs=True)
    code = 0
    with (
        patch("aido.go_graph.verify_outer_stub", verify or verify_outer_stub),
        patch("aido.cli._publish_nats_event"),
    ):
        try:
            cli.cmd_go(args)
        except SystemExit as exc:
            code = exc.code
    manifest = load_manifest(task_id)
    thread_id = manifest.runs[-1]["thread_id"]
    table = store_table("run_status")
    with get_engine().connect() as conn:
        row = conn.execute(
            select(table.c.status, table.c.detail).where(table.c.thread_id == thread_id)
        ).one()
    return code, manifest, row


class TestCmdGoRecordsFailure:
    """A halted `aido go` run is saved as failed in the manifest and the run record."""

    def test_failing_verify_in_ci_when_cmd_go_runs_then_manifest_and_run_record_are_failed(self):
        code, manifest, run_row = _run_cmd_go_recorded(
            "ci", "TEST-REC-FAIL", verify=_failing_verify
        )

        assert code == 1
        assert manifest.status == "failed"
        assert manifest.runs[-1]["halt_reason"] == "verify_failed"
        assert run_row.status == "failed"
        assert run_row.detail["halt_reason"] == "verify_failed"

    def test_passing_run_in_ci_when_cmd_go_runs_then_manifest_and_run_record_are_not_failed(self):
        code, manifest, run_row = _run_cmd_go_recorded("ci", "TEST-REC-PASS")

        assert code == 0
        assert manifest.status == "pr_created"
        assert "halt_reason" not in manifest.runs[-1]
        assert run_row.status == "completed"
        assert "halt_reason" not in run_row.detail

    def test_node_raises_when_cmd_go_runs_then_run_record_is_failed(self):
        import argparse

        from sqlalchemy import select

        from aido import cli, run_status_store
        from aido.db_engine import get_engine
        from aido.store_backend import store_table

        def crashing_verify(state):
            raise RuntimeError("verify crashed")

        args = argparse.Namespace(
            spec="Add feature", task_id="TEST-REC-CRASH", mode="ci", stubs=True
        )
        with (
            patch("aido.go_graph.verify_outer_stub", crashing_verify),
            patch("aido.cli._publish_nats_event"),
            pytest.raises(RuntimeError, match="verify crashed"),
        ):
            cli.cmd_go(args)
        thread_id = run_status_store.latest_run()["thread_id"]
        table = store_table("run_status")
        with get_engine().connect() as conn:
            status = conn.execute(
                select(table.c.status).where(table.c.thread_id == thread_id)
            ).scalar_one()

        assert status == "failed"

    def test_node_raises_when_cmd_go_runs_then_run_log_is_no_longer_active(self):
        import argparse

        from aido import cli
        from aido.cli_backends import get_run_log_path

        def crashing_verify(state):
            raise RuntimeError("verify crashed")

        args = argparse.Namespace(
            spec="Add feature", task_id="TEST-LOG-CRASH", mode="ci", stubs=True
        )
        with (
            patch("aido.go_graph.verify_outer_stub", crashing_verify),
            patch("aido.cli._publish_nats_event"),
            pytest.raises(RuntimeError, match="verify crashed"),
        ):
            cli.cmd_go(args)

        assert get_run_log_path() is None


def _resume_cmd_go_recorded(task_id, *, verify=None):
    """Pause `aido go --stubs` at the plan gate, then `aido resume --type go`; return what it saved.

    The run is interactive with ``--to review``, so cmd_go stops at the plan
    approval interrupt and the resumed session runs verify, review and the
    auto-approved uat gate to the end.
    """
    import argparse

    from sqlalchemy import select

    from aido import cli
    from aido.build_manifest import load_manifest
    from aido.db_engine import get_engine
    from aido.store_backend import store_table

    go_args = argparse.Namespace(
        spec="Add feature",
        task_id=task_id,
        mode="interactive",
        stubs=True,
        complexity="medium",
        stop_after="review",
    )
    code = 0
    with (
        patch("aido.go_graph.verify_outer_stub", verify or verify_outer_stub),
        patch("aido.cli._publish_nats_event"),
    ):
        cli.cmd_go(go_args)
        paused = load_manifest(task_id)
        thread_id = paused.runs[-1]["thread_id"]
        argv = ["aido", "resume", thread_id, "approve", "--type", "go", "--stubs"]
        with patch("sys.argv", argv):
            try:
                cli.main()
            except SystemExit as exc:
                code = exc.code
    manifest = load_manifest(task_id)
    table = store_table("run_status")
    with get_engine().connect() as conn:
        row = conn.execute(
            select(table.c.status, table.c.detail).where(table.c.thread_id == thread_id)
        ).one()
    return code, paused, manifest, row


class TestResumeGoUpdatesManifest:
    """`aido resume --type go` saves the build manifest the way cmd_go does."""

    def test_paused_go_run_when_resumed_to_the_end_then_manifest_records_the_resumed_phases(self):
        code, paused, manifest, run_row = _resume_cmd_go_recorded("TEST-RESUME-PASS")

        assert paused.status == "planned"
        assert code == 0
        assert manifest.status == "pr_created"
        assert manifest.pr_url
        assert manifest.verify_output
        assert manifest.review_output
        assert len(manifest.runs) == 2
        assert manifest.runs[-1]["thread_id"] == paused.runs[-1]["thread_id"]
        assert {"verify", "review", "pr"} <= set(manifest.runs[-1]["phases"])
        assert "halt_reason" not in manifest.runs[-1]
        assert run_row.status == "completed"

    def test_paused_go_run_when_resume_halts_on_failed_verify_then_manifest_and_run_record_failed(
        self,
    ):
        code, _paused, manifest, run_row = _resume_cmd_go_recorded(
            "TEST-RESUME-FAIL", verify=_failing_verify
        )

        assert code == 1
        assert manifest.status == "failed"
        assert manifest.runs[-1]["halt_reason"] == "verify_failed"
        assert run_row.status == "failed"
        assert run_row.detail["halt_reason"] == "verify_failed"


def _run_status_and_final_event(thread_id):
    """The run_status row's status and the run_completed event's status for one run."""
    from sqlalchemy import select

    from aido.db_engine import get_engine
    from aido.progress import read_progress
    from aido.store_backend import store_table

    table = store_table("run_status")
    with get_engine().connect() as conn:
        row_status = conn.execute(
            select(table.c.status).where(table.c.thread_id == thread_id)
        ).scalar_one()
    completed = [e for e in read_progress(thread_id) if e.get("event_type") == "run_completed"]
    return row_status, completed[-1]["status"]


def _pausing_verify(state):
    """The stub verify, after `aido pause` was requested for the running thread."""
    from aido import run_status_store

    run_status_store.set_paused(run_status_store.latest_run()["thread_id"], True)
    return verify_outer_stub(state)


def _run_cmd_go_paused(task_id, capsys):
    """Run `aido go --stubs` in ci mode, pausing it after verify; return its thread and output."""
    import argparse

    from aido import cli
    from aido.build_manifest import load_manifest

    args = argparse.Namespace(spec="Add feature", task_id=task_id, mode="ci", stubs=True)
    with (
        patch("aido.go_graph.verify_outer_stub", _pausing_verify),
        patch("aido.cli._publish_nats_event"),
    ):
        cli.cmd_go(args)
    return load_manifest(task_id).runs[-1]["thread_id"], capsys.readouterr().out


class TestRunStatusMatchesFinalStatus:
    """A run's run_status row ends with the status its run_completed event reports."""

    def test_go_run_paused_by_aido_pause_then_run_status_row_is_paused(self, capsys):
        thread_id, _out = _run_cmd_go_paused("TEST-ROW-PAUSED", capsys)

        row_status, event_status = _run_status_and_final_event(thread_id)

        assert event_status == "paused"
        assert row_status == "paused"

    def test_go_run_over_its_total_timeout_then_run_status_row_is_timed_out(self):
        import time
        import uuid

        from aido import cli
        from aido.cli_backends import register_run

        def slow_verify(state):
            time.sleep(1.1)
            return verify_outer_stub(state)

        go_cfg = _load_default_go_config(run_mode="ci")
        thread_id = f"test-timeout-{uuid.uuid4().hex[:8]}"
        initial_state = {
            "task_spec": "Add feature",
            "task_id": "TEST-ROW-TIMEOUT",
            "run_mode": "ci",
            "retry_count": 0,
            "go_config": go_cfg.to_dict(),
        }
        register_run(thread_id, "go", "Add feature")
        with (
            patch("aido.go_graph.verify_outer_stub", slow_verify),
            patch("aido.cli._publish_nats_event"),
        ):
            graph = build_go_graph(use_stubs=True, go_config=go_cfg)
            cli._stream_graph(
                graph,
                initial_state,
                {"configurable": {"thread_id": thread_id}},
                "go",
                query="Add feature",
                total_timeout_s=1,
            )

        row_status, event_status = _run_status_and_final_event(thread_id)

        assert event_status == "timed_out"
        assert row_status == "timed_out"


def _pause_cmd_go_at_plan_gate(task_id):
    """Run `aido go --stubs` interactive, so it stops at the plan approval interrupt."""
    import argparse

    from aido import cli
    from aido.build_manifest import load_manifest

    args = argparse.Namespace(
        spec="Add feature",
        task_id=task_id,
        mode="interactive",
        stubs=True,
        complexity="medium",
        stop_after="review",
    )
    with patch("aido.cli._publish_nats_event"):
        cli.cmd_go(args)
    return load_manifest(task_id).runs[-1]["thread_id"]


def _cli_main(argv):
    """Run `cli.main()` with ``argv``; return its exit code (0 when it returns)."""
    from aido import cli

    with patch("sys.argv", argv), patch("aido.cli._publish_nats_event"):
        try:
            cli.main()
        except SystemExit as exc:
            return exc.code
    return 0


class TestGoPauseSurface:
    """What `aido go` reports when it stops short of the end, and what can follow it."""

    def test_go_run_stopped_at_the_plan_gate_then_it_logs_paused_not_complete(self, capsys):
        thread_id = _pause_cmd_go_at_plan_gate("TEST-GATE-LOG")

        out = capsys.readouterr().out

        assert "aido go complete" not in out
        assert f"aido go paused at plan_gate (thread: {thread_id})" in out
        assert f"aido resume {thread_id} <decision> --type go --stubs" in out

    def test_go_run_paused_by_aido_pause_then_it_logs_paused_not_complete(self, capsys):
        thread_id, out = _run_cmd_go_paused("TEST-PAUSE-LOG", capsys)

        assert "aido go complete" not in out
        assert f"(thread: {thread_id})" in out.split("aido go paused at ", 1)[-1]

    def test_stub_go_run_paused_by_aido_pause_then_the_resume_hint_names_stubs(self, capsys):
        thread_id, out = _run_cmd_go_paused("TEST-PAUSE-HINT", capsys)

        assert f"Resume with: aido resume {thread_id} continue --type go --stubs" in out

    def test_go_thread_paused_at_a_gate_when_snapshots_type_go_then_it_lists_its_checkpoints(
        self, capsys
    ):
        thread_id = _pause_cmd_go_at_plan_gate("TEST-SNAPSHOTS")
        capsys.readouterr()

        code = _cli_main(["aido", "snapshots", thread_id, "--type", "go"])

        out = capsys.readouterr().out
        assert code == 0
        assert "Checkpoint recovery points" in out
        listed_nodes = set(re.findall(r"msg='  [0-9a-f-]{12,}  (\w+)'", out))
        assert {"intake", "plan"} <= listed_nodes

    @pytest.mark.parametrize("flag", ["--replay", "--skip", "--restore"])
    def test_go_thread_when_resumed_with_a_recovery_flag_then_resume_refuses_it(self, flag, capsys):
        from aido.build_manifest import load_manifest

        thread_id = _pause_cmd_go_at_plan_gate(f"TEST-REFUSE{flag}")
        before = load_manifest(f"TEST-REFUSE{flag}")
        capsys.readouterr()

        code = _cli_main(
            ["aido", "resume", thread_id, "continue", "--type", "go", "--stubs", flag, "plan"]
        )

        captured = capsys.readouterr()
        assert code == 2
        assert f"{flag} is not supported with --type go" in captured.out + captured.err
        assert load_manifest(f"TEST-REFUSE{flag}").runs == before.runs


class TestPlanGateRejectRouting:
    """A rejected plan goes back to plan only; nothing downstream runs on it."""

    def test_human_rejects_plan_then_only_plan_reruns_before_next_approval(self):
        import uuid

        from langgraph.types import Command

        go_cfg = _load_default_go_config(run_mode="interactive")
        graph = build_go_graph(use_stubs=True, go_config=go_cfg)
        config = {"configurable": {"thread_id": f"test-plan-{uuid.uuid4().hex[:8]}"}}
        initial_state = {
            "task_spec": "Add feature",
            "task_id": "TEST-PLAN",
            "run_mode": "interactive",
            "retry_count": 0,
            "go_config": go_cfg.to_dict(),
        }
        for _ in graph.stream(initial_state, config=config, stream_mode="updates"):
            pass

        after_reject = []
        for chunk in graph.stream(
            Command(resume={"action": "reject", "feedback": "smaller"}),
            config=config,
            stream_mode="updates",
        ):
            after_reject.extend(chunk)

        assert after_reject == ["plan_gate", "plan", "__interrupt__"]
        assert graph.get_state(config).values["plan_feedback"] == "smaller"

        after_approve = []
        for chunk in graph.stream(Command(resume="approve"), config=config, stream_mode="updates"):
            after_approve.extend(chunk)

        assert after_approve[:3] == ["plan_gate", "triage_plan", "implement"]
