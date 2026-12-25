"""Tests for graph routing -- via Command returns and remaining conditional edge functions."""

from langgraph.graph import END
from langgraph.types import Command, Send

from aido.graphs_research import (
    _route_after_search_prompt_craft,
)
from aido.nodes.fix import (
    diagnosis_approval_node,
    verify_approval_node,
)
from aido.nodes.implement import (
    plan_approval_node,
    uat_approval_node,
)
from aido.nodes.research import _commit_goto
from aido.nodes.review import merge_review_node
from aido.nodes.test import test_report_node as _test_report_node


class TestImplementRouting:
    """Test routing via Command returns from implement graph nodes."""

    def test_plan_approval_revise_routes_to_plan(self, monkeypatch):
        """When decision starts with 'revise', routes back to plan."""
        from langgraph import types as lt

        monkeypatch.setattr(lt, "interrupt", lambda payload: "revise add more detail")
        result = plan_approval_node({"plan": "test plan"})
        assert isinstance(result, Command)
        assert result.goto == "plan"
        assert result.update["plan_feedback"] == "add more detail"

    def test_plan_approval_approve_routes_to_write_tests(self, monkeypatch):
        """When approved in dev flow, routes to write_tests."""
        from langgraph import types as lt

        monkeypatch.setattr(lt, "interrupt", lambda payload: "approve")
        result = plan_approval_node({"plan": "test plan"})
        assert isinstance(result, Command)
        assert result.goto == "write_tests"
        assert result.update["plan_feedback"] == ""

    def test_plan_approval_approve_no_branch_routes_to_implement(self, monkeypatch):
        """When approved in no-branch flow, routes to implement."""
        from langgraph import types as lt

        monkeypatch.setattr(lt, "interrupt", lambda payload: "approve")
        result = plan_approval_node({"plan": "test plan", "no_branch": True})
        assert isinstance(result, Command)
        assert result.goto == "implement"

    def test_uat_approval_fix_routes_to_implement(self, monkeypatch):
        """When fix feedback given, routes back to implement."""
        from langgraph import types as lt

        import aido.nodes.implement as impl_mod

        monkeypatch.setattr(lt, "interrupt", lambda payload: "fix button doesn't work")
        monkeypatch.setattr(impl_mod, "_run_shell", lambda *a, **kw: "")
        monkeypatch.setattr(impl_mod, "_generate_uat_summary", lambda *a, **kw: "summary")
        result = uat_approval_node({"spec": "test spec", "uat_feedback": ""})
        assert isinstance(result, Command)
        assert result.goto == "implement"
        assert result.update["uat_feedback"] == "button doesn't work"

    def test_uat_approval_approve_routes_to_create_pr(self, monkeypatch):
        """When approved in dev flow, routes to create_pr."""
        from langgraph import types as lt

        import aido.nodes.implement as impl_mod

        monkeypatch.setattr(lt, "interrupt", lambda payload: "approve")
        monkeypatch.setattr(impl_mod, "_run_shell", lambda *a, **kw: "")
        monkeypatch.setattr(impl_mod, "_generate_uat_summary", lambda *a, **kw: "summary")
        result = uat_approval_node({"spec": "test spec", "uat_feedback": ""})
        assert isinstance(result, Command)
        assert result.goto == "create_pr"
        assert result.update["uat_feedback"] == ""

    def test_uat_approval_approve_no_branch_routes_to_commit(self, monkeypatch):
        """When approved in no-branch flow, routes to commit_to_mvp."""
        from langgraph import types as lt

        import aido.nodes.implement as impl_mod

        monkeypatch.setattr(lt, "interrupt", lambda payload: "approve")
        monkeypatch.setattr(impl_mod, "_run_shell", lambda *a, **kw: "")
        monkeypatch.setattr(impl_mod, "_generate_uat_summary", lambda *a, **kw: "summary")
        result = uat_approval_node({"spec": "test spec", "no_branch": True, "uat_feedback": ""})
        assert isinstance(result, Command)
        assert result.goto == "commit_to_mvp"


class TestResearchRouting:
    """Test routing functions for the research graph."""

    def test_commit_goto_routes_to_jira(self):
        state = {"jira_key": "HEG-226"}
        assert _commit_goto(state) == "write_to_jira"

    def test_commit_goto_routes_to_end_no_jira(self):
        state = {}
        assert _commit_goto(state) == "__end__"

    def test_dual_mode_fans_out_to_both(self):
        from aido.graphs_research import _dispatch_t10_researchers

        state = {"research_config": {"mode": "dual"}}
        result = _dispatch_t10_researchers(state)
        node_names = [s.node for s in result]
        assert "researcher_worker" in node_names
        assert "gemini_researcher" in node_names

    def test_solo_mode_skips_gemini(self):
        from aido.graphs_research import _dispatch_t10_researchers

        state = {"research_config": {"mode": "solo"}}
        result = _dispatch_t10_researchers(state)
        node_names = [s.node for s in result]
        assert node_names == ["researcher_worker"]

    def test_default_mode_is_solo(self):
        from aido.graphs_research import _dispatch_t10_researchers

        state = {}
        result = _dispatch_t10_researchers(state)
        node_names = [s.node for s in result]
        assert node_names == ["researcher_worker"]


class TestResearchDualRouting:
    """Test routing for research graph -- dual-strategist craft_prompt routing."""

    def test_after_craft_dual_routes_to_gemini(self):
        state = {"research_config": {"prompt_style": {"craft_prompt": "dual"}}}
        assert _route_after_search_prompt_craft(state) == "craft_gemini_search_prompt"

    def test_after_craft_brief_dispatches_researchers(self):
        state = {"research_config": {"prompt_style": {"craft_prompt": "brief"}, "mode": "dual"}}
        result = _route_after_search_prompt_craft(state)
        assert isinstance(result, list)
        assert all(isinstance(r, Send) for r in result)

    def test_after_craft_standard_routes_to_dispatch(self):
        state = {"research_config": {"prompt_style": {"craft_prompt": "standard"}, "mode": "dual"}}
        result = _route_after_search_prompt_craft(state)
        assert isinstance(result, list)
        assert all(isinstance(r, Send) for r in result)


class TestReviewRouting:
    """Test routing via Command return from merge_review_node."""

    def test_should_refine_when_loops_remain(self, monkeypatch):
        import aido.nodes.review as review_mod

        monkeypatch.setattr(
            review_mod,
            "call_turn",
            lambda *a, **kw: type("R", (), {"success": True, "content": "merged report"})(),
        )
        monkeypatch.setattr(
            review_mod._backends,
            "trim_history",
            lambda h, **kw: h,
        )
        state = {
            "current_loop": 1,
            "max_loops": 3,
            "quality_review": "q",
            "architecture_review": "a",
        }
        result = merge_review_node(state)
        assert isinstance(result, Command)
        assert result.goto == "review_refinement"

    def test_should_end_when_loops_exhausted_no_jira(self, monkeypatch):
        import aido.nodes.review as review_mod

        monkeypatch.setattr(
            review_mod,
            "call_turn",
            lambda *a, **kw: type("R", (), {"success": True, "content": "merged report"})(),
        )
        monkeypatch.setattr(
            review_mod._backends,
            "trim_history",
            lambda h, **kw: h,
        )
        state = {
            "current_loop": 1,
            "max_loops": 1,
            "quality_review": "q",
            "architecture_review": "a",
        }
        result = merge_review_node(state)
        assert isinstance(result, Command)
        assert result.goto == END

    def test_should_post_jira_when_loops_exhausted_with_jira(self, monkeypatch):
        import aido.nodes.review as review_mod

        monkeypatch.setattr(
            review_mod,
            "call_turn",
            lambda *a, **kw: type("R", (), {"success": True, "content": "merged report"})(),
        )
        monkeypatch.setattr(
            review_mod._backends,
            "trim_history",
            lambda h, **kw: h,
        )
        state = {
            "current_loop": 1,
            "max_loops": 1,
            "jira_key": "HEG-226",
            "quality_review": "q",
            "architecture_review": "a",
        }
        result = merge_review_node(state)
        assert isinstance(result, Command)
        assert result.goto == "post_review_to_jira"

    def test_should_refine_on_exact_boundary(self, monkeypatch):
        import aido.nodes.review as review_mod

        monkeypatch.setattr(
            review_mod,
            "call_turn",
            lambda *a, **kw: type("R", (), {"success": True, "content": "merged report"})(),
        )
        monkeypatch.setattr(
            review_mod._backends,
            "trim_history",
            lambda h, **kw: h,
        )
        # current_loop=1, max_loops=2: after increment to 2, still <= 2 -> refine
        state = {
            "current_loop": 1,
            "max_loops": 2,
            "quality_review": "q",
            "architecture_review": "a",
        }
        result = merge_review_node(state)
        assert isinstance(result, Command)
        assert result.goto == "review_refinement"

    def test_default_single_loop_ends_after_first(self, monkeypatch):
        import aido.nodes.review as review_mod

        monkeypatch.setattr(
            review_mod,
            "call_turn",
            lambda *a, **kw: type("R", (), {"success": True, "content": "merged report"})(),
        )
        monkeypatch.setattr(
            review_mod._backends,
            "trim_history",
            lambda h, **kw: h,
        )
        # Default: max_loops=1, current_loop=1, after increment -> 2 > 1 -> end
        state = {
            "current_loop": 1,
            "max_loops": 1,
            "quality_review": "q",
            "architecture_review": "a",
        }
        result = merge_review_node(state)
        assert isinstance(result, Command)
        assert result.goto == END


class TestTestReportRouting:
    """Test routing via Command return from test_report_node."""

    def test_routes_to_jira_when_key_present(self):
        state = {
            "jira_key": "HEG-226",
            "rust_tests": "1 passed",
            "python_tests": "",
            "browser_tests": "",
        }
        result = _test_report_node(state)
        assert isinstance(result, Command)
        assert result.goto == "post_tests_to_jira"
        assert "report" in result.update

    def test_routes_to_end_when_no_jira(self):
        state = {"rust_tests": "1 passed", "python_tests": "", "browser_tests": ""}
        result = _test_report_node(state)
        assert isinstance(result, Command)
        assert result.goto == END
        assert "report" in result.update


class TestFixRouting:
    """Test routing via Command returns from fix graph nodes."""

    def test_diagnosis_revise_routes_to_claude_diagnose(self, monkeypatch):
        from langgraph import types as lt

        monkeypatch.setattr(lt, "interrupt", lambda payload: "revise check the serialization path")
        result = diagnosis_approval_node({"diagnosis": "test diagnosis"})
        assert isinstance(result, Command)
        assert result.goto == "claude_diagnose"
        assert result.update["diagnosis_feedback"] == "check the serialization path"

    def test_diagnosis_approve_routes_to_fix_code(self, monkeypatch):
        from langgraph import types as lt

        monkeypatch.setattr(lt, "interrupt", lambda payload: "approve")
        result = diagnosis_approval_node({"diagnosis": "test diagnosis"})
        assert isinstance(result, Command)
        assert result.goto == "fix_code"
        assert result.update["diagnosis_feedback"] == ""

    def test_verify_fix_routes_to_fix_code(self, monkeypatch):
        from langgraph import types as lt

        import aido.nodes.fix as fix_mod

        monkeypatch.setattr(lt, "interrupt", lambda payload: "fix test still fails")
        monkeypatch.setattr(fix_mod, "_run_shell", lambda *a, **kw: "")
        monkeypatch.setattr(fix_mod, "_generate_uat_summary", lambda *a, **kw: "summary")
        result = verify_approval_node(
            {
                "check_results": "",
                "jira_key": "",
                "branch": "",
                "diagnosis": "",
                "verify_feedback": "",
                "bug_description": "",
            }
        )
        assert isinstance(result, Command)
        assert result.goto == "fix_code"
        assert result.update["verify_feedback"] == "test still fails"

    def test_verify_approve_routes_to_fix_create_pr(self, monkeypatch):
        from langgraph import types as lt

        import aido.nodes.fix as fix_mod

        monkeypatch.setattr(lt, "interrupt", lambda payload: "approve")
        monkeypatch.setattr(fix_mod, "_run_shell", lambda *a, **kw: "")
        monkeypatch.setattr(fix_mod, "_generate_uat_summary", lambda *a, **kw: "summary")
        result = verify_approval_node(
            {
                "check_results": "",
                "jira_key": "",
                "branch": "",
                "diagnosis": "",
                "verify_feedback": "",
                "bug_description": "",
            }
        )
        assert isinstance(result, Command)
        assert result.goto == "fix_create_pr"
        assert result.update["verify_feedback"] == ""
