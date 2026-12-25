"""Test graph nodes."""

from __future__ import annotations

import os
from typing import Literal

import structlog
from langgraph.graph import END
from langgraph.types import Command

import aido.cli_backends as _backends
from aido.dispatch import AuthorizedInvoke
from aido.families import Family
from aido.node_calls import call_turn
from aido.nodes.common import _project_root, _run_shell
from aido.state import TestState

log = structlog.get_logger("aido.nodes.test")


def test_rust_node(state: TestState) -> dict:
    """Run Rust tests."""
    p = _backends.get_active_progress()
    if p:
        p.progress("test", "rust", detail="cargo test")
    output = _run_shell("cargo test --workspace 2>&1", timeout=300)
    return {"rust_tests": output}


def test_python_node(state: TestState) -> dict:
    """Run Python tests (training env, orchestrator)."""
    p = _backends.get_active_progress()
    if p:
        p.progress("test", "python", detail="pytest")
    root = _project_root()
    training_dir = os.path.join(root, "training")
    if not os.path.isdir(training_dir):
        return {"python_tests": "(training/ directory not found — skipping)"}
    output = _run_shell("python -m pytest -x -q 2>&1", cwd=training_dir, timeout=120)
    return {"python_tests": output}


def test_browser_node(state: TestState) -> dict:
    """Run browser tests via Playwright."""
    p = _backends.get_active_progress()
    if p:
        p.progress("test", "browser", detail="playwright test")
    root = _project_root()
    web_dir = os.path.join(root, "web")
    if not os.path.isdir(web_dir):
        return {"browser_tests": "(web/ directory not found — skipping)"}
    output = _run_shell("npx playwright test 2>&1", cwd=web_dir, timeout=180)
    return {"browser_tests": output}


def test_report_node(state: TestState) -> Command[Literal["post_tests_to_jira", "__end__"]]:
    """Summarize test results. Routes to Jira posting or END."""
    p = _backends.get_active_progress()
    if p:
        p.progress("test", "report", detail="summarizing results")
    sections = []
    for key, label in [
        ("rust_tests", "Rust"),
        ("python_tests", "Python"),
        ("browser_tests", "Browser"),
    ]:
        result = state.get(key, "")
        if not result or "(not found" in result:
            status = "SKIPPED"
        elif "EXIT CODE" in result or "FAILED" in result or "TIMEOUT" in result:
            status = "FAILED"
        elif "passed" in result.lower() or "ok" in result.lower():
            status = "PASSED"
        else:
            status = "UNKNOWN"
        sections.append(f"  {label}: {status}")
    report = "Test Results:\n" + "\n".join(sections)

    goto = "post_tests_to_jira" if state.get("jira_key") else END
    return Command(goto=goto, update={"report": report})


def post_tests_to_jira_node(state: TestState, *, invoke: AuthorizedInvoke | None = None) -> dict:
    """Post test results as a Jira comment."""
    jira_key = state.get("jira_key", "")
    report = state.get("report", "")

    if not jira_key or not report:
        return {}

    content = f"## Test Results\n\n{report}"
    prompt = (
        f"Use mcp__mcp-atlassian__jira_add_comment to add a comment to {jira_key} "
        f"with the following content:\n\n{content}"
    )
    response = call_turn(
        invoke,
        prompt,
        family=Family.CLAUDE,
        model="sonnet",
        max_turns=3,
        allowed_tools=["mcp__mcp-atlassian__jira_add_comment"],
    )
    if not response.success:
        log.info(
            "cli",
            msg=f"[Warning] Failed to post test results to {jira_key}: {response.error}",
        )

    return {}
