"""Fix graph nodes (parallel diagnosis + human gates)."""

from __future__ import annotations

from typing import Literal

import structlog
from langgraph.types import Command

import aido.cli_backends as _backends
import aido.research_config as _research_config
from aido.dispatch import AuthorizedInvoke
from aido.families import Family
from aido.node_calls import call_turn, make_family_caller
from aido.nodes.common import (
    _PROJECT_CONTEXT,
    _cm,
    _extract_verification_commands,
    _generate_uat_summary,
    _get_graph_config,
    _project_root,
    _run_shell,
    _sync_parent_status,
)
from aido.prompts import load_prompt
from aido.state import FixState

log = structlog.get_logger("aido.nodes.fix")


def create_fix_branch_node(state: FixState, *, invoke: AuthorizedInvoke | None = None) -> dict:
    """Create fix branch from mvp. Read Jira bug report and transition to In Progress."""
    p = _backends.get_active_progress()
    if p:
        jira_key = state.get("jira_key", "")
        p.progress("fix", "branch", detail=f"creating fix branch for {jira_key}")
    jira_key = state.get("jira_key", "")

    jira_description = ""
    if jira_key:
        read_resp = call_turn(
            invoke,
            f"Use mcp__mcp-atlassian__jira_get_issue to read issue {jira_key} "
            f"with fields='*all'. Return the full description text.",
            family=Family.CLAUDE,
            model="sonnet",
            max_turns=3,
            allowed_tools=["mcp__mcp-atlassian__jira_get_issue"],
        )
        if read_resp.success:
            jira_description = read_resp.content

        transition_prompt = (
            f"First, use mcp__mcp-atlassian__jira_get_transitions to get available "
            f"transitions for {jira_key}. Then use mcp__mcp-atlassian__jira_transition_issue "
            f"to move it to 'In Progress'. Use the numeric transition ID from the first call."
        )
        transition_resp = call_turn(
            invoke,
            transition_prompt,
            family=Family.CLAUDE,
            model="sonnet",
            max_turns=3,
            allowed_tools=[
                "mcp__mcp-atlassian__jira_get_transitions",
                "mcp__mcp-atlassian__jira_transition_issue",
            ],
        )
        if not transition_resp.success:
            log.info(
                "cli",
                msg=f"[Warning] Failed to transition {jira_key} to In Progress: {transition_resp.error}",
            )
        else:
            _sync_parent_status(jira_key, "In Progress", invoke=invoke)

    # Create fix branch
    bug_desc = state.get("bug_description", jira_key)
    existing_branch = state.get("branch", "")
    if existing_branch:
        _run_shell(f"git checkout {existing_branch}", timeout=10)
        return {"branch": existing_branch, "jira_description": jira_description}

    slug = bug_desc[:40].lower().replace(" ", "-").replace("/", "-")
    slug = "".join(c for c in slug if c.isalnum() or c == "-")
    branch = f"fix/{jira_key}-{slug}"

    _run_shell("git checkout mvp && git pull origin mvp", timeout=30)
    result = _run_shell(f"git checkout -b {branch}", timeout=10)

    if "EXIT CODE" in result and "already exists" in result:
        _run_shell(f"git checkout {branch}", timeout=10)

    return {"branch": branch, "jira_description": jira_description}


def claude_diagnose_node(state: FixState, *, invoke: AuthorizedInvoke | None = None) -> dict:
    """Claude traces code paths and reproduces the bug."""
    p = _backends.get_active_progress()
    if p:
        p.progress("fix", "diagnose", detail="Claude tracing code paths")
    bug_desc = state.get("bug_description", "")
    jira_description = state.get("jira_description", "")
    feedback = state.get("diagnosis_feedback", "")

    feedback_section = ""
    if feedback:
        feedback_section = (
            f"\n\n## Previous Diagnosis Feedback\n"
            f"The reviewer said: {feedback}\n"
            f"Investigate further based on this feedback."
        )

    prompt = load_prompt(
        "diagnose_claude",
        project_context=_PROJECT_CONTEXT,
        bug_desc=bug_desc,
        jira_description=jira_description,
        feedback_section=feedback_section,
    )
    response = call_turn(
        invoke,
        prompt,
        family=Family.CLAUDE,
        model=_cm(state),
        max_turns=8,
        allowed_tools=["Read", "Bash", "Glob", "Grep"],
    )
    if not response.success:
        return {"claude_diagnosis": f"[Claude diagnosis error: {response.error}]"}
    return {"claude_diagnosis": response.content}


def fix_research_node(state: FixState, *, invoke: AuthorizedInvoke | None = None) -> dict:
    """Search for known issues, similar bugs, and upstream patterns.

    Runs in parallel with claude_diagnose and gemini_diagnose.
    Feeds findings into merge_diagnoses_node for a more informed diagnosis.
    Gracefully degrades -- returns empty string on failure.
    """
    p = _backends.get_active_progress()
    if p:
        p.progress("fix", "research", detail="searching for known issues")
    bug_desc = state.get("bug_description", "")
    jira_description = state.get("jira_description", "")

    search_prompt = f"Known issues, common causes, and fixes for:\n{bug_desc}"
    if jira_description:
        search_prompt += f"\n\nContext:\n{jira_description[:2000]}"

    cfg = _get_graph_config(state)
    response = _research_config.invoke_with_fallback(
        cfg.gemini_models,
        make_family_caller(invoke, Family.GEMINI),
        search_prompt,
        timeout_s=cfg.gemini_timeout_s,
        node_name="fix_research",
    )
    if not response.success:
        return {"research_findings": ""}
    return {"research_findings": response.content}


def gemini_diagnose_node(state: FixState, *, invoke: AuthorizedInvoke | None = None) -> dict:
    """Gemini searches for patterns, similar issues, and alternative explanations."""
    p = _backends.get_active_progress()
    if p:
        p.progress("fix", "diagnose", detail="Gemini searching for patterns")
    bug_desc = state.get("bug_description", "")
    jira_description = state.get("jira_description", "")
    feedback = state.get("diagnosis_feedback", "")

    feedback_section = ""
    if feedback:
        feedback_section = (
            f"\n\n## Previous Diagnosis Feedback\n"
            f"The reviewer said: {feedback}\n"
            f"Search for additional context based on this feedback."
        )

    prompt = load_prompt(
        "diagnose_gemini",
        project_context=_PROJECT_CONTEXT,
        bug_desc=bug_desc,
        jira_description=jira_description,
        feedback_section=feedback_section,
    )
    cfg = _get_graph_config(state)
    response = _research_config.invoke_with_fallback(
        cfg.gemini_models,
        make_family_caller(invoke, Family.GEMINI),
        prompt,
        timeout_s=cfg.gemini_timeout_s,
        node_name="gemini_diagnose",
    )
    if not response.success:
        return {"gemini_diagnosis": f"[Gemini diagnosis error: {response.error}]"}
    return {"gemini_diagnosis": response.content}


def merge_diagnoses_node(state: FixState, *, invoke: AuthorizedInvoke | None = None) -> dict:
    """Synthesize parallel diagnoses into a unified root cause analysis."""
    p = _backends.get_active_progress()
    if p:
        p.progress("fix", "synthesis", detail="synthesizing diagnoses")
    claude_diag = state.get("claude_diagnosis", "")
    gemini_diag = state.get("gemini_diagnosis", "")
    research_findings = state.get("research_findings", "")

    research_section = ""
    if research_findings:
        research_section = (
            f"\n\n## External Research (known issues & similar bugs)\n{research_findings}"
        )

    prompt = load_prompt(
        "merge_diagnoses",
        claude_diag=claude_diag,
        gemini_diag=gemini_diag,
        research_section=research_section,
    )
    response = call_turn(invoke, prompt, family=Family.CLAUDE, model=_cm(state), max_turns=1)
    if not response.success:
        return {"diagnosis": f"[Synthesis error: {response.error}]"}
    return {"diagnosis": response.content}


def diagnosis_approval_node(state: FixState) -> Command[Literal["claude_diagnose", "fix_code"]]:
    """Human gate: approve, revise, or reject the diagnosis.

    Routes to claude_diagnose (revise) or fix_code (approved).
    """
    from langgraph.types import interrupt

    diagnosis = state.get("diagnosis", "")
    decision = interrupt(
        {
            "type": "diagnosis_approval",
            "diagnosis": diagnosis,
            "message": "Review the diagnosis. Respond with: approve / reject / revise <feedback>",
        }
    )

    if isinstance(decision, str) and decision.startswith("revise"):
        feedback = decision[len("revise") :].strip()
        return Command(goto="claude_diagnose", update={"diagnosis_feedback": feedback})

    return Command(goto="fix_code", update={"diagnosis_feedback": ""})


def fix_code_node(state: FixState, *, invoke: AuthorizedInvoke | None = None) -> dict:
    """Implement the fix based on the approved diagnosis.

    Follows Bug Reflection Protocol: Reflect -> Add tests -> Fix -> Document.
    """
    p = _backends.get_active_progress()
    if p:
        p.progress("fix", "code", detail="implementing fix")
    diagnosis = state.get("diagnosis", "")
    jira_key = state.get("jira_key", "")
    verify_feedback = state.get("verify_feedback", "")

    feedback_section = ""
    if verify_feedback:
        feedback_section = (
            f"\n\n## Verification Feedback\n"
            f"The previous fix attempt didn't pass verification. The reviewer said:\n"
            f"{verify_feedback}\n"
            f"Fix the remaining issues."
        )

    prompt = load_prompt(
        "fix_code",
        diagnosis=diagnosis,
        jira_key=jira_key,
        feedback_section=feedback_section,
    )
    response = call_turn(
        invoke,
        prompt,
        family=Family.CLAUDE,
        model=_cm(state),
        max_turns=10,
        allowed_tools=["Read", "Write", "Edit", "Bash", "Glob", "Grep"],
    )
    if not response.success:
        return {"fix_implementation": f"[Fix error: {response.error}]"}
    return {"fix_implementation": response.content}


def fix_simplify_node(state: FixState, *, invoke: AuthorizedInvoke | None = None) -> dict:
    """Strip any unnecessary changes from the fix."""
    p = _backends.get_active_progress()
    if p:
        p.progress("fix", "simplify", detail="stripping unnecessary changes")
    prompt = load_prompt("fix_simplify")
    response = call_turn(
        invoke,
        prompt,
        family=Family.CLAUDE,
        model=_cm(state),
        max_turns=5,
        allowed_tools=["Read", "Write", "Edit", "Bash", "Glob", "Grep"],
    )
    if not response.success:
        return {"simplify_result": f"[Simplify error: {response.error}]"}
    return {"simplify_result": response.content}


def fix_checks_node(state: FixState) -> dict:
    """Run automated checks for the fix."""
    p = _backends.get_active_progress()
    if p:
        p.progress("fix", "checks", detail="running automated checks")
    root = _project_root()
    results = []

    for label, cmd in [
        ("cargo build", "cargo build --workspace 2>&1"),
        ("cargo clippy", "cargo clippy --workspace -- -D warnings 2>&1"),
        ("cargo fmt", "cargo fmt --all -- --check 2>&1"),
        ("cargo test", "cargo test --workspace 2>&1"),
    ]:
        output = _run_shell(cmd, cwd=root, timeout=300)
        passed = "EXIT CODE" not in output and "ERROR" not in output
        status = "PASS" if passed else "FAIL"
        results.append(f"  {label}: {status}")
        if not passed:
            results.append(f"    {output[: _backends.CTX_TITLE]}")

    # Run issue-specific verification commands from Jira spec
    jira_description = state.get("jira_description", "")
    verification_cmds = _extract_verification_commands(jira_description)
    if verification_cmds:
        results.append("")
        results.append("Issue-Specific Verification:")
        for cmd in verification_cmds:
            output = _run_shell(cmd, cwd=root, timeout=300)
            passed = "EXIT CODE" not in output and "ERROR" not in output
            status = "PASS" if passed else "FAIL"
            label = cmd[:60] + ("..." if len(cmd) > 60 else "")
            results.append(f"  {label}: {status}")
            if not passed:
                results.append(f"    {output[: _backends.CTX_TITLE]}")

    return {"check_results": "Automated Checks:\n" + "\n".join(results)}


def verify_approval_node(
    state: FixState, *, invoke: AuthorizedInvoke | None = None
) -> Command[Literal["fix_code", "fix_create_pr"]]:
    """Human gate: verify the fix works. Generates formatted UAT summary.

    Routes to fix_code (rework) or fix_create_pr (approved).
    """
    from langgraph.types import interrupt

    check_results = state.get("check_results", "")
    jira_key = state.get("jira_key", "")
    branch = state.get("branch", "")
    diagnosis = state.get("diagnosis", "")
    verify_feedback = state.get("verify_feedback", "")
    bug_description = state.get("bug_description", "")

    files_changed = _run_shell("git diff mvp --name-only", timeout=10)

    is_retest = bool(verify_feedback)
    uat_summary = _generate_uat_summary(
        jira_key,
        branch,
        f"Bug fix: {bug_description}",
        check_results,
        files_changed,
        is_retest=is_retest,
        previous_feedback=verify_feedback,
        invoke=invoke,
    )

    decision = interrupt(
        {
            "type": "verify_approval",
            "jira_key": jira_key,
            "branch": branch,
            "diagnosis_summary": diagnosis[: _backends.CTX_TITLE],
            "uat_summary": uat_summary,
            "check_results": check_results,
            "files_changed": files_changed,
            "message": (
                "Verify the fix using the UAT test cases above.\n"
                "Respond with: approve / reject / fix <feedback>"
            ),
        }
    )

    if isinstance(decision, str) and decision.startswith("fix"):
        feedback = decision[len("fix") :].strip()
        return Command(
            goto="fix_code", update={"verify_feedback": feedback, "uat_summary": uat_summary}
        )

    return Command(goto="fix_create_pr", update={"verify_feedback": "", "uat_summary": uat_summary})


def fix_create_pr_node(state: FixState) -> dict:
    """Create a PR to mvp for the bug fix."""
    p = _backends.get_active_progress()
    if p:
        p.progress("fix", "pr", detail="creating pull request")
    branch = state.get("branch", "")
    jira_key = state.get("jira_key", "")
    bug_desc = state.get("bug_description", "")
    diagnosis = state.get("diagnosis", "")
    check_results = state.get("check_results", "")

    _run_shell(f"git push -u origin {branch}", timeout=30)

    pr_body = (
        f"## Bug Fix\\n"
        f"Fixes {jira_key}: {bug_desc[: _backends.CTX_TITLE]}\\n\\n"
        f"## Root Cause\\n{diagnosis[: _backends.CTX_TITLE]}\\n\\n"
        f"## Checks\\n```\\n{check_results[: _backends.CTX_SNIPPET]}\\n```\\n\\n"
        f"## Test Plan\\n- [ ] Bug no longer reproduces\\n- [ ] Regression test added\\n- [ ] Automated checks pass\\n\\n"
    )
    result = _run_shell(
        f"gh pr create --base mvp --head {branch} "
        f'--title "fix: {jira_key} {bug_desc[:50]}" '
        f'--body "{pr_body}"',
        timeout=30,
    )

    pr_url = ""
    for line in result.split("\n"):
        if "github.com" in line and "/pull/" in line:
            pr_url = line.strip()
            break

    return {"pr_url": pr_url or result}


def fix_report_node(state: FixState, *, invoke: AuthorizedInvoke | None = None) -> dict:
    """Final fix report. Updates Jira and transitions to Done."""
    p = _backends.get_active_progress()
    if p:
        p.progress("fix", "report", detail="generating final report")
    jira_key = state.get("jira_key", "")
    branch = state.get("branch", "")
    pr_url = state.get("pr_url", "")
    check_results = state.get("check_results", "")
    diagnosis = state.get("diagnosis", "")

    commit_hash = _run_shell("git rev-parse --short HEAD", timeout=10).strip()
    files_changed = _run_shell("git diff mvp --name-only", timeout=10).strip()

    report = (
        f"## Fix Complete — {jira_key}\n\n"
        f"**Branch:** {branch}\n"
        f"**PR:** {pr_url}\n\n"
        f"### Root Cause\n{diagnosis[: _backends.CTX_TITLE]}\n\n"
        f"### Check Results\n{check_results}\n\n"
        f"Awaiting PR review and merge."
    )

    if jira_key:
        closing_section = (
            f"## Fix Implementation\n\n"
            f"**Root cause:** {diagnosis[: _backends.CTX_TITLE]}\n\n"
            f"**Key files:**\n{files_changed}\n\n"
            f"**Commit:** {commit_hash}\n"
            f"**PR:** {pr_url}"
        )

        update_prompt = (
            f"First, use mcp__mcp-atlassian__jira_get_issue to read the current description "
            f"of {jira_key}. Then use mcp__mcp-atlassian__jira_update_issue to update the "
            f"description by appending the following section to the end. "
            f"Preserve all existing content — only append.\n\n"
            f"Section to append:\n\n{closing_section}"
        )
        update_resp = call_turn(
            invoke,
            update_prompt,
            family=Family.CLAUDE,
            model="sonnet",
            max_turns=3,
            allowed_tools=[
                "mcp__mcp-atlassian__jira_get_issue",
                "mcp__mcp-atlassian__jira_update_issue",
            ],
        )
        if not update_resp.success:
            log.info(
                "cli",
                msg=f"[Warning] Failed to update {jira_key} description: {update_resp.error}",
            )

        transition_prompt = (
            f"First, use mcp__mcp-atlassian__jira_get_transitions to get available "
            f"transitions for {jira_key}. Then use mcp__mcp-atlassian__jira_transition_issue "
            f"to move it to 'Done'. Use the numeric transition ID from the first call."
        )
        transition_resp = call_turn(
            invoke,
            transition_prompt,
            family=Family.CLAUDE,
            model="sonnet",
            max_turns=3,
            allowed_tools=[
                "mcp__mcp-atlassian__jira_get_transitions",
                "mcp__mcp-atlassian__jira_transition_issue",
            ],
        )
        if not transition_resp.success:
            log.info(
                "cli",
                msg=f"[Warning] Failed to transition {jira_key} to Done: {transition_resp.error}",
            )
        else:
            _sync_parent_status(jira_key, "Done", invoke=invoke)

    return {"report": report}
