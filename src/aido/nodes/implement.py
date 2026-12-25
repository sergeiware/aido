"""Implement graph nodes (with human gates)."""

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
    _cm,
    _extract_jira_section,
    _extract_verification_commands,
    _generate_uat_summary,
    _get_graph_config,
    _project_root,
    _run_shell,
    _sync_parent_status,
)
from aido.state import ImplementState

log = structlog.get_logger("aido.nodes.implement")


def implement_research_node(
    state: ImplementState, *, invoke: AuthorizedInvoke | None = None
) -> dict:
    """Research best practices and prior art before planning.

    Uses Gemini web search to find implementation patterns, library docs,
    and community solutions relevant to the spec. Results feed into plan_node.
    Gracefully degrades -- returns empty string on failure so planning continues.
    """
    p = _backends.get_active_progress()
    if p:
        p.progress("implement", "research", detail="searching for best practices")
    spec = state.get("spec", "")
    jira_description = state.get("jira_description", "")

    search_prompt = f"Best practices and implementation patterns for: {spec}"
    if jira_description:
        search_prompt += f"\n\nContext:\n{jira_description[:2000]}"

    cfg = _get_graph_config(state)
    response = _research_config.invoke_with_fallback(
        cfg.gemini_models,
        make_family_caller(invoke, Family.GEMINI),
        search_prompt,
        timeout_s=cfg.gemini_timeout_s,
        node_name="implement_research",
    )
    if not response.success:
        return {"research_findings": ""}
    return {"research_findings": response.content}


def create_branch_node(state: ImplementState, *, invoke: AuthorizedInvoke | None = None) -> dict:
    """Create feature branch from mvp. Read Jira issue spec and transition to In Progress."""
    p = _backends.get_active_progress()
    if p:
        jira_key = state.get("jira_key", "")
        p.progress("implement", "branch", detail=f"creating branch for {jira_key}")
    jira_key = state.get("jira_key", "PROJ-000")

    # --- Read Jira issue description and transition to In Progress ---
    jira_description = ""
    if jira_key and jira_key != "PROJ-000":
        # Read the Jira issue description
        read_prompt = (
            f"Use mcp__mcp-atlassian__jira_get_issue to read issue {jira_key} "
            f"with fields='*all'. Return the full description text."
        )
        read_resp = call_turn(
            invoke,
            read_prompt,
            family=Family.CLAUDE,
            model="sonnet",
            max_turns=3,
            allowed_tools=["mcp__mcp-atlassian__jira_get_issue"],
        )
        if read_resp.success:
            jira_description = read_resp.content

        # Transition to In Progress (get transitions first, then transition)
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

    # --- Create feature branch ---
    spec = state.get("spec", jira_key)

    # On resume, state["branch"] may already be set from a prior run
    existing_branch = state.get("branch", "")
    if existing_branch:
        _run_shell(f"git checkout {existing_branch}", timeout=10)
        return {"spec": spec, "branch": existing_branch, "jira_description": jira_description}

    spec_slug = spec[:40].lower().replace(" ", "-").replace("/", "-")
    spec_slug = "".join(c for c in spec_slug if c.isalnum() or c == "-")
    branch = f"feature/{jira_key}-{spec_slug}"

    _run_shell("git checkout mvp && git pull origin mvp", timeout=30)
    result = _run_shell(f"git checkout -b {branch}", timeout=10)

    if "EXIT CODE" in result and "already exists" in result:
        _run_shell(f"git checkout {branch}", timeout=10)

    return {"spec": spec, "branch": branch, "jira_description": jira_description}


def read_jira_only_node(state: ImplementState, *, invoke: AuthorizedInvoke | None = None) -> dict:
    """Read Jira spec and transition to In Progress (no branch creation).

    Used for non-dev work (docs, tooling, markdown) that commits directly to mvp.
    """
    p = _backends.get_active_progress()
    if p:
        p.progress("implement", "jira_read", detail="reading Jira spec")
    jira_key = state.get("jira_key", "PROJ-000")

    jira_description = ""
    if jira_key and jira_key != "PROJ-000":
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

    # Ensure we're on mvp and up to date
    _run_shell("git checkout mvp && git pull origin mvp", timeout=30)

    return {
        "spec": state.get("spec", jira_key),
        "branch": "mvp",
        "jira_description": jira_description,
    }


def commit_to_mvp_node(state: ImplementState) -> dict:
    """Commit and push changes directly to mvp (for non-dev work)."""
    p = _backends.get_active_progress()
    if p:
        p.progress("implement", "commit", detail="committing to mvp")
    jira_key = state.get("jira_key", "")
    spec = state.get("spec", "")

    # Stage all changed files
    _run_shell("git add -A", timeout=10)

    # Check if there are changes to commit
    status = _run_shell("git status --porcelain", timeout=10).strip()
    if not status:
        log.info("cli", msg="[Info] No changes to commit.")
        return {"pr_url": "(no changes)"}

    # Commit with Jira key
    slug = spec[:60].replace('"', '\\"')
    commit_msg = f"docs: {jira_key} {slug}"
    _run_shell(f'git commit -m "{commit_msg}"', timeout=30)
    _run_shell("git push origin mvp", timeout=30)

    return {"pr_url": "(committed directly to mvp)"}


def plan_node(state: ImplementState, *, invoke: AuthorizedInvoke | None = None) -> dict:
    """Generate implementation plan via Gemini (large context for spec analysis).

    Uses both the Jira description (authoritative spec) and CLI spec (supplementary context).
    """
    p = _backends.get_active_progress()
    if p:
        p.progress("implement", "plan", detail="generating implementation plan")
    spec = state["spec"]
    jira_description = state.get("jira_description", "")
    feedback = state.get("plan_feedback", "")

    feedback_section = ""
    if feedback:
        feedback_section = (
            f"\n\n## Previous Plan Feedback\n"
            f"The human reviewer provided this feedback. Revise the plan accordingly:\n"
            f"{feedback}"
        )

    jira_section = ""
    scope_section = ""
    constraints_section = ""
    out_of_scope_section = ""
    if jira_description:
        jira_section = f"\n\n## Jira Issue Specification (Authoritative)\n{jira_description}"

        # Extract structured sections to constrain the plan
        file_scope = _extract_jira_section(jira_description, "Scope")
        constraints = _extract_jira_section(jira_description, "Constraints")
        out_of_scope = _extract_jira_section(jira_description, "Out of Scope")

        if file_scope:
            scope_section = (
                f"\n\n## File Scope (MUST follow — only touch these files)\n{file_scope}"
            )
        if constraints:
            constraints_section = (
                f"\n\n## Constraints (MUST follow — these are hard rules)\n{constraints}"
            )
        if out_of_scope:
            out_of_scope_section = (
                f"\n\n## Out of Scope (DO NOT include any of these in the plan)\n{out_of_scope}"
            )

    research_section = ""
    research_findings = state.get("research_findings", "")
    if research_findings:
        research_section = (
            f"\n\n## Research Findings (Best Practices & Prior Art)\n"
            f"Consider these findings when designing your plan:\n{research_findings}"
        )

    prompt = (
        f"You are a senior Rust/TypeScript architect. Given this feature spec, "
        f"create a detailed implementation plan with:\n"
        f"1. Files to create/modify (ONLY those listed in the Scope section if provided)\n"
        f"2. Key types and traits to define\n"
        f"3. Implementation order\n"
        f"4. Test strategy\n\n"
        f"IMPORTANT: If a Scope section is provided, your plan MUST only touch files listed there. "
        f"If a Constraints section is provided, treat each constraint as a hard rule. "
        f"If an Out of Scope section is provided, explicitly exclude those items.\n\n"
        f"Be concise. Output a numbered plan.\n\n"
        f"## Feature Spec (Supplementary Context)\n{spec}"
        f"{jira_section}{scope_section}{constraints_section}{out_of_scope_section}"
        f"{research_section}{feedback_section}"
    )
    cfg = _get_graph_config(state)
    response = _research_config.invoke_with_fallback(
        cfg.gemini_models,
        make_family_caller(invoke, Family.GEMINI),
        prompt,
        timeout_s=cfg.gemini_timeout_s,
        node_name="plan",
    )
    if not response.success:
        return {"plan": f"[Plan error: {response.error}]"}
    return {"plan": response.content}


def plan_approval_node(
    state: ImplementState,
) -> Command[Literal["plan", "implement", "write_tests"]]:
    """Human gate: approve, revise, or reject the implementation plan.

    Routes to plan (revise), write_tests (dev flow), or implement (no-branch flow).
    """
    from langgraph.types import interrupt

    plan = state.get("plan", "")
    decision = interrupt(
        {
            "type": "plan_approval",
            "plan": plan,
            "message": "Review the implementation plan. Respond with: approve / reject / revise <feedback>",
        }
    )

    if isinstance(decision, str) and decision.startswith("revise"):
        feedback = decision[len("revise") :].strip()
        return Command(goto="plan", update={"plan_feedback": feedback})

    # Approved — route based on flow type
    if state.get("no_branch"):
        return Command(goto="implement", update={"plan_feedback": ""})
    return Command(goto="write_tests", update={"plan_feedback": ""})


def write_tests_node(state: ImplementState, *, invoke: AuthorizedInvoke | None = None) -> dict:
    """TDD: generate failing tests from the approved plan and Jira acceptance criteria."""
    p = _backends.get_active_progress()
    if p:
        p.progress("implement", "write_tests", detail="generating failing tests (TDD)")
    plan = state.get("plan", "")
    jira_description = state.get("jira_description", "")
    jira_key = state.get("jira_key", "")

    # Extract structured test-relevant sections from Jira description
    acceptance_criteria = _extract_jira_section(jira_description, "Acceptance Criteria")
    test_strategy = _extract_jira_section(jira_description, "Test Strategy")

    ac_section = ""
    if acceptance_criteria:
        ac_section = (
            f"\n\n## Acceptance Criteria (map each Given/When/Then to a test function)\n"
            f"{acceptance_criteria}\n\n"
            f"For each Given/When/Then block above, create a test function named:\n"
            f"  test_{{given_description}}_{{when_action}}_{{then_expectation}}\n"
            f"Example: given_empty_registry_when_register_resource_then_resource_available\n"
        )

    strategy_section = ""
    if test_strategy:
        strategy_section = (
            f"\n\n## Test Strategy (from Jira spec — follow these layer guidelines)\n"
            f"{test_strategy}\n"
        )

    prompt = (
        f"You are writing tests FIRST (TDD style) for the following implementation plan.\n\n"
        f"## Rules\n"
        f"- Write tests that compile but FAIL (the production code doesn't exist yet)\n"
        f"- Use `todo!()` for types/functions that don't exist yet if needed to make tests compile\n"
        f"- Each Given/When/Then acceptance criterion must map to at least one test\n"
        f"- Follow the naming convention: test_{{given}}_{{when}}_{{then}}\n"
        f"- Use realistic data from JSON configs in configs/ where applicable — do NOT fabricate inline data\n"
        f"- Assert behavior through the public API, not implementation details\n"
        f"- Integration tests should round-trip through serde (serialize -> deserialize -> assert)\n"
        f'- Commit the test files with message: "test(core): {jira_key} add failing tests"\n\n'
        f"## Implementation Plan\n{plan}\n\n"
        f"## Jira Specification (full description)\n{jira_description}\n"
        f"{ac_section}{strategy_section}"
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
        return {"test_code": f"[Test generation error: {response.error}]"}
    return {"test_code": response.content}


def implement_node(state: ImplementState, *, invoke: AuthorizedInvoke | None = None) -> dict:
    """Implement the plan via Claude Code (multi-turn with tool use)."""
    p = _backends.get_active_progress()
    if p:
        p.progress("implement", "code", detail="implementing plan")
    plan = state.get("plan", "")
    spec = state["spec"]
    jira_key = state.get("jira_key", "")
    jira_description = state.get("jira_description", "")

    # Extract structured sections for implementation boundaries
    scope_rules = ""
    constraint_rules = ""
    boundary_rules = ""

    if jira_description:
        file_scope = _extract_jira_section(jira_description, "Scope")
        constraints = _extract_jira_section(jira_description, "Constraints")
        out_of_scope = _extract_jira_section(jira_description, "Out of Scope")

        if file_scope:
            scope_rules = (
                f"\n\n## File Scope (ONLY touch these files)\n{file_scope}\n"
                f"Do NOT create or modify files outside this list."
            )
        if constraints:
            constraint_rules = (
                f"\n\n## Constraints (hard rules — violating any is a bug)\n{constraints}"
            )
        if out_of_scope:
            boundary_rules = f"\n\n## Out of Scope (DO NOT implement any of these)\n{out_of_scope}"

    prompt = (
        f"Implement the following plan. Write production-quality Rust code.\n"
        f"Follow these rules:\n"
        f"- String IDs + registry pattern for extensible types\n"
        f"- JSON configs via serde for all game content\n"
        f"- Traits for extension points\n"
        f"- No hardcoded game content\n"
        f"- Make atomic commits with '{jira_key}' in the message\n\n"
        f"## Spec\n{spec}\n\n"
        f"## Plan\n{plan}"
        f"{scope_rules}{constraint_rules}{boundary_rules}"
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
        return {"implementation": f"[Implementation error: {response.error}]"}
    return {"implementation": response.content}


def simplify_node(state: ImplementState, *, invoke: AuthorizedInvoke | None = None) -> dict:
    """Run /simplify -- strip AI slop, scope creep, over-engineering."""
    p = _backends.get_active_progress()
    if p:
        p.progress("implement", "simplify", detail="stripping AI slop")
    prompt = (
        "Review all uncommitted changes in the working tree. For each changed file, check for "
        "and fix:\n"
        "- Unnecessary wrapper types or abstractions not required by the spec\n"
        "- Builder patterns where a simple constructor suffices\n"
        "- Error types that will only ever have one variant\n"
        "- Defensive code for scenarios the spec excludes\n"
        "- Verbose comments restating what the code says\n"
        "- Feature flags or config for things that don't vary\n"
        "- Trait implementations with no current consumer\n"
        "- TODO/FIXME placeholders\n"
        "- Dead code or unused imports\n\n"
        "Fix issues directly. Be aggressive about removing unnecessary complexity. "
        "Commit the simplification changes."
    )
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


def automated_checks_node(state: ImplementState) -> dict:
    """Run automated quality checks -- hard gate.

    Runs standard checks (build, clippy, fmt, test, coverage) plus any
    issue-specific verification commands from the Jira spec's Verification section.
    """
    p = _backends.get_active_progress()
    if p:
        p.progress("implement", "checks", detail="running build + test + clippy")
    root = _project_root()
    results = []

    for label, cmd in [
        ("cargo build", "cargo build --workspace 2>&1"),
        ("cargo clippy", "cargo clippy --workspace -- -D warnings 2>&1"),
        ("cargo fmt", "cargo fmt --all -- --check 2>&1"),
        ("cargo test", "cargo test --workspace 2>&1"),
        ("cargo tarpaulin", "cargo tarpaulin --workspace --fail-under 70 --skip-clean 2>&1"),
        # TODO: Add when web/ and WASM targets exist:
        # ("wasm tests", "wasm-pack test --headless --chrome 2>&1"),
        # ("web typecheck", "cd web && npx tsc --noEmit 2>&1"),
        # ("web tests", "cd web && npx vitest run 2>&1"),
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
            # Use the command itself as the label (truncated)
            label = cmd[:60] + ("..." if len(cmd) > 60 else "")
            results.append(f"  {label}: {status}")
            if not passed:
                results.append(f"    {output[: _backends.CTX_TITLE]}")

    return {"check_results": "Automated Checks:\n" + "\n".join(results)}


def uat_approval_node(
    state: ImplementState, *, invoke: AuthorizedInvoke | None = None
) -> Command[Literal["implement", "commit_to_mvp", "create_pr"]]:
    """Human gate: UAT testing. Generate formatted summary and wait for approval.

    Routes to implement (fix), create_pr (dev flow), or commit_to_mvp (no-branch flow).
    """
    from langgraph.types import interrupt

    check_results = state.get("check_results", "")
    spec = state["spec"]
    jira_key = state.get("jira_key", "")
    branch = state.get("branch", "")
    uat_feedback = state.get("uat_feedback", "")

    files_changed = _run_shell("git diff mvp --name-only", timeout=10)

    is_retest = bool(uat_feedback)
    uat_summary = _generate_uat_summary(
        jira_key,
        branch,
        spec,
        check_results,
        files_changed,
        is_retest=is_retest,
        previous_feedback=uat_feedback,
        invoke=invoke,
    )

    decision = interrupt(
        {
            "type": "uat_approval",
            "jira_key": jira_key,
            "branch": branch,
            "uat_summary": uat_summary,
            "check_results": check_results,
            "files_changed": files_changed,
            "message": (
                "UAT Review. Test the implementation manually using the test cases above.\n"
                "Respond with: approve / reject / fix <feedback>"
            ),
        }
    )

    if isinstance(decision, str) and decision.startswith("fix"):
        feedback = decision[len("fix") :].strip()
        return Command(
            goto="implement", update={"uat_feedback": feedback, "uat_summary": uat_summary}
        )

    # Approved — route based on flow type
    updates = {"uat_feedback": "", "uat_summary": uat_summary}
    if state.get("no_branch"):
        return Command(goto="commit_to_mvp", update=updates)
    return Command(goto="create_pr", update=updates)


def create_pr_node(state: ImplementState) -> dict:
    """Create a PR to mvp branch."""
    p = _backends.get_active_progress()
    if p:
        p.progress("implement", "pr", detail="creating pull request")
    branch = state.get("branch", "")
    jira_key = state.get("jira_key", "")
    spec = state["spec"]
    check_results = state.get("check_results", "")

    # Push branch
    _run_shell(f"git push -u origin {branch}", timeout=30)

    # Create PR via gh CLI
    pr_body = (
        f"## Summary\\n"
        f"Implements {jira_key}: {spec[: _backends.CTX_TITLE]}\\n\\n"
        f"## Checks\\n```\\n{check_results[: _backends.CTX_SNIPPET]}\\n```\\n\\n"
        f"## Test Plan\\n- [ ] Manual UAT verified\\n- [ ] Automated checks pass\\n\\n"
    )
    result = _run_shell(
        f"gh pr create --base mvp --head {branch} "
        f'--title "{jira_key}: {spec[:60]}" '
        f'--body "{pr_body}"',
        timeout=30,
    )

    pr_url = ""
    for line in result.split("\n"):
        if "github.com" in line and "/pull/" in line:
            pr_url = line.strip()
            break

    return {"pr_url": pr_url or result}


def implement_report_node(state: ImplementState, *, invoke: AuthorizedInvoke | None = None) -> dict:
    """Final implementation report. Appends closing section to Jira and transitions to Done."""
    jira_key = state.get("jira_key", "")
    branch = state.get("branch", "")
    pr_url = state.get("pr_url", "")
    check_results = state.get("check_results", "")

    # Get commit hash for the closing section
    commit_hash = _run_shell("git rev-parse --short HEAD", timeout=10).strip()

    # Get changed files for the closing section
    files_changed = _run_shell("git diff mvp --name-only", timeout=10).strip()

    report = (
        f"## Implementation Complete — {jira_key}\n\n"
        f"**Branch:** {branch}\n"
        f"**PR:** {pr_url}\n\n"
        f"### Check Results\n{check_results}\n\n"
        f"Awaiting PR review and merge."
    )

    # --- Append closing section to Jira description and transition to Done ---
    if jira_key:
        closing_section = (
            f"## Implementation\n\n"
            f"**What was built:** {state.get('spec', '')}\n\n"
            f"**Key files:**\n{files_changed}\n\n"
            f"**Commit:** {commit_hash}\n"
            f"**PR:** {pr_url}"
        )

        # Read current description and append closing section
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

        # Transition to Done (get transitions first)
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


def post_pr_comment_node(state: ImplementState, *, invoke: AuthorizedInvoke | None = None) -> dict:
    """Post a comment on the Jira issue with the PR URL."""
    p = _backends.get_active_progress()
    if p:
        p.progress("implement", "jira_comment", detail="posting PR to Jira")
    jira_key = state.get("jira_key", "")
    pr_url = state.get("pr_url", "")

    if not jira_key or not pr_url:
        return {}

    content = f"PR created: {pr_url}"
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
        log.info("cli", msg=f"[Warning] Failed to post PR comment to {jira_key}: {response.error}")

    return {}
