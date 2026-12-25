"""Go graph — full SDLC orchestration pipeline.

Clean-sheet design: flow nodes call backends directly with pipeline-optimized
prompts. No wrapping of existing standalone graphs (except research, which is
mature). Each flow node is a typed function with Input/Output contracts.

See go graph-design.md for architecture.
See go graph-implementation-plan.md for phase details.
"""

from __future__ import annotations

import os
from dataclasses import asdict
from typing import Literal, TypedDict

import structlog
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from aido.go_config import (
    STACK_UNKNOWN,
    ComplexityLevel,
    GoConfig,
    ImplementOutput,
    PlanOutput,
    ProjectStack,
    ResearchOutput,
    ReviewOutput,
    VerifyOutput,
    classify_complexity,
    detect_project_stack,
)

log = structlog.get_logger("aido.go")


# --- Exceptions ---


class PreflightError(RuntimeError):
    """Raised when a required external dependency is missing before graph execution."""


# --- Helpers ---

import re as _re

_JIRA_KEY_PATTERN = _re.compile(r"^[A-Z][A-Z0-9]+-\d+$")


def is_jira_key(task_id: str) -> bool:
    """Return True if task_id looks like a Jira issue key (e.g., PROJ-123)."""
    return bool(_JIRA_KEY_PATTERN.match(task_id))


_AI_CLI_CONFIG_PATH = os.path.expanduser("~/.config/ai-cli-utils/config.toml")


def check_ai_cli_config() -> None:
    """Raise PreflightError if the ai-cli-utils config file is absent."""
    if not os.path.exists(_AI_CLI_CONFIG_PATH):
        raise PreflightError(
            "ai-cli-utils is not configured. Run 'ai setup' to set up Gemini API keys and auth."
        )


# --- State ---


class GoGraphState(TypedDict, total=False):
    """Top-level state for the go graph FSM.

    Uses TypedDict so LangGraph properly merges partial updates from nodes.
    All fields are optional (total=False) — nodes return only the keys they change.
    """

    # Intake
    task_spec: str
    task_id: str  # Generic task identifier (Jira key, slug, or auto-generated)
    task_description: str  # External description (from Jira or user-provided)
    complexity: str
    run_mode: str
    project_stack: dict  # Serialized ProjectStack — detected build/test commands

    # Phase outputs (serialized dataclass dicts)
    research_output: dict
    plan_output: dict
    implement_output: dict
    verify_output: dict
    review_output: dict
    pr_url: str

    # Control flow
    phase: str
    retry_count: int
    branch: str
    plan_feedback: str
    start_from: str  # Skip to this phase (set by --from flag)
    stop_after: str  # Stop after this phase (set by --to flag)
    halt_reason: str  # Set when the run ends failed: "verify_failed" | "review_rejected"

    # Reflection
    reflection_summary: str
    past_friction: str
    research_friction: dict  # Friction metrics bubbled up from research sub-graph
    execution_events: list  # Friction events from sub-graphs for terminal L4 reflection

    # Phase-boundary triage
    phase_triage_results: dict  # {phase_name: {score, issues, timestamp}}

    # Tracking
    run_stats: dict

    # Unified config (serialized GoConfig)
    go_config: dict

    # Project context (loaded by preflight node)
    project_brief: str
    project_architecture: str

    # Quota tiers (set by preflight, read by downstream nodes)
    claude_quota_tier: str  # NORMAL | CAUTIOUS | RESTRICTED | EXHAUSTED
    gemini_quota_tier: str
    skip_gemini: bool  # True when Gemini quota is EXHAUSTED
    gemini_model_override: str  # Flash fallback when Gemini is RESTRICTED


# Type alias for clarity in node signatures
State = dict


# --- Config ---


def _get_go_config(state: State) -> GoConfig:
    """Extract GoConfig from state, falling back to defaults."""
    raw = state.get("go_config")
    if raw and isinstance(raw, dict):
        return GoConfig.from_dict(raw)
    return GoConfig()


def _build_context_section(state: State, brief_limit: int = 2000, arch_limit: int = 4000) -> str:
    """Build project context prompt section from preflight-loaded docs."""
    brief = state.get("project_brief", "")
    architecture = state.get("project_architecture", "")
    section = ""
    if brief:
        section += f"## Project Brief\n{brief[:brief_limit]}\n\n"
    if architecture:
        section += f"## Architecture Constraints\n{architecture[:arch_limit]}\n\n"
    return section


def _get_stack(state: State) -> ProjectStack:
    """Extract ProjectStack from state, falling back to STACK_UNKNOWN."""
    raw = state.get("project_stack")
    if raw and isinstance(raw, dict) and raw.get("name"):
        return ProjectStack.from_dict(raw)
    return STACK_UNKNOWN


# --- Pre-flight Validation (Phase 3) ---


def preflight(state: State) -> dict:
    """Validate project context docs exist before the pipeline starts.

    Zero-cost check (file existence only, no LLM). Loads brief and
    architecture doc content into state for downstream nodes.
    """
    check_ai_cli_config()

    cfg = _get_go_config(state)
    project_root = os.environ.get("AIDO_PROJECT_ROOT", "")
    results: dict = {}

    def _resolve(path: str) -> str:
        """Resolve a relative path against project root."""
        if os.path.isabs(path):
            return path
        if project_root:
            return os.path.join(project_root, path)
        return path

    def _read_doc(path: str, label: str) -> str:
        """Read a doc file, returning content or empty string with warning."""
        resolved = _resolve(path)
        if not os.path.exists(resolved):
            log.warning(
                "preflight_doc_missing",
                msg=f"  [preflight] WARNING: {label} not found: {resolved}",
                label=label,
                path=resolved,
            )
            return ""
        try:
            with open(resolved) as f:
                content = f.read()
            if not content.strip():
                log.warning(
                    "preflight_doc_empty",
                    msg=f"  [preflight] WARNING: {label} is empty: {resolved}",
                    label=label,
                    path=resolved,
                )
                return ""
            log.info(
                "preflight_doc_loaded",
                msg=f"  [preflight] {label}: {resolved} ({len(content)} chars)",
                label=label,
                path=resolved,
                content_len=len(content),
            )
            return content
        except OSError as e:
            log.warning(
                "preflight_doc_unreadable",
                msg=f"  [preflight] WARNING: {label} unreadable: {e}",
                label=label,
                error=str(e),
            )
            return ""

    # Required docs
    brief = _read_doc(cfg.context.brief, "Project brief")
    architecture = _read_doc(cfg.context.architecture, "Architecture doc")

    results["project_brief"] = brief[:10000]  # cap for context budget
    results["project_architecture"] = architecture[:20000]

    # CLAUDE.md check (always required)
    claude_md = _resolve("CLAUDE.md")
    if os.path.exists(claude_md):
        log.info("preflight_claude_md_found", msg="  [preflight] CLAUDE.md: found")
    else:
        log.warning(
            "preflight_claude_md_missing",
            msg=f"  [preflight] WARNING: CLAUDE.md not found at {claude_md}",
            path=claude_md,
        )

    # Historical archived roadmap (optional, post-Beads cutover)
    roadmap_path = _resolve(cfg.context.roadmap)
    if os.path.exists(roadmap_path):
        log.info(
            "preflight_roadmap_found",
            msg="  [preflight] Historical roadmap archive: found",
        )

    # Quota gate — read Claude and Gemini tier from platform integration; adjust depth if constrained
    try:
        from aido.quota_platform import (
            get_quota_tiers as _get_quota_tiers,
        )
        from aido.quota_platform import (
            is_quota_stale as _is_quota_stale,
        )
    except ImportError:

        def _is_quota_stale() -> bool:
            return False

        def _get_quota_tiers(force_refresh: bool = False) -> tuple[str, str]:
            return ("NORMAL", "NORMAL")

    # If cached quota is stale (>30 min), force synchronous re-fetch
    if _is_quota_stale():
        log.info("preflight_quota_stale", msg="  [preflight] quota data stale — re-fetching...")
        claude_tier, gemini_tier = _get_quota_tiers(force_refresh=True)
    else:
        claude_tier, gemini_tier = _get_quota_tiers()

    results["claude_quota_tier"] = claude_tier
    results["gemini_quota_tier"] = gemini_tier

    log.info(
        "preflight_quota",
        msg=f"  [preflight] quota: Claude={claude_tier} | Gemini={gemini_tier}",
        claude_tier=claude_tier,
        gemini_tier=gemini_tier,
    )

    # Gemini model adjustments
    if gemini_tier == "EXHAUSTED":
        results["skip_gemini"] = True
    elif gemini_tier == "RESTRICTED":
        results["gemini_model_override"] = "gemini-3-flash-preview"

    # Human gate for constrained quota states
    if claude_tier in ("CAUTIOUS", "RESTRICTED", "EXHAUSTED") or gemini_tier in (
        "CAUTIOUS",
        "RESTRICTED",
        "EXHAUSTED",
    ):
        _tier_gate_str = (
            f"Claude quota: {claude_tier} | Gemini quota: {gemini_tier}\n"
            "This run may be impacted. Continue?"
        )
        from langgraph.types import interrupt as _interrupt

        response = _interrupt(
            {
                "type": "quota_gate",
                "message": _tier_gate_str,
                "claude_tier": claude_tier,
                "gemini_tier": gemini_tier,
                "options": ["continue", "abort"],
            }
        )
        if response == "abort" or (
            isinstance(response, dict) and response.get("action") == "abort"
        ):
            raise SystemExit("Run aborted by user at quota gate.")

    return results


# --- Intake ---


def intake_classify(state: State) -> dict:
    """Classify task complexity and route to the appropriate pipeline depth.

    Uses heuristic pre-screening (no LLM cost) to classify as
    simple/medium/complex. Detects project stack from AIDO_PROJECT_ROOT.
    """
    spec = state.get("task_spec", "")
    task_desc = state.get("task_description", "")
    description = task_desc or spec

    # Count ACs if description has them
    ac_count = description.lower().count("- [ ]") + description.lower().count("acceptance criteria")

    complexity = classify_complexity(description, ac_count=ac_count)

    # Detect project stack — CLI override > pre-populated > auto-detect
    go_cfg = _get_go_config(state)
    stack_override = go_cfg.stack_override
    if stack_override and stack_override != "auto":
        from aido.go_config import STACK_NODE, STACK_PYTHON, STACK_RUST

        _STACK_MAP = {"rust": STACK_RUST, "node": STACK_NODE, "python": STACK_PYTHON}
        stack = _STACK_MAP.get(stack_override, STACK_UNKNOWN)
        log.info(
            "intake_stack_override",
            msg=f"  [intake] Stack override: {stack.name}",
            stack=stack.name,
        )
    else:
        existing_stack = state.get("project_stack")
        if existing_stack and existing_stack.get("name"):
            stack = ProjectStack.from_dict(existing_stack)
        else:
            project_root = os.environ.get("AIDO_PROJECT_ROOT", "")
            stack = detect_project_stack(project_root)

    log.info(
        "intake_complexity",
        msg=f"  [intake] Complexity: {complexity.value}",
        complexity=complexity.value,
    )
    log.info("intake_stack", msg=f"  [intake] Stack: {stack.name}", stack=stack.name)
    log.info("intake_spec", msg=f"  [intake] Spec: {spec[:100]}...", spec_preview=spec[:100])

    return {
        "complexity": complexity.value,
        "project_stack": stack.to_dict(),
        "phase": "research",
    }


# --- Stub Flow Nodes (Phase 1 — replaced with real nodes in Phase 2-3) ---


def research_flow_stub(state: State) -> dict:
    """Stub: would invoke research graph."""
    spec = state.get("task_spec", "")[:80]
    log.info(
        "stub_research_flow",
        msg=f"  [stub] research_flow: would research '{spec}'",
        spec=spec,
    )
    return {
        "research_output": asdict(
            ResearchOutput(
                findings="(stub) Research findings would appear here.",
                relevant_files=[],
                constraints=[],
            )
        ),
        "phase": "plan",
    }


def plan_flow_stub(state: State) -> dict:
    """Stub: would generate advisory plan with symbol-level targets."""
    log.info("stub_plan_flow", msg="  [stub] plan_flow: would generate advisory plan + test specs")
    return {
        "plan_output": asdict(
            PlanOutput(
                targets=[
                    {"file": "stub_file", "symbol": "stub_fn", "intent": "stub", "constraints": []}
                ],
                test_specs=["test that stub_fn returns expected value"],
                intent_summary="(stub) Implementation plan would appear here.",
                negative_knowledge="",
            )
        ),
        "phase": "plan_gate",
    }


def implement_flow_stub(state: State) -> dict:
    """Stub: would implement with inner verification tools."""
    log.info("stub_implement_flow", msg="  [stub] implement_flow: would implement with inner tools")
    return {
        "implement_output": asdict(
            ImplementOutput(
                changed_files=["stub_file"],
                git_diff="(stub diff)",
                inner_tool_results={"check": "pass"},
                test_pass=True,
            )
        ),
        "phase": "verify",
    }


def verify_outer_stub(state: State) -> dict:
    """Stub: would run outer build + test verification."""
    log.info("stub_verify_outer", msg="  [stub] verify_outer: would run build + test")
    return {
        "verify_output": asdict(
            VerifyOutput(
                build_pass=True,
                test_pass=True,
                errors=[],
            )
        ),
        "phase": "review",
    }


def review_flow_stub(state: State) -> dict:
    """Stub: would review code changes against verification data."""
    log.info("stub_review_flow", msg="  [stub] review_flow: would review (verification-led)")
    return {
        "review_output": asdict(
            ReviewOutput(
                approved=True,
                findings=[],
                summary="(stub) Review approved.",
            )
        ),
        "phase": "uat_gate",
    }


def commit_changes_stub(state: State) -> dict:
    """Stub: would create per-task branch, git add + commit."""
    task_id = state.get("task_id", "STUB")
    log.info("stub_commit_changes", msg="  [stub] commit_changes: would commit changes")
    return {"phase": "pr", "branch": f"build/main/{task_id.lower()}"}


def pr_flow_stub(state: State) -> dict:
    """Stub: would create PR via git push + gh pr create."""
    log.info("stub_pr_flow", msg="  [stub] pr_flow: would create PR")
    return {
        "pr_url": "(stub) https://github.com/example/pr/1",
        "phase": "reflect",
    }


def reflect_flow_stub(state: State) -> dict:
    """Stub: would run L4 terminal reflection."""
    log.info("stub_reflect_flow", msg="  [stub] reflect_flow: would run terminal L4 reflection")
    return {
        "reflection_summary": "(stub) Reflection summary.",
        "phase": "done",
    }


# --- Real Flow Nodes (Phase 2) ---


def research_flow(state: State) -> dict:
    """Invoke the compiled research graph and extract structured output.

    This is the ONE place we wrap an existing graph — the research pipeline
    is mature (dual-strategist, gap analysis, cross-review, convergence).
    """
    log.debug("node_entry", graph="go", node="research_flow", task_id=state.get("task_id", ""))
    import uuid

    from aido.graphs_research import build_research_graph
    from aido.research_config import load_research_config

    spec = state.get("task_spec", "")
    task_desc = state.get("task_description", "")
    task_id = state.get("task_id", "")
    query = f"Research for implementation: {task_desc or spec}"

    # Use research config from go config (overridable via YAML or --research-config flag)
    go_cfg = _get_go_config(state)
    cfg = load_research_config(go_cfg.research_config_path)

    research_graph = build_research_graph()
    thread_id = f"meta-research-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}

    # Only pass jira_key to research graph if task_id is actually a Jira key.
    # This prevents the research graph from trying to read_jira for generic IDs.
    jira_key_for_research = task_id if is_jira_key(task_id) else ""

    initial_state = {
        "research_prompt": query,
        "jira_key": jira_key_for_research,
        "jira_description": task_desc,
        "research_config": cfg.to_dict(),
        "max_loops": cfg.max_loops or 2,
        "current_loop": 1,
        "report_path": "",
        "test_mode": False,
    }

    log.info(
        "research_flow_invoke",
        msg=f"  [research_flow] Invoking research graph (thread: {thread_id})",
        thread_id=thread_id,
    )

    # Run the research graph, capturing execution events for terminal reflection
    result = {}
    execution_events: list[str] = []
    for chunk in research_graph.stream(initial_state, config=config, stream_mode="updates"):
        for node_name, updates in chunk.items():
            if isinstance(updates, dict):
                result.update(updates)
                # Capture friction signals as execution events
                stats = updates.get("run_stats", {})
                if stats.get("claude_error"):
                    execution_events.append(f"[{node_name}] claude error: {stats['claude_error']}")
                if stats.get("gemini_error"):
                    execution_events.append(f"[{node_name}] gemini error: {stats['gemini_error']}")
                if stats.get("gemini_skipped"):
                    execution_events.append(f"[{node_name}] gemini skipped (solo mode fallback)")

    # Extract friction metrics from research sub-graph's run_stats.
    # Research nodes write specific keys (gemini_error, claude_error, gemini_skipped)
    # — not generic fallback_count/retries. Map actual keys to friction signals.
    run_stats = result.get("run_stats", {})
    research_friction = {
        "fallbacks": int(bool(run_stats.get("gemini_skipped"))),
        "retries": 0,  # research graph doesn't expose retry counts
        "timeouts": 0,  # timeouts handled internally by invoke_with_fallback
        "errors": int(bool(run_stats.get("claude_error")))
        + int(bool(run_stats.get("gemini_error"))),
        "loops_completed": result.get("current_loop", 1),
        "converged": result.get("converged", False),
    }

    # Extract structured output
    findings = (
        result.get("merged_report", "")
        or result.get("report_content", "")
        or result.get("claude_findings", "")
    )
    log.info(
        "research_flow_done",
        msg=f"  [research_flow] Done — {len(findings)} chars of findings",
        findings_len=len(findings),
    )

    return {
        "research_output": asdict(
            ResearchOutput(
                findings=findings[:20000],  # cap for downstream context budget
                relevant_files=[],  # TODO: extract from findings
                constraints=[],
            )
        ),
        "research_friction": research_friction,
        "execution_events": execution_events,
        "phase": "plan",
    }


def plan_flow(state: State) -> dict:
    """Generate an advisory plan with symbol-level targets + test specs.

    Purpose-built for the SDLC pipeline — calls invoke_claude directly
    with a pipeline-optimized prompt. NOT a wrapper around aido implement's
    internal planning.
    """
    log.debug("node_entry", graph="go", node="plan_flow", task_id=state.get("task_id", ""))
    from aido.cli_backends import invoke_claude

    research = state.get("research_output", {})
    task_desc = state.get("task_description", "") or state.get("task_spec", "")
    past_friction = state.get("past_friction", "")
    plan_feedback = state.get("plan_feedback", "")
    stack = _get_stack(state)

    findings_section = research.get("findings", "(no research findings)")[:8000]

    feedback_section = ""
    if plan_feedback:
        feedback_section = f"\n## Previous Plan Feedback\n{plan_feedback}\n"

    friction_section = ""
    if past_friction:
        friction_section = f"\n## Past Friction (from reflection store)\n{past_friction[:2000]}\n"

    context_section = _build_context_section(state, brief_limit=2000, arch_limit=4000)

    ext = stack.file_ext or ".ext"
    prompt = (
        "You are generating an implementation plan for the project.\n\n"
        f"{context_section}"
        f"## Task\n{task_desc[:4000]}\n\n"
        f"## Research Findings\n{findings_section}\n"
        f"{feedback_section}"
        f"{friction_section}\n"
        "## Instructions\n"
        "1. Identify the specific files and symbols (functions, classes, methods) to modify or create\n"
        "2. For each target, describe the INTENT (what it should do) and CONSTRAINTS (what it must not break)\n"
        "3. Generate test specifications — describe tests that verify the implementation is correct\n"
        "4. Note any negative knowledge — approaches you considered and rejected, and why\n\n"
        "Output JSON:\n"
        "{\n"
        f'  "targets": [{{"file": "path/to/file{ext}", "symbol": "function_name", '
        '"intent": "what to do", "constraints": ["must not break X"]}],\n'
        '  "test_specs": ["test that X does Y when Z", ...],\n'
        '  "intent_summary": "one paragraph overview",\n'
        '  "negative_knowledge": "approaches considered and rejected"\n'
        "}\n"
    )

    # Dynamic max_turns: complex tasks need more turns for the LLM to produce
    # a complete JSON plan. AG-CITE failed at max_turns=3 for a 5-component spec.
    complexity = state.get("complexity", "medium")
    plan_max_turns = {"simple": 2, "medium": 3, "complex": 5}.get(complexity, 3)

    # Model from config (first in the list is primary, rest are fallbacks)
    go_cfg = _get_go_config(state)
    plan_model = go_cfg.models.plan[0] if go_cfg.models.plan else "sonnet"

    log.info(
        "plan_flow_invoke",
        msg=(
            f"  [plan_flow] Generating advisory plan + test specs "
            f"(model={plan_model}, max_turns={plan_max_turns})"
        ),
        model=plan_model,
        max_turns=plan_max_turns,
    )
    response = invoke_claude(prompt, model=plan_model, max_turns=plan_max_turns)

    if not response.success or not response.content:
        log.error(
            "plan_flow_failed",
            msg=f"  [plan_flow] Failed: {response.error}",
            error=response.error,
        )
        return {
            "plan_output": asdict(
                PlanOutput(
                    targets=[],
                    test_specs=[],
                    intent_summary=f"Plan generation failed: {response.error}",
                )
            ),
            "phase": "plan_gate",
        }

    # Parse JSON from response
    import json as _json
    import re

    content = response.content
    # Strip markdown fences if present
    fence_match = re.search(r"```(?:json)?\s*\n?(.*?)```", content, re.DOTALL)
    if fence_match:
        content = fence_match.group(1).strip()

    try:
        parsed = _json.loads(content)
    except _json.JSONDecodeError:
        # Fallback: treat the whole response as the plan
        fallback_summary = (
            response.content[:2000]
            if response.content.strip()
            else (
                "Plan generation returned unparseable empty response. "
                "The LLM may have hit a context limit or returned no JSON. "
                "Try re-running or simplifying the task spec."
            )
        )
        parsed = {
            "targets": [],
            "test_specs": [],
            "intent_summary": fallback_summary,
            "negative_knowledge": "",
        }

    plan = PlanOutput(
        targets=parsed.get("targets", []),
        test_specs=parsed.get("test_specs", []),
        intent_summary=parsed.get("intent_summary", ""),
        negative_knowledge=parsed.get("negative_knowledge", ""),
    )

    log.info(
        "plan_flow_done",
        msg=f"  [plan_flow] Plan: {len(plan.targets)} targets, {len(plan.test_specs)} test specs",
        target_count=len(plan.targets),
        test_spec_count=len(plan.test_specs),
    )
    return {
        "plan_output": asdict(plan),
        "phase": "plan_gate",
    }


def implement_flow(state: State) -> dict:
    """Implement the plan using Claude with inner verification tools.

    Purpose-built for the SDLC pipeline. Calls invoke_claude with
    language-appropriate build/test commands. NOT a wrapper around aido implement.
    """
    log.debug("node_entry", graph="go", node="implement_flow", task_id=state.get("task_id", ""))
    import subprocess

    from aido.cli_backends import invoke_claude

    plan = state.get("plan_output", {})
    task_context = state.get("task_description", "") or state.get("task_spec", "")
    review_feedback = state.get("implement_output", {}).get("review_feedback", "")
    retry_count = state.get("retry_count", 0)
    stack = _get_stack(state)
    project_root = os.environ.get("AIDO_PROJECT_ROOT", "") or None

    # Snapshot git HEAD before invoke_claude — the LLM may commit during implementation.
    # After implementation, we diff against this ref to capture ALL changes (staged,
    # unstaged, and committed by the LLM).
    try:
        pre_impl_head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            cwd=project_root,
            check=False,
        ).stdout.strip()
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pre_impl_head = ""

    targets_text = ""
    for t in plan.get("targets", []):
        targets_text += f"- {t.get('file', '?')}: {t.get('symbol', '?')} — {t.get('intent', '?')}\n"
        for c in t.get("constraints", []):
            targets_text += f"  Constraint: {c}\n"

    test_specs_text = "\n".join(f"- {s}" for s in plan.get("test_specs", []))

    feedback_section = ""
    if review_feedback and retry_count > 0:
        feedback_section = (
            f"\n## Review Feedback (retry {retry_count})\n"
            f"The previous implementation was rejected. Fix these issues:\n"
            f"{review_feedback}\n"
        )

    context_section = _build_context_section(state, brief_limit=1500, arch_limit=3000)

    prompt = (
        "You are implementing a feature for the project.\n\n"
        f"{context_section}"
        f"## Task\n{task_context[:3000]}\n\n"
        f"## Implementation Targets\n{targets_text}\n\n"
        f"## Test Specifications (your termination criteria)\n{test_specs_text}\n\n"
        f"## Plan Intent\n{plan.get('intent_summary', '')}\n"
        f"{feedback_section}\n"
        "## Instructions\n"
        f"{stack.implement_instructions()}\n\n"
        "Work through the targets one at a time. Use the tools available to you."
    )

    log.info(
        "implement_flow_invoke",
        msg=(
            f"  [implement_flow] Implementing "
            f"({len(plan.get('targets', []))} targets, retry={retry_count})"
        ),
        target_count=len(plan.get("targets", [])),
        retry_count=retry_count,
    )

    # Model and max_turns from config
    go_cfg_impl = _get_go_config(state)
    impl_model = go_cfg_impl.models.implement[0] if go_cfg_impl.models.implement else "sonnet"
    impl_max_turns = go_cfg_impl.retry.implement_max_turns

    response = invoke_claude(
        prompt,
        model=impl_model,
        max_turns=impl_max_turns,
        allowed_tools=["Read", "Write", "Edit", "Glob", "Grep", "Bash"],
    )

    if not response.success:
        log.error(
            "implement_flow_failed",
            msg=f"  [implement_flow] invoke_claude failed: {response.error}",
            error=response.error,
        )
        return {
            "implement_output": asdict(
                ImplementOutput(
                    changed_files=[],
                    git_diff="",
                    inner_tool_results={
                        "check": "fail",
                        "response_success": False,
                        "error": str(response.error),
                    },
                    test_pass=False,
                )
            ),
            "phase": "verify",
        }

    # Extract implementation results — diff against pre-implement HEAD to catch
    # both unstaged changes AND commits made by invoke_claude during implementation.
    diff_ref = f"{pre_impl_head}..HEAD" if pre_impl_head else "HEAD"
    try:
        # First try: diff against pre-implement ref (catches LLM commits)
        diff_result = subprocess.run(
            ["git", "diff", "--stat", diff_ref],
            capture_output=True,
            text=True,
            timeout=10,
            cwd=project_root,
            check=False,
        )
        changed_files = [
            line.split("|")[0].strip() for line in diff_result.stdout.splitlines() if "|" in line
        ]
        diff_text = subprocess.run(
            ["git", "diff", diff_ref],
            capture_output=True,
            text=True,
            timeout=10,
            cwd=project_root,
            check=False,
        ).stdout[:10000]

        # Also check unstaged changes (LLM may have left uncommitted work)
        if not changed_files:
            diff_result = subprocess.run(
                ["git", "diff", "--stat"],
                capture_output=True,
                text=True,
                timeout=10,
                cwd=project_root,
                check=False,
            )
            changed_files = [
                line.split("|")[0].strip()
                for line in diff_result.stdout.splitlines()
                if "|" in line
            ]
            diff_text = subprocess.run(
                ["git", "diff"],
                capture_output=True,
                text=True,
                timeout=10,
                cwd=project_root,
                check=False,
            ).stdout[:10000]
    except (subprocess.TimeoutExpired, FileNotFoundError):
        changed_files = []
        diff_text = ""

    # Run check command (language-appropriate).
    # TASK-0: no silent fallthrough — refuse to run with empty AIDO_PROJECT_ROOT.
    check_pass = False
    if stack.check_cmd:
        _check_cwd = os.environ.get("AIDO_PROJECT_ROOT", "")
        if not _check_cwd:
            raise ValueError(
                "implement_flow check_cmd requires AIDO_PROJECT_ROOT to be set "
                "(TASK-0 — prevents git/linter ops leaking into enclosing repo)."
            )
        try:
            check_result = subprocess.run(
                stack.check_cmd,
                capture_output=True,
                text=True,
                timeout=60,
                cwd=_check_cwd,
                check=False,
            )
            check_pass = check_result.returncode == 0
        except (subprocess.TimeoutExpired, FileNotFoundError):
            check_pass = False
    else:
        check_pass = True  # no check command → assume OK

    impl_output = ImplementOutput(
        changed_files=changed_files,
        git_diff=diff_text,
        inner_tool_results={
            "check": "pass" if check_pass else "fail",
            "check_tool": stack.check_description,
            "response_success": response.success,
        },
        test_pass=check_pass,
    )

    log.info(
        "implement_flow_done",
        msg=(
            f"  [implement_flow] Done — {len(changed_files)} files changed, "
            f"check: {'pass' if check_pass else 'fail'}"
        ),
        changed_count=len(changed_files),
        check_pass=check_pass,
    )

    return {
        "implement_output": asdict(impl_output),
        "phase": "verify",
    }


# --- Summary Extractors ---


def _summarize_research(result: dict) -> ResearchOutput:
    """Extract structured research output, discarding scratchpad."""
    return ResearchOutput(
        findings=str(result.get("findings", ""))[:20000],
        relevant_files=result.get("relevant_files", []),
        constraints=result.get("constraints", []),
    )


def _summarize_plan(result: dict) -> PlanOutput:
    """Extract structured plan output."""
    return PlanOutput(
        targets=result.get("targets", []),
        test_specs=result.get("test_specs", []),
        intent_summary=str(result.get("intent_summary", ""))[:2000],
        negative_knowledge=str(result.get("negative_knowledge", ""))[:1000],
    )


def _summarize_implement(result: dict) -> ImplementOutput:
    """Extract structured implement output, cap diff size."""
    return ImplementOutput(
        changed_files=result.get("changed_files", []),
        git_diff=str(result.get("git_diff", ""))[:10000],
        inner_tool_results=result.get("inner_tool_results", {}),
        test_pass=result.get("test_pass", False),
    )


# --- Phase 3 Flow Nodes ---


def _run_cmd(cmd: list[str], project_root: str, timeout: int = 300) -> tuple[bool, str, str]:
    """Run a subprocess command, returning (success, stdout, stderr).

    Requires a non-empty ``project_root`` — no silent fallthrough to the
    caller's cwd. Commands like ``git`` would otherwise walk up the
    filesystem and operate on whichever repo the Python process happens
    to be in (e.g. a pytest runner's worktree), leaking branches and
    polluting shared config in the enclosing repo. See TASK-0.
    """
    import subprocess

    if not cmd:
        return True, "", ""  # no command → auto-pass
    if not project_root:
        raise ValueError(
            "_run_cmd requires a non-empty project_root; empty cwd risks "
            "leaking git operations into the enclosing repo. "
            f"Command was: {' '.join(cmd)}"
        )
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=project_root,
            check=False,
        )
        return result.returncode == 0, result.stdout, result.stderr
    except subprocess.TimeoutExpired:
        return False, "", f"{' '.join(cmd)} timed out ({timeout}s)"
    except FileNotFoundError:
        return False, "", f"{cmd[0]} not found"


def verify_outer(state: State) -> dict:
    """Run outer verification: build + test using the detected project stack.

    These are the slow checks that run as a separate graph node.
    Inner tools (check, lint) already ran inside implement_flow.
    """
    log.debug("node_entry", graph="go", node="verify_outer", task_id=state.get("task_id", ""))
    project_root = os.environ.get("AIDO_PROJECT_ROOT", "")

    # Re-detect stack — implement may have created build files (e.g., Cargo.toml)
    # that didn't exist at intake time.
    fresh_stack = detect_project_stack(project_root) if project_root else STACK_UNKNOWN
    stale_stack = _get_stack(state)
    if fresh_stack.name not in ("unknown", stale_stack.name):
        log.info(
            "verify_outer_stack_redetected",
            msg=f"  [verify_outer] Stack re-detected: {stale_stack.name} → {fresh_stack.name}",
            previous_stack=stale_stack.name,
            new_stack=fresh_stack.name,
        )
        stack = fresh_stack
    else:
        stack = stale_stack
    errors_all: list[dict] = []

    # Build
    if stack.build_cmd:
        log.info(
            "verify_outer_build",
            msg=f"  [verify_outer] Running {stack.build_description}...",
            description=stack.build_description,
        )
        build_pass, _build_stdout, build_stderr = _run_cmd(stack.build_cmd, project_root)
        if not build_pass:
            errors_all.append(
                {
                    "file": "",
                    "line": 0,
                    "message": build_stderr[:500] or "build failed",
                    "severity": "error",
                }
            )
        log.info(
            "verify_outer_build_result",
            msg=f"  [verify_outer] Build: {'pass' if build_pass else 'FAIL'}",
            build_pass=build_pass,
        )
    else:
        build_pass = True  # no build command → auto-pass
        log.info(
            "verify_outer_build_skipped",
            msg="  [verify_outer] Build: skipped (no build command)",
        )

    # Test (only if build passes)
    test_pass = False
    if build_pass and stack.test_cmd:
        log.info(
            "verify_outer_test",
            msg=f"  [verify_outer] Running {stack.test_description}...",
            description=stack.test_description,
        )
        test_pass, test_stdout, test_stderr = _run_cmd(stack.test_cmd, project_root)
        if not test_pass:
            # Include first few lines of stderr as error context
            err_lines = (test_stderr or test_stdout or "tests failed").strip().splitlines()[:5]
            for line in err_lines:
                errors_all.append(
                    {"file": "", "line": 0, "message": line.strip(), "severity": "error"}
                )
        log.info(
            "verify_outer_test_result",
            msg=f"  [verify_outer] Tests: {'pass' if test_pass else 'FAIL'}",
            test_pass=test_pass,
        )
    elif build_pass:
        test_pass = True  # no test command → auto-pass
        log.info(
            "verify_outer_test_skipped",
            msg="  [verify_outer] Tests: skipped (no test command)",
        )

    verify = VerifyOutput(
        build_pass=build_pass,
        test_pass=test_pass,
        errors=errors_all,
    )

    result = {
        "verify_output": asdict(verify),
        "phase": "review",
    }
    # Propagate re-detected stack to downstream nodes (review, pr)
    if stack.name != stale_stack.name:
        result["project_stack"] = stack.to_dict()
    return result


def review_flow(state: State) -> dict:
    """Review code changes — verification-led, not opinion-led.

    Purpose-built for the SDLC pipeline. Prompt includes external
    verification signals (build, test, lint results). The review is
    grounded in deterministic data, not LLM opinion.
    """
    log.debug("node_entry", graph="go", node="review_flow", task_id=state.get("task_id", ""))
    from aido.cli_backends import invoke_claude
    from aido.shared.diagnostics import format_errors_for_prompt

    impl = state.get("implement_output", {})
    verify = state.get("verify_output", {})
    plan = state.get("plan_output", {})

    raw_diff = impl.get("git_diff", "(no diff)")
    changed_files = impl.get("changed_files", [])
    # Measure before truncation so dynamic max_turns reflects real diff size
    diff_len = len(raw_diff)
    n_files = len(changed_files)
    git_diff = raw_diff[:8000]
    intent = plan.get("intent_summary", "")
    test_specs = plan.get("test_specs", [])

    # Format verification data
    verify_errors = verify.get("errors", [])
    errors_text = format_errors_for_prompt(verify_errors) if verify_errors else "No errors."
    build_status = "PASS" if verify.get("build_pass") else "FAIL"
    test_status = "PASS" if verify.get("test_pass") else "FAIL"
    inner_results = impl.get("inner_tool_results", {})

    constraints_section = _build_context_section(state, brief_limit=0, arch_limit=3000)

    prompt = (
        "You are reviewing code changes for the project.\n\n"
        f"{constraints_section}"
        f"## Plan Intent\n{intent}\n\n"
        f"## Test Specifications (from plan)\n" + "\n".join(f"- {s}" for s in test_specs) + "\n\n"
        "## Changed Files\n" + "\n".join(f"- {f}" for f in changed_files) + "\n\n"
        f"## Git Diff\n```\n{git_diff}\n```\n\n"
        f"## Verification Results\n"
        f"- Build: {build_status}\n"
        f"- Tests: {test_status}\n"
        f"- Inner tools: {inner_results}\n"
        f"- Diagnostics:\n{errors_text}\n\n"
        "## Instructions\n"
        "Review the implementation against the plan intent and test specifications.\n"
        "Your review MUST be grounded in the verification data above — not opinion.\n"
        "For each issue found, cite the specific file, line, and what's wrong.\n\n"
        "Output JSON:\n"
        "{\n"
        '  "approved": true/false,\n'
        '  "findings": [{"file": "...", "line": N, "issue": "...", '
        '"severity": "error|warning|info", "suggestion": "..."}],\n'
        '  "summary": "one paragraph"\n'
        "}\n"
    )

    # Dynamic max_turns based on diff size — large diffs need more turns to read files
    review_max_turns = min(3 + diff_len // 2000 + n_files // 3, 10)

    # Model from config
    go_cfg_review = _get_go_config(state)
    review_model = go_cfg_review.models.review[0] if go_cfg_review.models.review else "sonnet"

    log.info(
        "review_flow_invoke",
        msg=f"  [review_flow] Reviewing (model={review_model}, max_turns={review_max_turns})",
        model=review_model,
        max_turns=review_max_turns,
    )
    response = invoke_claude(prompt, model=review_model, max_turns=review_max_turns)

    if not response.success or not response.content:
        log.error(
            "review_flow_failed",
            msg=f"  [review_flow] Failed: {response.error}",
            error=response.error,
        )
        return {
            "review_output": asdict(
                ReviewOutput(
                    approved=False,
                    summary=f"Review failed: {response.error}",
                )
            ),
            "phase": "uat_gate",
        }

    # Parse JSON
    import json as _json
    import re

    content = response.content
    fence_match = re.search(r"```(?:json)?\s*\n?(.*?)```", content, re.DOTALL)
    if fence_match:
        content = fence_match.group(1).strip()

    try:
        parsed = _json.loads(content)
    except _json.JSONDecodeError:
        parsed = {
            "approved": False,
            "findings": [],
            "summary": f"Unparseable review: {response.content[:500]}",
        }

    review = ReviewOutput(
        approved=parsed.get("approved") is True,
        findings=parsed.get("findings", []),
        summary=parsed.get("summary", ""),
    )

    status = "APPROVED" if review.approved else "REJECTED"
    log.info(
        "review_flow_done",
        msg=f"  [review_flow] {status} — {len(review.findings)} findings",
        status=status,
        finding_count=len(review.findings),
    )
    return {
        "review_output": asdict(review),
        "phase": "uat_gate",
    }


def _derive_commit_type(spec: str, intent: str) -> str:
    """Derive conventional commit type from task context."""
    combined = (spec + " " + intent).lower()
    if any(kw in combined for kw in ("fix", "bug", "patch", "repair", "broken")):
        return "fix"
    if any(kw in combined for kw in ("doc", "readme", "comment", "docs")):
        return "docs"
    if any(kw in combined for kw in ("refactor", "rename", "restructure", "cleanup")):
        return "refactor"
    if any(kw in combined for kw in ("chore", "config", "ci", "build system")):
        return "chore"
    return "feat"


def commit_changes(state: State) -> dict:
    """Create per-task branch, stage, and commit changes in the project root.

    Runs between uat_gate and pr. Creates a build/{base}/{task-id} branch
    so pr_flow can create a PR back to the base branch. If the current branch
    is already a per-task branch (contains the task_id), skips branch creation.
    """
    project_root = os.environ.get("AIDO_PROJECT_ROOT", "")
    task_id = state.get("task_id", "")
    plan = state.get("plan_output", {})
    intent = plan.get("intent_summary", "unknown change")
    go_cfg = _get_go_config(state)
    base_branch = go_cfg.base_branch or "main"

    # Build commit message
    commit_type = _derive_commit_type(state.get("task_spec", ""), intent)
    prefix = f"{commit_type}({task_id})" if task_id else commit_type
    commit_msg = f"{prefix}: {intent[:70]}\n\nGenerated by aido go"

    # Detect current branch
    ok, stdout, _ = _run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"], project_root, timeout=10)
    current_branch = stdout.strip() if ok else ""

    # In "direct" mode: commit straight to base branch (default — graph review is the quality gate)
    # In "pr" mode: create per-task branch for PR creation
    pr_mode = go_cfg.pr_mode or "direct"
    task_branch = current_branch
    if pr_mode == "pr" and task_id and task_id.lower() not in current_branch.lower():
        task_branch = f"build/{base_branch}/{task_id}".lower()
        ok, _, stderr = _run_cmd(["git", "checkout", "-b", task_branch], project_root, timeout=10)
        if ok:
            log.info(
                "commit_changes_branch_created",
                msg=f"  [commit_changes] Created branch: {task_branch}",
                branch=task_branch,
            )
        else:
            ok, _, _ = _run_cmd(["git", "checkout", task_branch], project_root, timeout=10)
            if ok:
                log.info(
                    "commit_changes_branch_switched",
                    msg=f"  [commit_changes] Switched to existing branch: {task_branch}",
                    branch=task_branch,
                )
            else:
                log.warning(
                    "commit_changes_branch_failed",
                    msg=f"  [commit_changes] WARNING: branch creation failed: {stderr[:200]}",
                    stderr=stderr[:200],
                )
                task_branch = current_branch

    ok, _, stderr = _run_cmd(["git", "add", "-A"], project_root, timeout=10)
    if not ok:
        log.warning(
            "commit_changes_add_failed",
            msg=f"  [commit_changes] WARNING: git add failed: {stderr}",
            stderr=stderr,
        )
        return {"phase": "pr", "halt_reason": f"git add failed: {stderr[:200]}"}

    ok, stdout, stderr = _run_cmd(["git", "commit", "-m", commit_msg], project_root, timeout=30)
    combined_out = f"{stdout}\n{stderr}".lower()
    if ok:
        log.info(
            "commit_changes_committed",
            msg=f"  [commit_changes] Committed: {commit_msg.splitlines()[0]}",
            subject=commit_msg.splitlines()[0],
        )
    elif "nothing to commit" in combined_out:
        log.info(
            "commit_changes_nothing",
            msg="  [commit_changes] No changes to commit",
        )
    else:
        log.warning(
            "commit_changes_failed",
            msg=f"  [commit_changes] WARNING: commit failed: {stderr[:200]}",
            stderr=stderr[:200],
        )
        return {
            "phase": "pr",
            "halt_reason": f"git commit failed: {(stderr or stdout)[:200]}",
        }

    result_dict: dict = {"phase": "pr"}
    if task_branch:
        result_dict["branch"] = task_branch
    return result_dict


def pr_flow(state: State) -> dict:
    """Create PR via git push + gh pr create."""
    import subprocess

    plan = state.get("plan_output", {})
    impl = state.get("implement_output", {})
    review = state.get("review_output", {})
    task_id = state.get("task_id", "")
    branch = state.get("branch", "")

    intent = plan.get("intent_summary", "")
    changed = impl.get("changed_files", [])
    review_summary = review.get("summary", "")

    # Build PR body
    pr_title = f"{task_id}: {intent[:60]}" if task_id else intent[:70]
    pr_body = (
        f"## Summary\n{intent}\n\n"
        f"## Changed Files\n" + "\n".join(f"- {f}" for f in changed) + "\n\n"
        f"## Review\n{review_summary}\n\n"
        f"Generated by `aido go`"
    )

    # Read base branch from GoConfig (default: main)
    go_cfg = _get_go_config(state)
    base_branch = go_cfg.base_branch or "main"

    # Push + optionally create PR — must run in the target project directory
    project_root = os.environ.get("AIDO_PROJECT_ROOT", "") or None
    pr_mode = go_cfg.pr_mode or "direct"

    if pr_mode == "direct":
        # Direct mode: just push to remote, no PR
        log.info(
            "pr_flow_direct_push",
            msg=f"  [pr_flow] Pushing to {base_branch} (direct mode — no PR)...",
            base_branch=base_branch,
        )
        try:
            push = subprocess.run(
                ["git", "push"],
                capture_output=True,
                text=True,
                timeout=30,
                cwd=project_root,
                check=False,
            )
            # The result used to be discarded, so a REJECTED push (non-fast-forward,
            # no upstream, auth failure — all non-zero exits, not exceptions) still
            # reported success and the run continued as if the work had shipped.
            if push.returncode == 0:
                pr_url = "(direct push — no PR created)"
            else:
                detail = (push.stderr or push.stdout or "").strip().splitlines()
                pr_url = f"(push failed: {detail[-1] if detail else f'exit {push.returncode}'})"
                log.error(
                    "pr_flow_direct_push_failed",
                    msg=f"  [pr_flow] git push FAILED (exit {push.returncode}) — nothing shipped",
                    returncode=push.returncode,
                    stderr=(push.stderr or "").strip(),
                )
        except (FileNotFoundError, subprocess.TimeoutExpired) as e:
            pr_url = f"(push failed: {e})"
    else:
        # PR mode: push per-task branch, create PR
        log.info(
            "pr_flow_push_and_create",
            msg=f"  [pr_flow] Pushing and creating PR (base: {base_branch})...",
            base_branch=base_branch,
        )
        try:
            if branch:
                branch_push = subprocess.run(
                    ["git", "push", "-u", "origin", branch],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    cwd=project_root,
                    check=False,
                )
                # Result was discarded here too: a failed branch push fell straight
                # through to `gh pr create`, which then failed for a *different*
                # reason ("no commits between..."), hiding the actual cause.
                if branch_push.returncode != 0:
                    stderr = (branch_push.stderr or "").strip()
                    log.error(
                        "pr_flow_branch_push_failed",
                        msg=f"  [pr_flow] git push of {branch} FAILED — not attempting PR",
                        branch=branch,
                        returncode=branch_push.returncode,
                        stderr=stderr,
                    )
                    pr_url = f"(push failed: {stderr[:200]})"
                    log.info("pr_flow_done", msg=f"  [pr_flow] PR: {pr_url}", pr_url=pr_url)
                    return {"pr_url": pr_url, "phase": "reflect"}
            pr_cmd = [
                "gh",
                "pr",
                "create",
                "--title",
                pr_title,
                "--body",
                pr_body,
                "--base",
                base_branch,
            ]
            result = subprocess.run(
                pr_cmd,
                capture_output=True,
                text=True,
                timeout=30,
                cwd=project_root,
                check=False,
            )
            pr_url = (
                result.stdout.strip()
                if result.returncode == 0
                else f"(PR creation failed: {result.stderr[:200]})"
            )
        except FileNotFoundError:
            pr_url = (
                "(PR creation failed: `gh` CLI not found. "
                "Install it with `brew install gh` and authenticate with `gh auth login`.)"
            )
        except subprocess.TimeoutExpired:
            pr_url = "(PR creation failed: git push or gh pr create timed out after 30s)"

    log.info("pr_flow_done", msg=f"  [pr_flow] PR: {pr_url}", pr_url=pr_url)
    return {
        "pr_url": pr_url,
        "phase": "reflect",
    }


def reflect_flow_real(state: State) -> dict:
    """Terminal reflection — only fires L4 if notable friction occurred.

    Respects the reflection budget: clean runs with no retries, fallbacks,
    or errors skip L4 entirely. This prevents over-reflection on successful runs.
    """
    from aido.reflection import (
        AccumulatedFriction,
        RunMetrics,
        run_l4_reflection,
        should_reflect,
    )

    thread_id = state.get("task_id", "meta-run")
    retry_count = state.get("retry_count", 0)

    # Build friction summary from triage results
    triage = state.get("phase_triage_results", {})
    low_scores = sum(1 for v in triage.values() if v.get("score", 10) < 4)

    # Merge research sub-graph friction into accumulated metrics
    rf = state.get("research_friction", {})

    # Check if reflection is warranted
    accumulated = AccumulatedFriction(
        total_retries=retry_count + rf.get("retries", 0),
        total_errors=low_scores + rf.get("errors", 0),
        total_fallbacks=rf.get("fallbacks", 0),
        total_timeouts=rf.get("timeouts", 0),
    )

    if not should_reflect(accumulated):
        summary = "Clean run — reflection skipped (no notable friction)."
        log.info(
            "reflect_flow_skipped",
            msg=f"  [reflect_flow] {summary}",
            summary=summary,
        )
        return {
            "reflection_summary": summary,
            "phase": "done",
        }

    # Build RunMetrics for L4
    metrics = RunMetrics(
        run_id=thread_id,
        graph_type="meta",
        depth=state.get("complexity", "medium"),
        mode="meta",
        retry_count=retry_count,
    )

    log.info(
        "reflect_flow_running",
        msg="  [reflect_flow] Running terminal L4 reflection (friction detected)",
    )

    # Collect execution events from sub-graphs (research friction events)
    events = list(state.get("execution_events", []))
    # Add go-graph-level events
    if retry_count > 0:
        events.append(f"[go_graph] {retry_count} implement-review retries")
    for phase_name, triage_data in triage.items():
        if triage_data.get("score", 10) < 4:
            events.append(
                f"[go_graph] {phase_name} triage poor: score={triage_data['score']}, "
                f"issues={triage_data.get('issues', [])}"
            )

    try:
        go_cfg = _get_go_config(state)
        changes = run_l4_reflection(
            run_metrics=metrics,
            research_config={},
            execution_events=events,
            graph_type="meta",
            run_id=thread_id,
            model=go_cfg.reflection.l4_model,
        )
        summary_parts = []
        for c in changes:
            if c.applied:
                summary_parts.append(f"Applied: {c.parameter} {c.current_value}→{c.proposed_value}")
            else:
                summary_parts.append(f"Proposed: {c.parameter} ({c.tier})")
        summary = "; ".join(summary_parts) if summary_parts else "No friction detected."
    except Exception as e:  # noqa: BLE001 — reflection failure produces error summary; run continues with degraded diagnostics
        summary = f"Reflection failed: {e}"

    log.info(
        "reflect_flow_done",
        msg=f"  [reflect_flow] {summary[:100]}",
        summary=summary[:100],
    )
    return {
        "reflection_summary": summary,
        "phase": "done",
    }


# --- Phase-Boundary Triage ---


def _evaluate_phase_quality(state: State, completed_phase: str) -> dict:
    """Evaluate output quality for a completed phase.

    Pure function — no LLM calls, no external I/O. Checks phase-specific
    quality criteria on typed output and returns a score with issues.

    This complements the generic L0-L4 triage in _stream_graph which handles
    operational metrics (timeouts, errors, fallbacks). Phase triage handles
    semantic quality (did research answer the question? does the plan make sense?).
    """
    import time

    score = 0
    issues: list[str] = []

    if completed_phase == "research":
        research = state.get("research_output", {})
        findings = research.get("findings", "")
        relevant_files = research.get("relevant_files", [])
        constraints = research.get("constraints", [])
        task_spec = state.get("task_spec", "")

        if len(findings) > 500:
            score += 3
        else:
            issues.append(f"findings too short ({len(findings)} chars, need >500)")

        if relevant_files:
            score += 2
        else:
            issues.append("no relevant_files identified")

        if constraints:
            score += 2
        else:
            issues.append("no constraints identified")

        # Check if findings mention task-relevant keywords
        if task_spec and findings:
            spec_words = {w.lower() for w in task_spec.split() if len(w) > 3}
            found = sum(1 for w in spec_words if w in findings.lower())
            if found >= max(1, len(spec_words) // 3):
                score += 3
            else:
                issues.append("findings lack task-relevant keywords from spec")
        elif not task_spec:
            score += 3  # no spec to compare against, give benefit of doubt

    elif completed_phase == "plan":
        plan = state.get("plan_output", {})
        targets = plan.get("targets", [])
        test_specs = plan.get("test_specs", [])
        intent_summary = plan.get("intent_summary", "")

        if targets:
            score += 3
        else:
            issues.append("no targets defined")

        if test_specs:
            score += 3
        else:
            issues.append("no test_specs defined")

        if intent_summary:
            score += 2
        else:
            issues.append("no intent_summary")

        # Check target quality: each should have file, symbol, intent
        if targets:
            well_formed = sum(
                1 for t in targets if t.get("file") and t.get("symbol") and t.get("intent")
            )
            if well_formed == len(targets):
                score += 2
            else:
                issues.append(
                    f"{len(targets) - well_formed}/{len(targets)} targets missing file/symbol/intent"
                )

    elif completed_phase == "implement":
        impl = state.get("implement_output", {})
        changed_files = impl.get("changed_files", [])
        git_diff = impl.get("git_diff", "")
        inner_results = impl.get("inner_tool_results", {})

        if changed_files:
            score += 3
        else:
            issues.append("no changed_files")

        if len(git_diff) > 100:
            score += 3
        else:
            issues.append(f"git_diff too short ({len(git_diff)} chars, need >100)")

        check_result = inner_results.get("check", "")
        if check_result == "pass":
            score += 4
        else:
            issues.append(f"check: {check_result}")

    # Log warnings for poor scores
    if score < 4:
        log.warning(
            "phase_triage_poor",
            msg=(
                f"  [triage_{completed_phase}] WARNING: poor quality "
                f"(score={score}/10): {'; '.join(issues)}"
            ),
            phase=completed_phase,
            score=score,
            issues=issues,
        )
    else:
        log.info(
            "phase_triage",
            msg=f"  [triage_{completed_phase}] score={score}/10",
            phase=completed_phase,
            score=score,
        )

    # Accumulate triage results (preserve previous phases)
    existing = dict(state.get("phase_triage_results", {}) or {})
    existing[completed_phase] = {
        "score": score,
        "issues": issues,
        "timestamp": time.time(),
    }

    return {"phase_triage_results": existing}


def _should_stop(state: State, phase: str) -> bool:
    """Check if --to flag requires stopping after this phase."""
    return state.get("stop_after", "") == phase


def triage_after_research(state: State) -> dict:
    """Phase triage node: evaluate research output quality."""
    return _evaluate_phase_quality(state, "research")


def triage_after_plan(state: State) -> dict:
    """Phase triage node: evaluate plan output quality."""
    return _evaluate_phase_quality(state, "plan")


def triage_after_implement(state: State) -> dict:
    """Phase triage node: evaluate implementation output quality."""
    return _evaluate_phase_quality(state, "implement")


# --- Gate Nodes ---


def plan_gate(state: State) -> Command[Literal["triage_plan", "plan"]]:
    """Human gate: approve the advisory plan before implementation.

    Behavior varies by complexity and run mode:
    - simple tasks: skip even in interactive mode
    - ci/smoke/yolo: skip always
    - interactive + medium/complex: interrupt for human approval
    """
    run_mode = state.get("run_mode", "interactive")
    complexity = state.get("complexity", "medium")
    go_cfg = _get_go_config(state)
    approve = Command(goto="triage_plan", update={"phase": "implement"})

    # --to plan: auto-approve gate so triage_plan can handle the stop
    if state.get("stop_after") == "plan":
        log.info("plan_gate_auto_to", msg="  [plan_gate] Auto-approved (--to plan)")
        return approve

    if not go_cfg.gates.should_interrupt("plan", complexity):
        log.info(
            "plan_gate_auto_mode",
            msg=f"  [plan_gate] Auto-approved (mode={run_mode}, complexity={complexity})",
            run_mode=run_mode,
            complexity=complexity,
        )
        return approve

    plan = state.get("plan_output", {})
    decision = interrupt(
        {
            "type": "plan_approval",
            "plan": plan,
            "message": "Review the advisory plan. Approve, reject, or provide feedback.",
        }
    )

    action = decision if isinstance(decision, str) else decision.get("action", "approve")
    if action in ("reject", "rejected", "revise"):
        feedback = decision.get("feedback", "") if isinstance(decision, dict) else ""
        log.info("plan_gate_rejected", msg="  [plan_gate] Rejected — revising plan")
        return Command(
            goto="plan",
            update={
                "plan_feedback": feedback,
                "phase": "plan",
            },
        )

    log.info("plan_gate_approved", msg="  [plan_gate] Approved")
    return approve


def _unapproved_reason(state: State) -> str:
    """Why the run's result may not be auto-approved, or "" when it may."""
    verify = state.get("verify_output") or {}
    if verify and not (verify.get("build_pass") and verify.get("test_pass")):
        return "verify_failed"
    review = state.get("review_output") or {}
    if review and not review.get("approved"):
        return "review_rejected"
    return ""


def uat_gate(state: State) -> Command[Literal["commit_changes", "reflect", "implement"]]:
    """Human gate: approve final result before commit and PR creation.

    Auto-approved in ci/smoke/yolo modes and for --to, except that a failed
    verify or rejected review is never auto-approved: the run ends failed at
    reflect with ``halt_reason`` set and nothing is committed. A human at the
    interactive gate still sees that result and decides it.
    """
    run_mode = state.get("run_mode", "interactive")
    complexity = state.get("complexity", "medium")
    go_cfg = _get_go_config(state)
    approve = Command(goto="commit_changes", update={"phase": "pr"})

    auto_to = state.get("stop_after") in ("review", "verify")
    auto_mode = not go_cfg.gates.should_interrupt("uat", complexity)
    if auto_to or auto_mode:
        halt_reason = _unapproved_reason(state)
        if halt_reason:
            log.warning(
                "uat_gate_refused",
                msg=f"  [uat_gate] Not approved ({halt_reason}) — run failed, nothing committed",
                halt_reason=halt_reason,
                run_mode=run_mode,
            )
            return Command(goto="reflect", update={"halt_reason": halt_reason, "phase": "reflect"})
        if auto_to:
            log.info("uat_gate_auto_to", msg="  [uat_gate] Auto-approved (--to flag)")
        else:
            log.info(
                "uat_gate_auto_mode",
                msg=f"  [uat_gate] Auto-approved (mode={run_mode})",
                run_mode=run_mode,
            )
        return approve

    decision = interrupt(
        {
            "type": "uat_approval",
            "review": state.get("review_output", {}),
            "verify": state.get("verify_output", {}),
            "message": "Review the implementation. Approve to create PR, or reject to retry.",
        }
    )

    action = decision if isinstance(decision, str) else decision.get("action", "")
    normalized = str(action).strip().lower()
    if normalized in ("approve", "approved", "continue"):
        log.info("uat_gate_approved", msg="  [uat_gate] Approved")
        return approve

    log.info(
        "uat_gate_rejected",
        msg=f"  [uat_gate] Rejected ({normalized or 'empty'}) — routing back to implement",
    )
    return Command(
        goto="implement",
        update={
            "retry_count": state.get("retry_count", 0) + 1,
            "phase": "implement",
        },
    )


# --- Routing ---


# Phase ordering for --from/--to navigation
_PHASE_ORDER = ["intake", "research", "plan", "implement", "verify", "review", "pr", "reflect"]


def _route_after_intake(
    state: State,
) -> Literal["research", "plan", "implement", "verify", "review", "pr", "reflect"]:
    """Route based on complexity and --from flag."""
    start_from = state.get("start_from", "")
    if start_from and start_from in _PHASE_ORDER:
        idx = _PHASE_ORDER.index(start_from)
        # Skip to the requested phase (must be after intake)
        if idx >= 2:  # plan or later
            log.info(
                "intake_jump",
                msg=f"  [intake] Jumping to: {start_from} (--from flag)",
                start_from=start_from,
            )
            return start_from
        # research or intake → just continue normally
    complexity = state.get("complexity", "medium")
    if complexity == ComplexityLevel.SIMPLE.value:
        return "plan"  # simple tasks skip research
    return "research"


def route_after_verify_node(
    state: State,
) -> Command[Literal["reflect", "review", "uat_gate", "implement"]]:
    """Routing NODE after verification: pass → review, fail → retry or escalate.

    Uses Command return (not conditional edge) so retry_count can be
    incremented atomically with the routing decision.
    """
    if state.get("stop_after") == "verify":
        log.info("stop_after_verify", msg="  [stop] Stopping after verify (--to flag)")
        return Command(goto="reflect")
    verify = state.get("verify_output", {})
    if verify.get("build_pass") and verify.get("test_pass"):
        return Command(goto="review")

    retry_count = state.get("retry_count", 0)
    go_cfg = _get_go_config(state)
    max_retries = go_cfg.retry.max_implement_review_cycles
    if retry_count >= max_retries:
        log.warning(
            "verify_max_retries",
            msg=f"  [verify] Failed after {max_retries} retries — escalating to UAT gate",
            max_retries=max_retries,
        )
        return Command(goto="uat_gate")

    log.info(
        "verify_retry",
        msg=f"  [verify] Failed — routing back to implement (retry {retry_count + 1})",
        retry_count=retry_count + 1,
    )
    return Command(goto="implement", update={"retry_count": retry_count + 1})


def route_after_review_node(state: State) -> Command[Literal["uat_gate", "implement"]]:
    """Routing NODE after review: approved → UAT gate, rejected → retry.

    Uses Command return (not conditional edge) so retry_count can be
    incremented atomically with the routing decision.
    """
    if state.get("stop_after") == "review":
        log.info("stop_after_review", msg="  [stop] Stopping after review (--to flag)")
        return Command(goto="uat_gate")
    review = state.get("review_output", {})
    if review.get("approved"):
        return Command(goto="uat_gate")

    retry_count = state.get("retry_count", 0)
    go_cfg = _get_go_config(state)
    max_retries = go_cfg.retry.max_implement_review_cycles
    if retry_count >= max_retries:
        log.warning(
            "review_max_retries",
            msg=f"  [review] Rejected after {max_retries} retries — escalating to UAT gate",
            max_retries=max_retries,
        )
        return Command(goto="uat_gate")

    log.info(
        "review_retry",
        msg=f"  [review] Rejected — routing back to implement (retry {retry_count + 1})",
        retry_count=retry_count + 1,
    )
    return Command(goto="implement", update={"retry_count": retry_count + 1})


# --- Graph Builder ---


def build_go_graph(*, use_stubs: bool = True, go_config: GoConfig | None = None):
    """Build the go graph FSM.

    Args:
        use_stubs: If True, use stub flow nodes (Phase 1). If False, use real
                   flow nodes (Phase 2+).
        go_config: Optional GoConfig to inject. If None, loaded from default YAML.
    """
    from aido.graphs import _get_checkpointer

    graph = StateGraph(GoGraphState)

    # Select node implementations
    if use_stubs:
        research_node = research_flow_stub
        plan_node = plan_flow_stub
        implement_node = implement_flow_stub
        verify_node = verify_outer_stub
        review_node = review_flow_stub
        commit_node = commit_changes_stub
        pr_node = pr_flow_stub
        reflect_node = reflect_flow_stub
    else:
        research_node = research_flow
        plan_node = plan_flow
        implement_node = implement_flow
        verify_node = verify_outer
        review_node = review_flow
        commit_node = commit_changes
        pr_node = pr_flow
        reflect_node = reflect_flow_real

    # Add nodes
    graph.add_node("preflight", preflight)
    graph.add_node("intake", intake_classify)
    graph.add_node("research", research_node)
    graph.add_node("triage_research", triage_after_research)
    graph.add_node("plan", plan_node)
    graph.add_node("plan_gate", plan_gate)
    graph.add_node("triage_plan", triage_after_plan)
    graph.add_node("implement", implement_node)
    graph.add_node("triage_implement", triage_after_implement)
    graph.add_node("verify", verify_node)
    graph.add_node("route_after_verify", route_after_verify_node)
    graph.add_node("review", review_node)
    graph.add_node("route_after_review", route_after_review_node)
    graph.add_node("uat_gate", uat_gate)
    graph.add_node("commit_changes", commit_node)
    graph.add_node("pr", pr_node)
    graph.add_node("reflect", reflect_node)

    # Edges
    graph.add_edge(START, "preflight")
    graph.add_edge("preflight", "intake")
    # intake routes to research, plan, or any later phase via --from flag
    graph.add_conditional_edges(
        "intake",
        _route_after_intake,
        # All possible targets from intake (needed for LangGraph validation)
        ["research", "plan", "implement", "verify", "review", "pr", "reflect"],
    )
    graph.add_edge("research", "triage_research")
    # Triage nodes use conditional edges to support --to stop
    graph.add_conditional_edges(
        "triage_research",
        lambda s: "reflect" if _should_stop(s, "research") else "plan",
        ["plan", "reflect"],
    )
    graph.add_edge("plan", "plan_gate")
    graph.add_conditional_edges(
        "triage_plan",
        lambda s: "reflect" if _should_stop(s, "plan") else "implement",
        ["implement", "reflect"],
    )
    graph.add_edge("implement", "triage_implement")
    graph.add_conditional_edges(
        "triage_implement",
        lambda s: "reflect" if _should_stop(s, "implement") else "verify",
        ["verify", "reflect"],
    )
    # verify/review routing uses nodes (not conditional edges) so Command can
    # atomically update retry_count with the routing decision.
    graph.add_edge("verify", "route_after_verify")
    graph.add_edge("review", "route_after_review")
    graph.add_conditional_edges(
        "commit_changes",
        lambda s: "reflect" if s.get("halt_reason") else "pr",
        ["pr", "reflect"],
    )
    graph.add_edge("pr", "reflect")
    graph.add_edge("reflect", END)

    return graph.compile(checkpointer=_get_checkpointer())
