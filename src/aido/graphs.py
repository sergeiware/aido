"""LangGraph graph definitions.

Review graph: get_diff → [craft review prompts] → merge → [review loops] → merge
Build graph: fork → [rust + wasm + web + python in parallel] → report
Test graph: fork → [rust + python + browser in parallel] → report
Implement graph: branch → research → plan → [approve] → implement → simplify → checks → [UAT] → PR → report
Fix graph: branch → [claude_diagnose + gemini_diagnose] → merge_diagnoses → [approve] → fix → simplify → checks → [verify] → PR → report

Note: the research graph lives in graphs_research.py (build_research_graph).
"""

from __future__ import annotations

import os
from functools import wraps

import structlog
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from aido.optional_deps import require_platform

log = structlog.get_logger("aido.graphs")


def _bind_invoke(node, invoke):  # type: ignore[no-untyped-def]
    """Bind the sole authorized capability a graph hands to a node."""

    @wraps(node)
    def bound(state):  # type: ignore[no-untyped-def]
        return node(state, invoke=invoke)

    return bound


# --- Persistent checkpointer ---

_checkpointer_instance = None


def _legacy_checkpoint_db_path() -> str:
    """Return the historical SQLite checkpoint path used only by legacy cleanup.

    Post-T-04 the runtime checkpointer never reads or writes this file (it uses
    PostgresSaver or MemorySaver). ``aido prune`` retains this one-time historical-data
    cleanup helper for a pre-migration ``~/.aido/checkpoints.db``; it is not a runtime
    fallback. The path is evaluated lazily so a test fixture's ``AIDO_HOME`` is respected.
    """
    return os.environ.get(
        "AIDO_CHECKPOINT_DB",
        os.path.join(
            os.environ.get("AIDO_HOME") or os.path.join(os.path.expanduser("~"), ".aido"),
            "checkpoints.db",
        ),
    )


def _get_checkpointer():
    """Return a persistent checkpointer for cross-process graph resume.

    Priority:
    1. PostgresSaver — when the app DSN resolves to Postgres (resolve_app_url:
       AIDO_PLATFORM_DATABASE_URL / AIDO_DB_DSN); connects to the aido_checkpoints
       schema (D-7), enabling concurrent sessions.
    2. MemorySaver — ephemeral last resort (no DSN at all, a non-Postgres DSN, or
       PostgresSaver setup failed). TASK-0 T-04 removed the SqliteSaver file
       fallback, so a misconfigured runtime degrades to in-memory rather than writing
       a local ``~/.aido/checkpoints.db`` — aido is Postgres-only.

    A machine with no DSN configured at all is the same "degrade to
    ephemeral" case as a non-Postgres one: ``SubstrateDSNMissing`` is caught rather
    than allowed to escape, because losing cross-process *resume* must not cost the
    run itself. Without this, every ``aido research`` on a substrate-less machine died
    in ``build_research_graph`` before the first node ran.
    """
    global _checkpointer_instance
    if _checkpointer_instance is not None:
        return _checkpointer_instance

    from aido.db_engine import SubstrateDSNMissing, resolve_app_url

    try:
        dsn = resolve_app_url()
    except SubstrateDSNMissing:
        log.warning("checkpointer_degraded_no_dsn", saver="MemorySaver")
        dsn = ""
    if dsn.startswith("postgresql"):
        try:
            import psycopg
            from langgraph.checkpoint.postgres import PostgresSaver
            from psycopg.rows import dict_row

            from aido.substrate_domains import SCHEMA_CHECKPOINTS

            # D-7: LangGraph owns a dedicated aido_checkpoints schema on the substrate.
            # Strip SQLAlchemy-style prefix — psycopg expects a plain postgresql:// DSN.
            conn_string = dsn.replace("postgresql+psycopg://", "postgresql://").replace(
                "postgresql+psycopg2://", "postgresql://"
            )
            conn = psycopg.connect(
                conn_string,
                autocommit=True,
                prepare_threshold=0,
                row_factory=dict_row,
                options=f"-c search_path={SCHEMA_CHECKPOINTS}",
            )
            saver = PostgresSaver(conn)
            # setup() creates the checkpoint tables. On the admin/app role split the
            # schema + tables + app grants are pre-created under the admin DSN by
            # bootstrap_checkpoints_schema (N-08), so setup() here is an idempotent no-op;
            # on a single-role dev DB it creates them. Best-effort — a least-privilege
            # role lacking CREATE must not knock the checkpointer down to SQLite.
            try:
                saver.setup()
            except Exception:
                log.warning("checkpointer_setup_skipped", exc_info=True)
            _checkpointer_instance = saver
            return _checkpointer_instance
        except Exception:
            log.warning("postgres_checkpointer_failed", exc_info=True)

    # T-04: no SqliteSaver file fallback — a non-Postgres DSN or a failed PostgresSaver
    # setup degrades to an ephemeral in-memory checkpointer (no local .db file).
    from langgraph.checkpoint.memory import MemorySaver

    _checkpointer_instance = MemorySaver()
    return _checkpointer_instance


def bootstrap_checkpoints_schema(*, standalone_dsn: str | None = None) -> None:
    """Provision the ``aido_checkpoints`` schema + tables under the ADMIN DSN (N-08).

    LangGraph's ``PostgresSaver.setup()`` needs ``CREATE``; the least-privilege app
    role has none, and the carve-out schema is outside ``register_domain``'s
    grant reach and aido's Alembic table scope. So at bootstrap — under
    ``AIDO_PLATFORM_ADMIN_DATABASE_URL``, alongside ``register_domains`` — this creates the
    schema, runs ``setup()``, and grants the app role DML. No-op on a non-Postgres
    admin URL. A standalone DSN uses its database owner for both DDL and DML.
    Idempotent.
    """
    from aido.db_engine import resolve_admin_url

    admin = standalone_dsn or resolve_admin_url()
    if not admin.startswith("postgresql"):
        return

    app_role = None
    if standalone_dsn is None:
        app_role = require_platform("db_roles", feature="checkpoint schema bootstrap").APP_ROLE

    import psycopg
    from langgraph.checkpoint.postgres import PostgresSaver
    from psycopg.rows import dict_row

    from aido.substrate_domains import SCHEMA_CHECKPOINTS

    conn_string = admin.replace("postgresql+psycopg://", "postgresql://").replace(
        "postgresql+psycopg2://", "postgresql://"
    )
    conn = psycopg.connect(
        conn_string,
        autocommit=True,
        prepare_threshold=0,
        row_factory=dict_row,
        options=f"-c search_path={SCHEMA_CHECKPOINTS}",
    )
    try:
        conn.execute(f'CREATE SCHEMA IF NOT EXISTS "{SCHEMA_CHECKPOINTS}"')
        PostgresSaver(conn).setup()
        # Grant the least-privilege app role DML — skipped when it doesn't exist
        # (single-role dev/test DB where one role owns everything).
        if (
            app_role
            and conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (app_role,)).fetchone()
        ):
            for sql in (
                f'GRANT USAGE ON SCHEMA "{SCHEMA_CHECKPOINTS}" TO {app_role}',
                (
                    f"GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES "
                    f'IN SCHEMA "{SCHEMA_CHECKPOINTS}" TO {app_role}'
                ),
                f'GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA "{SCHEMA_CHECKPOINTS}" TO {app_role}',
            ):
                conn.execute(sql)
    finally:
        conn.close()


def _step_wrap(node_fn, node_name: str):
    """Wrap a node function to pause after execution when test mode is active.

    Reads `test_mode` from the graph state. If True, calls interrupt() after
    the real node completes so the user can inspect state before continuing.
    The interrupt payload shows the node name, a summary of state updates,
    and instructions for resuming.

    Handles both dict and Command return values from nodes.
    """

    def wrapped(state):
        result = node_fn(state)

        # Check if test mode is enabled in state
        if not state.get("test_mode"):
            return result

        from langgraph.types import interrupt

        # Build a concise summary of what changed
        # Command objects carry state updates in .update; plain dicts are the updates
        updates = result.update if isinstance(result, Command) else (result or {})
        summary_parts = []
        for key, value in (updates or {}).items():
            if isinstance(value, str) and value:
                summary_parts.append(f"  {key}: {len(value)} chars")
            elif isinstance(value, dict):
                summary_parts.append(f"  {key}: {{...}}")
            elif isinstance(value, (int, float, bool)):
                summary_parts.append(f"  {key}: {value}")
        summary = "\n".join(summary_parts) if summary_parts else "  (no state changes)"

        interrupt(
            {
                "type": "test_gate",
                "node": node_name,
                "summary": summary,
                "message": f"Node '{node_name}' completed. Resume with: aido resume <thread-id> continue",
            }
        )
        return result

    wrapped.__name__ = node_fn.__name__
    wrapped.__doc__ = node_fn.__doc__
    return wrapped


_DEFAULT_RETRIES = 2


def _retry_wrap(node_fn, node_name: str, result_key: str, retry_config_key: str = "researcher"):
    """Wrap a node with config-driven retry logic.

    Reads retry count from ``state["research_config"]["retries"][retry_config_key]``.
    Falls back to ``_DEFAULT_RETRIES`` if not found.

    Retries when the result is empty or looks like an error
    (starts with ``[`` and contains "error").
    """
    import time as _time

    def wrapped(state):
        config = state.get("research_config") or {}
        retries_cfg = config.get("retries", {})
        max_retries = retries_cfg.get(retry_config_key, _DEFAULT_RETRIES)

        for attempt in range(1 + max_retries):
            result = node_fn(state)
            content = (result or {}).get(result_key, "")

            # Success: non-empty, non-error content
            is_error = (
                isinstance(content, str)
                and content.strip().startswith("[")
                and "error" in content.lower()
            )
            if content and not is_error:
                return result

            if attempt < max_retries:
                wait = min(2**attempt, 10)
                log.info(
                    "cli",
                    msg=f"  [{node_name}] attempt {attempt + 1} failed, retrying in {wait}s...",
                )
                _time.sleep(wait)

        # All retries exhausted — return last result (error)
        log.info("cli", msg=f"  [{node_name}] all {1 + max_retries} attempts failed")
        return result

    wrapped.__name__ = node_fn.__name__
    wrapped.__doc__ = node_fn.__doc__
    return wrapped


from aido.nodes import (
    architecture_review_node,
    automated_checks_node,
    build_python_node,
    build_report_node,
    build_rust_node,
    build_wasm_node,
    build_web_node,
    claude_diagnose_node,
    commit_to_mvp_node,
    craft_claude_review_prompt_node,
    craft_gemini_review_prompt_node,
    create_branch_node,
    create_fix_branch_node,
    create_pr_node,
    diagnosis_approval_node,
    fix_checks_node,
    fix_code_node,
    fix_create_pr_node,
    fix_report_node,
    fix_research_node,
    fix_simplify_node,
    gemini_diagnose_node,
    get_diff_node,
    implement_node,
    implement_report_node,
    implement_research_node,
    merge_diagnoses_node,
    merge_review_node,
    merge_review_prompts_node,
    plan_approval_node,
    plan_node,
    post_pr_comment_node,
    post_review_to_jira_node,
    post_tests_to_jira_node,
    quality_review_node,
    read_jira_only_node,
    review_refinement_node,
    simplify_node,
    test_browser_node,
    test_python_node,
    test_report_node,
    test_rust_node,
    uat_approval_node,
    verify_approval_node,
    write_tests_node,
)
from aido.state import (
    BuildState,
    FixState,
    ImplementState,
    ReviewState,
    TestState,
)


def build_review_graph():
    """Build the iterative review graph with focus crafting and blind-spot loop.

    ```
    START → get_diff ──┬── craft_claude_review_prompt ──┬── merge_review_prompts
                       └── craft_gemini_review_prompt ──┘         │
                                                                  ▼
          ┌── quality_review ──┬── merge_review ──┬── review_refinement ──┐ (loop)
          └── architecture_review ──┘  (Command)  ├── post_review_to_jira → END (if --jira, done)
          ▲                                        └── END (no --jira, done)
          └────────────────────────────────────────────────┘
    ```

    Phase 1 (focus crafting): Both Claude and Gemini generate review prompts
    from the user query and diff sample, then merged into one.

    Phase 2 (review loops): Parallel review → merge → blind-spot analysis → loop.
    merge_review_node returns Command to route. Default 1 loop; configurable via --loops.
    """
    from aido.dispatch import build_authorized_invoke, build_dispatcher

    graph = StateGraph(ReviewState)
    invoke = build_authorized_invoke(build_dispatcher())

    # Focus crafting phase
    graph.add_node("get_diff", get_diff_node)
    graph.add_node(
        "craft_claude_review_prompt", _bind_invoke(craft_claude_review_prompt_node, invoke)
    )
    graph.add_node(
        "craft_gemini_review_prompt", _bind_invoke(craft_gemini_review_prompt_node, invoke)
    )
    graph.add_node("merge_review_prompts", _bind_invoke(merge_review_prompts_node, invoke))

    # Review loop phase
    graph.add_node("quality_review", _bind_invoke(quality_review_node, invoke))
    graph.add_node("architecture_review", _bind_invoke(architecture_review_node, invoke))
    graph.add_node("merge_review", _bind_invoke(merge_review_node, invoke))
    graph.add_node("review_refinement", _bind_invoke(review_refinement_node, invoke))
    graph.add_node("post_review_to_jira", _bind_invoke(post_review_to_jira_node, invoke))

    # Phase 1: get_diff → parallel focus crafting → synthesize
    graph.add_edge(START, "get_diff")
    graph.add_edge("get_diff", "craft_claude_review_prompt")
    graph.add_edge("get_diff", "craft_gemini_review_prompt")
    graph.add_edge("craft_claude_review_prompt", "merge_review_prompts")
    graph.add_edge("craft_gemini_review_prompt", "merge_review_prompts")

    # Phase 2: merged review prompt → parallel review
    graph.add_edge("merge_review_prompts", "quality_review")
    graph.add_edge("merge_review_prompts", "architecture_review")

    # Fan-in to merge
    graph.add_edge("quality_review", "merge_review")
    graph.add_edge("architecture_review", "merge_review")

    # merge_review_node returns Command(goto=...) — no conditional edges needed

    # Blind-spot refinement feeds back into parallel review for next loop
    graph.add_edge("review_refinement", "quality_review")
    graph.add_edge("review_refinement", "architecture_review")

    graph.add_edge("post_review_to_jira", END)

    return graph.compile(checkpointer=_get_checkpointer())


def build_build_graph():
    """Build the build graph: parallel compilation of all targets.

    ```
    START ──┬── build_rust ───┬── build_report → END
            ├── build_wasm ───┤
            ├── build_web ────┤
            └── build_python ─┘
    ```
    """
    graph = StateGraph(BuildState)

    graph.add_node("build_rust", build_rust_node)
    graph.add_node("build_wasm", build_wasm_node)
    graph.add_node("build_web", build_web_node)
    graph.add_node("build_python", build_python_node)
    graph.add_node("build_report", build_report_node)

    # Fan-out from START
    graph.add_edge(START, "build_rust")
    graph.add_edge(START, "build_wasm")
    graph.add_edge(START, "build_web")
    graph.add_edge(START, "build_python")

    # Fan-in to report
    graph.add_edge("build_rust", "build_report")
    graph.add_edge("build_wasm", "build_report")
    graph.add_edge("build_web", "build_report")
    graph.add_edge("build_python", "build_report")

    graph.add_edge("build_report", END)

    return graph.compile()


def build_test_graph():
    """Build the test graph: parallel test execution → report → optional Jira comment.

    ```
    START ──┬── test_rust ────┬── test_report ──┬── post_tests_to_jira → END (if --jira)
            ├── test_python ──┤   (Command)     └── END (no --jira)
            └── test_browser ─┘
    ```

    test_report_node returns Command to route to Jira or END.
    """
    from aido.dispatch import build_authorized_invoke, build_dispatcher

    graph = StateGraph(TestState)
    invoke = build_authorized_invoke(build_dispatcher())

    graph.add_node("test_rust", test_rust_node)
    graph.add_node("test_python", test_python_node)
    graph.add_node("test_browser", test_browser_node)
    graph.add_node("test_report", test_report_node)
    graph.add_node("post_tests_to_jira", _bind_invoke(post_tests_to_jira_node, invoke))

    # Fan-out from START
    graph.add_edge(START, "test_rust")
    graph.add_edge(START, "test_python")
    graph.add_edge(START, "test_browser")

    # Fan-in to report
    graph.add_edge("test_rust", "test_report")
    graph.add_edge("test_python", "test_report")
    graph.add_edge("test_browser", "test_report")

    # test_report_node returns Command(goto=...) — no conditional edges needed
    graph.add_edge("post_tests_to_jira", END)

    return graph.compile()


def _route_start(state: ImplementState) -> str:
    """Route: branch flow for dev work, no-branch flow for docs/tooling."""
    if state.get("no_branch"):
        return "read_jira_only"
    return "create_branch"


def _route_after_branch(state: ImplementState) -> str:
    """Route after create_branch: skip research if flagged, otherwise research first."""
    if state.get("skip_research"):
        return "plan"
    return "research"


def _route_after_jira_only(state: ImplementState) -> str:
    """Route after read_jira_only: skip research if flagged, otherwise research first."""
    if state.get("skip_research"):
        return "plan"
    return "research"


def build_implement_graph(*, invoke=None):
    """Build the implement graph with human gates and Jira lifecycle.

    Dev flow (--no-branch=false, default):
    ```
    START → create_branch → research → plan → plan_approval [INTERRUPT]
                                      ├── approve → write_tests → implement
                                      └── revise  → plan

    implement → simplify → automated_checks → uat_approval [INTERRUPT]
                                                  ├── approve → create_pr → post_pr_comment → report → END
                                                  └── fix     → implement
    ```

    No-branch flow (--no-branch=true, for docs/tooling/markdown):
    ```
    START → read_jira_only → research → plan → plan_approval [INTERRUPT]
                                      ├── approve → implement → simplify
                                      └── revise  → plan

    simplify → uat_approval [INTERRUPT]
                  ├── approve → commit_to_mvp → report → END
                  └── fix     → implement
    ```

    Both flows support --skip-research to bypass the research node.

    Uses interrupt() for human gates. Requires a checkpointer for state persistence.
    """
    graph = StateGraph(ImplementState)
    if invoke is None:
        from aido.dispatch import build_authorized_invoke, build_dispatcher

        invoke = build_authorized_invoke(build_dispatcher())

    # Nodes — both flows
    graph.add_node("create_branch", _bind_invoke(create_branch_node, invoke))
    graph.add_node("read_jira_only", _bind_invoke(read_jira_only_node, invoke))
    graph.add_node("research", _bind_invoke(implement_research_node, invoke))
    graph.add_node("plan", _bind_invoke(plan_node, invoke))
    graph.add_node("plan_approval", plan_approval_node)
    graph.add_node("write_tests", _bind_invoke(write_tests_node, invoke))
    graph.add_node("implement", _bind_invoke(implement_node, invoke))
    graph.add_node("simplify", _bind_invoke(simplify_node, invoke))
    graph.add_node("automated_checks", automated_checks_node)
    graph.add_node("uat_approval", _bind_invoke(uat_approval_node, invoke))
    graph.add_node("create_pr", create_pr_node)
    graph.add_node("commit_to_mvp", commit_to_mvp_node)
    graph.add_node("post_pr_comment", _bind_invoke(post_pr_comment_node, invoke))
    graph.add_node("report", _bind_invoke(implement_report_node, invoke))

    # START routes based on no_branch flag
    graph.add_conditional_edges(START, _route_start, ["read_jira_only", "create_branch"])

    # Both flows go through research (unless skip_research), then plan
    graph.add_conditional_edges("create_branch", _route_after_branch, ["plan", "research"])
    graph.add_conditional_edges("read_jira_only", _route_after_jira_only, ["plan", "research"])
    graph.add_edge("research", "plan")
    graph.add_edge("plan", "plan_approval")

    # plan_approval_node returns Command(goto=...) — routes to plan/write_tests/implement

    # Dev flow: write_tests → implement
    graph.add_edge("write_tests", "implement")

    # Both flows: implement → simplify
    graph.add_edge("implement", "simplify")

    # Dev flow: simplify → automated_checks → uat
    graph.add_edge("automated_checks", "uat_approval")

    # No-branch flow: simplify → uat (skip automated_checks)
    # Dev flow: simplify → automated_checks
    def _route_after_simplify(state: ImplementState) -> str:
        if state.get("no_branch"):
            return "uat_approval"
        return "automated_checks"

    graph.add_conditional_edges(
        "simplify", _route_after_simplify, ["uat_approval", "automated_checks"]
    )

    # uat_approval_node returns Command(goto=...) — routes to implement/create_pr/commit_to_mvp

    # Dev flow: create_pr → post_pr_comment → report
    graph.add_edge("create_pr", "post_pr_comment")
    graph.add_edge("post_pr_comment", "report")

    # No-branch flow: commit_to_mvp → report
    graph.add_edge("commit_to_mvp", "report")

    graph.add_edge("report", END)

    # Compile with in-memory checkpointer for interrupt persistence
    return graph.compile(checkpointer=_get_checkpointer())


def build_fix_graph():
    """Build the fix graph with parallel diagnosis and human gates.

    ```
    START → create_fix_branch ──┬── claude_diagnose ──┬── merge_diagnoses → diagnosis_approval [INTERRUPT]
                                ├── gemini_diagnose ──┤    ├── approve → fix_code → simplify → checks → verify [INTERRUPT]
                                └── fix_research ─────┘    └── revise  → claude_diagnose
                                                                                              ├── approve → create_pr → report → END
                                                                                              └── fix     → fix_code
    ```
    """
    from aido.dispatch import build_authorized_invoke, build_dispatcher

    graph = StateGraph(FixState)
    invoke = build_authorized_invoke(build_dispatcher())

    graph.add_node("create_fix_branch", _bind_invoke(create_fix_branch_node, invoke))
    graph.add_node("claude_diagnose", _bind_invoke(claude_diagnose_node, invoke))
    graph.add_node("gemini_diagnose", _bind_invoke(gemini_diagnose_node, invoke))
    graph.add_node("fix_research", _bind_invoke(fix_research_node, invoke))
    graph.add_node("merge_diagnoses", _bind_invoke(merge_diagnoses_node, invoke))
    graph.add_node("diagnosis_approval", diagnosis_approval_node)
    graph.add_node("fix_code", _bind_invoke(fix_code_node, invoke))
    graph.add_node("fix_simplify", _bind_invoke(fix_simplify_node, invoke))
    graph.add_node("fix_checks", fix_checks_node)
    graph.add_node("verify_approval", _bind_invoke(verify_approval_node, invoke))
    graph.add_node("fix_create_pr", fix_create_pr_node)
    graph.add_node("fix_report", _bind_invoke(fix_report_node, invoke))

    # Branch → parallel diagnosis + research
    graph.add_edge(START, "create_fix_branch")
    graph.add_edge("create_fix_branch", "claude_diagnose")
    graph.add_edge("create_fix_branch", "gemini_diagnose")
    graph.add_edge("create_fix_branch", "fix_research")

    # Fan-in to synthesis (all three parallel branches)
    graph.add_edge("claude_diagnose", "merge_diagnoses")
    graph.add_edge("gemini_diagnose", "merge_diagnoses")
    graph.add_edge("fix_research", "merge_diagnoses")

    # Diagnosis approval gate — node returns Command(goto=...)
    graph.add_edge("merge_diagnoses", "diagnosis_approval")

    # Fix → simplify → checks → verify
    graph.add_edge("fix_code", "fix_simplify")
    graph.add_edge("fix_simplify", "fix_checks")
    graph.add_edge("fix_checks", "verify_approval")

    # verify_approval_node returns Command(goto=...) — routes to fix_code or fix_create_pr

    # PR → report → END
    graph.add_edge("fix_create_pr", "fix_report")
    graph.add_edge("fix_report", END)

    return graph.compile(checkpointer=_get_checkpointer())
