"""Research graph — integrated features graduated from research-x.

P1.0 scaffold: identical to stable research graph.
Enhancements added per phase:
  P1.3: Reduced Gemini CLI timeout (120s default, via YAML config)
  P1.4: Brief prompt crafting node (before research dispatch)
  P1.5: Citation mode (prompt injection, no graph change)
  P2.1: Gap analysis with loop-back (deep only, after synthesis)
  P3.1: Pre-pause _step_wrap semantics
  TASK-0: _wrap_node = _step_wrap + quota interrupt prelude + QuotaMonitorCallback
"""

from __future__ import annotations

import time
from dataclasses import replace
from functools import wraps

import structlog
from langchain_core.callbacks import BaseCallbackHandler
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send

from aido.depth import MODE_DUAL
from aido.graphs import (
    _get_checkpointer,
    _retry_wrap,
)
from aido.nodes.citation_enforcement import (
    citation_enforcement_gate,
    classify_and_tag_node,
    resolve_citations_node,
)
from aido.nodes.citation_format import citation_format_node
from aido.nodes.critics import _expand_specs_from_flags, critic_node
from aido.nodes.deliberation import deliberation_node
from aido.nodes.provenance import (
    provenance_extraction_node,
    provenance_fetch_node,
    provenance_reconcile_node,
    provenance_validation_node,
)
from aido.nodes.research import (
    commit_report_node,
    craft_claude_search_prompt_node,
    craft_gemini_search_prompt_node,
    gemini_researcher_node,
    merge_search_prompts_node,
    read_jira_for_research_node,
    refine_analysis_node,
    write_research_to_jira_node,
)
from aido.nodes.researcher import researcher_node
from aido.nodes.researcher_worker import researcher_worker
from aido.nodes.round_synthesis import convergence_node, round_synthesis_node
from aido.nodes.verify_and_remediate import verify_and_remediate_node
from aido.research.nodes.citation import citation_validation_node
from aido.research.quota_monitor import (
    estimate_current_pct,
    handle_interrupt_response,
    pct_to_tier,
    should_interrupt,
    tier_transition_banner,
    tokens_since_timestamp,
)
from aido.state import ResearchState
from aido.tracking.cc_usage import push_cc_events_async

log = structlog.get_logger("aido.research.quota")


def _bind_invoke(node, invoke):  # type: ignore[no-untyped-def]
    """Bind the sole authorized capability a graph hands to a node."""

    @wraps(node)
    def bound(state):  # type: ignore[no-untyped-def]
        return node(state, invoke=invoke)

    return bound


# ---------------------------------------------------------------------------
# TASK-0: _wrap_node — quota interrupt prelude + test_mode interrupt (D2=(d))
# ---------------------------------------------------------------------------


def _quota_prelude(state: dict, node_name: str) -> dict | None:
    """Fire interrupt if quota tier escalates to RESTRICTED/EXHAUSTED (D9).

    Reads last_quota_snapshot + token_usage_log to estimate current %. Skips
    interrupt if user already acknowledged this tier (quota_acknowledged_tier).
    No-op when last_quota_snapshot is None (pre-T-04: no NATS data yet).

    Returns a state-update dict when an interrupt response requires state mutation
    (wrap_up, downgrade, continue, edit_config). Returns None when no interrupt
    fires or for abort (which raises QuotaAbortError instead).
    """
    from langgraph.types import interrupt

    snapshot = state.get("last_quota_snapshot") or {}
    if not snapshot:
        return None  # no snapshot data yet — skip tier estimation

    last_pct: float = snapshot.get("pct", 0.0)
    weekly_cap: int = snapshot.get("weekly_cap_tokens", 0)
    last_scrape_ts: float = snapshot.get("scraped_at", 0.0)

    token_log: list[dict] = state.get("token_usage_log") or []
    tokens_delta = tokens_since_timestamp(token_log, last_scrape_ts)

    estimated_pct = estimate_current_pct(last_pct, tokens_delta, weekly_cap)
    new_tier = pct_to_tier(estimated_pct)
    previous_tier: str = state.get("current_tier", "NORMAL")
    acknowledged: str | None = state.get("quota_acknowledged_tier")

    if should_interrupt(new_tier, previous_tier) and acknowledged != new_tier:
        response = interrupt(
            {
                "type": "quota_gate",
                "node": node_name,
                "current_tier": new_tier,
                "previous_tier": previous_tier,
                "estimated_pct": round(estimated_pct, 1),
                "message": (
                    f"Quota tier escalated: {previous_tier} → {new_tier} "
                    f"(estimated {estimated_pct:.1f}%)\n"
                    "Options: wrap_up / downgrade / continue / edit_config / abort"
                ),
                "options": ["wrap_up", "downgrade", "continue", "edit_config", "abort"],
            }
        )
        if response is not None:
            return handle_interrupt_response(response, current_tier=new_tier)

    return None


_WRAP_UP_RUNS = frozenset({"commit_report"})


def _wrap_node(node_fn, node_name: str):
    """Wrap a node with test_mode interrupt + quota interrupt prelude (TASK-0 D2=(d)).

    Replaces _step_wrap (P3.1). Observability (status line, scrape trigger, banners)
    is handled by QuotaMonitorCallback. This wrapper handles execution-affecting
    concerns only: test_mode pause and RESTRICTED/EXHAUSTED quota interrupt.

    On quota interrupt:
    - wrap_up: early return without running the node (converged=True propagates);
      a node in _WRAP_UP_RUNS still runs, because committing the report is the
      wrap-up and skipping commit_report would end the run with no route
    - abort: QuotaAbortError propagates to CLI
    - downgrade/continue/edit_config: merges state updates into node result,
      a Command result's update included
    """

    @wraps(node_fn)
    def wrapped(state):
        # test_mode: pause before node runs so user can inspect state
        if state.get("test_mode"):
            from langgraph.types import interrupt

            interrupt(
                {
                    "type": "test_gate",
                    "node": node_name,
                    "phase": "pre",
                    "message": (
                        f"About to run '{node_name}'. Resume with: aido resume <thread-id> continue"
                    ),
                }
            )

        # quota interrupt prelude: fires before the node if tier escalates
        quota_updates: dict | None = None
        if state.get("quota_monitor_enabled", False):
            # QuotaAbortError propagates naturally — CLI catches it
            quota_updates = _quota_prelude(state, node_name)
            if quota_updates and quota_updates.get("converged") and node_name not in _WRAP_UP_RUNS:
                # wrap_up: skip running the node — return early with state update
                return quota_updates

        node_result = node_fn(state)

        # Merge quota state updates into node result (downgrade, continue, edit_config).
        if quota_updates and isinstance(node_result, dict):
            return {**node_result, **quota_updates}
        if quota_updates and isinstance(node_result, Command):
            return replace(node_result, update={**(node_result.update or {}), **quota_updates})

        return node_result

    return wrapped


# ---------------------------------------------------------------------------
# TASK-0: QuotaMonitorCallback — observability layer (D2=(d))
# ---------------------------------------------------------------------------


class QuotaMonitorCallback(BaseCallbackHandler):
    """Observability layer: quota status line + tier-transition banners (TASK-0 D2=(d)).

    Attached at graph invocation. Handles the observation-only side of quota
    monitoring — structured log per node + tier banners. Interrupt logic lives
    in _wrap_node (execution-affecting concerns are not allowed in callbacks).

    Scrape triggering (T-04) will be added here once NATS is wired up.
    """

    def on_chain_start(self, serialized, inputs, **kwargs):
        node_name = (
            kwargs.get("metadata", {}).get("langgraph_node") or kwargs.get("name") or "unknown"
        )
        state = inputs if isinstance(inputs, dict) else {}

        if not state.get("quota_monitor_enabled", False):
            return

        snapshot = state.get("last_quota_snapshot") or {}
        if not snapshot.get("pct"):
            return
        last_pct: float = snapshot.get("pct", 0.0)
        weekly_cap: int = snapshot.get("weekly_cap_tokens", 0)
        last_scrape_ts: float = snapshot.get("scraped_at", 0.0)

        token_log: list[dict] = state.get("token_usage_log") or []
        tokens_delta = tokens_since_timestamp(token_log, last_scrape_ts)

        estimated_pct = estimate_current_pct(last_pct, tokens_delta, weekly_cap)
        tier = pct_to_tier(estimated_pct)
        previous_tier: str = state.get("current_tier", "NORMAL")
        age_s = (time.time() - last_scrape_ts) if last_scrape_ts > 0 else 0.0

        log.debug(
            "quota_status",
            node=node_name,
            claude_pct=round(estimated_pct, 1),
            tier=tier,
            fresh=False,
            last_scrape_age_s=round(age_s, 0),
            tokens_since_scrape=tokens_delta,
            quota_acknowledged=state.get("quota_acknowledged_tier"),
        )

        if tier != previous_tier:
            banner = tier_transition_banner(previous_tier, tier)
            if banner:
                log.info("quota_tier_transition", msg=banner, previous=previous_tier, current=tier)

    def on_chain_end(self, outputs, **kwargs):
        pass  # postlude observability handled at next node's on_chain_start


# ---------------------------------------------------------------------------
# P3.1 backward-compat alias (tests that import _step_wrap from this module)
# ---------------------------------------------------------------------------

_step_wrap = _wrap_node


# ---------------------------------------------------------------------------
# Routing functions
# ---------------------------------------------------------------------------


def _route_start_research(state: ResearchState):
    """Route at START: refine analysis, read Jira, or craft_prompt."""
    if state.get("refine_mode"):
        return "refine_analysis"
    if state.get("jira_key"):
        return "read_jira"
    return "craft_claude_search_prompt"


def _build_stage1_specs(cfg_dict: dict) -> list[dict]:
    """Return the Stage-1 worker specs, applying the legacy mode/claude_researcher_enabled shim.

    Priority:
    1. Explicit ``stage1_workers.specs`` list in config (new format).
    2. Legacy flags: ``mode`` + ``claude_researcher_enabled`` → translated to specs.
       - ``mode: solo``       → one Claude spec (default analysis_model)
       - ``mode: dual``       → [Claude spec, Gemini spec]
       - ``claude_researcher_enabled: false`` + ``mode: dual`` → Gemini spec only
    """
    stage1_raw = cfg_dict.get("stage1_workers", {})
    explicit_specs: list = stage1_raw.get("specs", [])
    if explicit_specs:
        return explicit_specs

    # Legacy shim
    mode = cfg_dict.get("mode", "solo")
    claude_enabled: bool = cfg_dict.get("claude_researcher_enabled", True)
    claude_model = cfg_dict.get("claude_researcher", {}).get("analysis_model", ["sonnet"])
    gemini_model = cfg_dict.get("gemini_researcher", {}).get("model", ["gemini-3-flash-low"])

    specs: list[dict] = []
    if claude_enabled:
        specs.append({"model": claude_model, "retrieval": "auto"})
    if mode == MODE_DUAL:
        specs.append({"model": gemini_model, "retrieval": "native"})
    if not specs:
        specs.append({"model": claude_model, "retrieval": "auto"})
    return specs


def _dispatch_t10_researchers(state: ResearchState) -> list[Send]:
    """T-10: fan-out to researcher nodes — one Send per Stage-1 worker spec.

    Claude-family specs route to ``researcher_worker`` (→ critics → deliberation).
    Gemini-family specs route to ``gemini_researcher`` (→ deliberation directly),
    preserving the pre-Phase-3 graph topology while spec-driven dispatch replaces
    the old ``mode``/``claude_researcher_enabled`` flag tangle.
    """
    from aido.families import Family
    from aido.research_config import resolve_spec_family

    cfg_dict = state.get("research_config") or {}
    specs = _build_stage1_specs(cfg_dict)
    sends: list[Send] = []
    for spec in specs:
        model = spec.get("model", ["sonnet"])
        if isinstance(model, list):
            model = model[0] if model else "sonnet"
        spec_state = {**state, "current_worker_spec": spec}
        family = resolve_spec_family(spec)
        if family is Family.GEMINI:
            sends.append(Send("gemini_researcher", spec_state))
        elif family in (Family.CLAUDE, Family.CODEX):
            sends.append(Send("researcher_worker", spec_state))
        else:
            raise ValueError(f"No research graph worker is registered for family {family.value}")
    return sends


def _dispatch_critics(state: ResearchState) -> list[Send]:
    """T-10: fan-out to critic_nodes in parallel after researcher completes.

    Reads critics.specs (explicit list) or expands from perspectives/heterogeneous flags.
    When no critics are configured, sends directly to deliberation_node.

    In dual mode, researcher_draft may be empty if the Claude researcher subprocess
    failed. Falls back to gemini_findings so critics always receive substantive content.
    If both are empty, skips critics and routes directly to deliberation_node.
    """
    cfg_dict = state.get("research_config") or {}
    depth = state.get("depth", "normal")
    critics_raw = cfg_dict.get("critics", cfg_dict.get("stage2_critics", {}))
    specs: list[dict] = critics_raw.get("specs", [])

    if not specs:
        specs = _expand_specs_from_flags(cfg_dict, depth)

    if not specs:
        # No critics configured — go directly to deliberation
        return [Send("deliberation_node", state)]

    # Normalize draft: in dual mode, Claude researcher may have failed while
    # Gemini succeeded. Critics should review the best available content.
    best_draft = state.get("researcher_draft") or state.get("gemini_findings", "")
    if not best_draft:
        log.warning(
            "dispatch_critics_no_draft",
            msg="Both researcher_draft and gemini_findings are empty — skipping critics, routing to deliberation",
        )
        return [Send("deliberation_node", state)]

    # Reset critic_outputs and ensure critics see the best available draft
    base_state = {**state, "critic_outputs": [], "researcher_draft": best_draft}
    return [Send("critic_node", {**base_state, "current_critic_spec": spec}) for spec in specs]


def _route_after_search_prompt_craft(state: ResearchState):
    """After prompt crafting, dispatch T-10 researchers or continue dual-strategist flow."""
    cfg = state.get("research_config") or {}
    prompt_style = cfg.get("prompt_style", {})
    if prompt_style.get("craft_prompt") == "dual":
        return "craft_gemini_search_prompt"
    return _dispatch_t10_researchers(state)


def _resolve_critic_flags(stage2_cfg: dict) -> tuple[bool, bool]:
    """Return (perspectives, heterogeneous) from a stage2_critics config dict.

    New keys take precedence. Falls back to legacy critic_mode string for configs
    that haven't been updated yet.

    perspectives  — run N independent vantage points in parallel via Batch API
    heterogeneous — run two-model cross-review (Claude + Gemini reviewing each other)
    """
    if "perspectives" in stage2_cfg or "heterogeneous" in stage2_cfg:
        return stage2_cfg.get("perspectives", True), stage2_cfg.get("heterogeneous", False)

    # Legacy critic_mode mapping
    mode = stage2_cfg.get("critic_mode", "stage2")
    return mode in ("stage2", "both"), mode in ("adversarial", "both")


# ---------------------------------------------------------------------------
# TASK-0: Citation validation node — pre-commit step
# ---------------------------------------------------------------------------


def _maybe_validate_citations(state: ResearchState) -> dict:
    """Run citation validation on merged_report when enabled in config.

    Config schema (under research_config.citation_validation):
        enabled (bool): Gate — skip when False. Default False for quick/normal; True for thorough/deep.
        streaming (bool): Log each citation result as it resolves. Default True.
        timeout_s (int): Max seconds for the validation subprocess. Default 600.
        no_llm (bool): Disable Haiku LLM fallback for no-snippet citations. Default False.

    Findings are non-blocking (a FAIL citation does not abort the pipeline), but
    an INFRASTRUCTURE failure of the validator (missing deps / subprocess crash /
    timeout) raises CitationValidationError and aborts the run — we never silently
    report "0 citations" when validation could not actually run. Skips
    cleanly when disabled or when merged_report is empty (no content to validate).
    """
    cfg = state.get("research_config") or {}
    cv_cfg = cfg.get("citation_validation", {})
    if not cv_cfg.get("enabled", False):
        return {}

    text = state.get("merged_report", "")
    if not text:
        return {}

    no_llm = cv_cfg.get("no_llm", False)
    timeout_s = int(cv_cfg.get("timeout_s", 600))

    log.info("citation_validation", msg="[TASK-0] Running citation validation on merged report...")
    report = citation_validation_node(text, no_llm=no_llm, timeout_s=timeout_s)

    if cv_cfg.get("streaming", True):
        citations = report.get("citations", [])
        passes = sum(1 for c in citations if c.get("status") == "PASS")
        fails = sum(1 for c in citations if c.get("status") == "FAIL")
        nli_issues = sum(1 for c in citations if c.get("status") == "NLI")
        log.info(
            "citation_validation",
            msg=f"[TASK-0] Complete: {len(citations)} citations — {passes}P {fails}F {nli_issues}NLI",
        )
        for c in citations:
            status = c.get("status", "?")
            ref = c.get("ref", "")
            note = c.get("note", "")
            icon = {"PASS": "✅", "FAIL": "❌", "NLI": "⚠️"}.get(status, "?")
            log.info(
                "citation_result", msg=f"  {icon} [{status}] {ref}" + (f" — {note}" if note else "")
            )

    return {"citation_report": report}


# ---------------------------------------------------------------------------
# E6: Research graph preflight — quota gate (T-18)
# ---------------------------------------------------------------------------


def _check_web_search_capability(state: ResearchState) -> None:
    """Pre-flight check: when the active config expects the researcher to use
    web_search, verify that either the default backend supports it OR the
    Foundry fallback path is available. Fail loudly with an actionable error
    if neither path can provide web_search.

    Without this gate, the run would proceed but the researcher would silently
    fall back to training-data-only synthesis with zero retrieval calls (as
    happened on a Vertex-only host 2026-05-29 before this gate existed).

    Skipped when the config has researcher disabled (e.g., quick depth) or
    explicitly opts out via skip_web_search_check.
    """
    import os

    from aido.research.backends import (
        BackendConfig,
        CLIBridgeBackend,
        make_backend,
    )

    cfg = state.get("research_config") or {}
    if not cfg.get("claude_researcher_enabled", True):
        return  # Research config doesn't use the researcher → no web_search needed
    if cfg.get("skip_web_search_check"):
        return  # Explicit opt-out

    backend_raw = cfg.get("backend", {}) if isinstance(cfg, dict) else {}
    try:
        default_backend = make_backend(
            BackendConfig(
                **{k: v for k, v in backend_raw.items() if k in BackendConfig.__dataclass_fields__}
            )
        )
    except Exception as exc:  # noqa: BLE001 — preflight capability check must fail open, not block the run
        log.warning(
            "preflight_web_search_skipped",
            msg=f"[research_preflight] Could not instantiate default backend ({exc}); skipping web_search capability check",
        )
        return

    if isinstance(default_backend, CLIBridgeBackend):
        log.info(
            "preflight_web_search_ok",
            msg="[research_preflight] ✓ CLIBridgeBackend — researcher routes to CC subprocess (native web search)",
            backend="CLIBridgeBackend",
        )
        return

    if default_backend.supports_web_search:
        log.info(
            "preflight_web_search_ok",
            msg="[research_preflight] ✓ Default backend supports web_search",
            backend=type(default_backend).__name__,
        )
        return

    # The decoupled path: the reasoning model can't proxy web_search, so a separate
    # search backend executes each search and returns a prose summary. Which one is
    # the profile's decision — Foundry where its credentials exist, the
    # web-search MCP server on metered API machines where they do not.
    from aido.machine_profile import detect_profile
    from aido.web_search_backends import MCP_SEARCH_URL_ENV, backend_order, resolve_search_backend

    search_backend = resolve_search_backend()
    if search_backend is not None:
        log.info(
            "preflight_web_search_ok",
            msg=(
                "[research_preflight] ✓ Default backend lacks web_search but the profile "
                "resolves to a search backend; researcher will use the decoupled path"
            ),
            search_backend=search_backend.name,
            default_backend=type(default_backend).__name__,
        )
        # TASK-0 T-06: citation breadth on the decoupled path depends on the T-04
        # ledger-population path extracting the summary's URLs into
        # surfaced_search_urls. Warn (non-fatal) so a run that silently
        # under-populates the ledger is visible; confirm the path is active.
        web_search_model = (cfg.get("researcher") or {}).get("web_search_model")
        log.warning(
            "preflight_decoupled_web_search",
            msg=(
                "[research_preflight] ⚠ decoupled web_search selected — citation breadth "
                "depends on the T-04 summary→ledger population path"
            ),
            search_backend=search_backend.name,
            web_search_model=web_search_model if search_backend.accepts_model else None,
            default_backend=type(default_backend).__name__,
        )
        return

    # Neither the default backend nor any profile-offered search backend can provide
    # web_search → fail early with a clear, actionable error message.
    profile = detect_profile()
    raise SystemExit(
        f"\n[research_preflight] ✗ FATAL: web_search capability is required for this research config\n"
        f"  but no path can provide it on this machine:\n"
        f"    - Default backend: {type(default_backend).__name__} (supports_web_search=False)\n"
        f"    - Search backends offered on profile {profile!r}: {', '.join(backend_order(profile))}\n"
        f"      — none available.\n"
        f"  Required env vars for Foundry: ANTHROPIC_FOUNDRY_API_KEY_1 (or ANTHROPIC_FOUNDRY_API_KEY)\n"
        f"                                  + ANTHROPIC_FOUNDRY_BASE_URL\n"
        f"  Found:\n"
        f"    ANTHROPIC_FOUNDRY_API_KEY_1: {'set' if os.environ.get('ANTHROPIC_FOUNDRY_API_KEY_1') else 'UNSET'}\n"
        f"    ANTHROPIC_FOUNDRY_API_KEY:   {'set' if os.environ.get('ANTHROPIC_FOUNDRY_API_KEY') else 'UNSET'}\n"
        f"    ANTHROPIC_FOUNDRY_BASE_URL:  {'set' if os.environ.get('ANTHROPIC_FOUNDRY_BASE_URL') else 'UNSET'}\n"
        f"  Set {MCP_SEARCH_URL_ENV} to enable MCP search on a metered API profile.\n"
        f"  Without web_search, the researcher would silently synthesize from training data only.\n"
        f"  Set the missing env vars, OR opt out by adding `skip_web_search_check: true` to the config\n"
        f"  (only do this if you genuinely want a no-retrieval synthesis pass).\n"
    )


# TASK-0 T-06: a run is "starved" only once it has done a meaningful amount of
# retrieval (below this, a low ledger count is not evidence of the fault) and the
# distinct ledger URL count is far below the retrieval count.
_STARVATION_MIN_RETRIEVALS = 5
_STARVATION_RATIO = 0.25


def check_retrieval_ledger_health(
    retrieval_stats: dict, provenance_ledger: list, citation_downgrades: list
) -> dict:
    """Run-end health check: did retrieval activity actually reach the ledger? (TASK-0 T-06).

    Compares the retrieval count (``retrieval_stats`` fetches + searches) to the number
    of DISTINCT source URLs in ``provenance_ledger``. The Defect-E symptom was 53
    retrievals but only 4 distinct ledger URLs — real cited sources never populated the
    ledger, so honest ``[VERIFIABLE]`` claims got stripped. When the ledger URL count is
    far below the retrieval count (``ledger < retrievals * _STARVATION_RATIO`` past a
    minimum-activity floor) this logs a loud ``retrieval_ledger_starvation`` event,
    surfacing any T-05 ``[SOURCE UNVERIFIED — fetch error]`` tags applied this run.

    Pure (no state mutation); returns ``{retrievals, ledger_urls, starved,
    fetch_error_tags}``. Never warns when there was no retrieval activity.
    """
    stats = retrieval_stats or {}
    retrievals = int(stats.get("fetches", 0)) + int(stats.get("searches", 0))
    ledger_urls = len(
        {e.get("source_url", "") for e in (provenance_ledger or []) if e.get("source_url")}
    )
    fetch_error_tags = sum(
        1
        for d in (citation_downgrades or [])
        if d.get("fetch_error") or d.get("classification") == "fetch_error"
    )
    starved = (
        retrievals >= _STARVATION_MIN_RETRIEVALS and ledger_urls < retrievals * _STARVATION_RATIO
    )
    if starved:
        log.warning(
            "retrieval_ledger_starvation",
            retrievals=retrievals,
            ledger_urls=ledger_urls,
            fetch_error_tags=fetch_error_tags,
            msg=(
                "[research_health] ⚠ ledger URLs ≪ retrievals — cited sources did not reach "
                "the provenance ledger this run (Defect E); verifiable claims may be "
                "under-tagged. Check the T-04 summary→ledger path and re-run if needed."
            ),
        )
    return {
        "retrievals": retrievals,
        "ledger_urls": ledger_urls,
        "starved": starved,
        "fetch_error_tags": fetch_error_tags,
    }


def _check_citation_deps(state: ResearchState) -> None:
    """Fail loud (FATAL) if citation_validation is enabled but its deps are missing.

    Citation validation runs as a subprocess (verify-research-citations.py). If its
    dependencies (arxiv, etc.) are absent the subprocess crashes and the node would
    otherwise report "0 citations" — a silent false-success. Catch it at preflight,
    before burning a full research run, with an actionable fix.

    Opt out with `citation_validation.skip_dep_check: true` (only if you genuinely
    want to run without citation validation despite enabling it).
    """
    cfg = state.get("research_config") or {}
    cv_cfg = cfg.get("citation_validation", {})
    if not cv_cfg.get("enabled", False) or cv_cfg.get("skip_dep_check", False):
        return

    from aido.cmd_doctor import citation_deps_missing

    missing = citation_deps_missing()
    if not missing:
        log.info(
            "preflight_citation_deps_ok",
            msg="[research_preflight] ✓ citation validation deps present",
        )
        return

    raise SystemExit(
        "\n[research_preflight] ✗ FATAL: citation_validation is enabled but required "
        "dependencies are missing:\n"
        f"    {', '.join(missing)}\n"
        "  Citation validation would crash and silently report 0 citations.\n"
        "  Fix: run `aido doctor --fix`  (or `pip install -e .`)\n"
        "  Or opt out by adding `citation_validation: {skip_dep_check: true}` to the config\n"
        "  (only if you genuinely want to skip citation validation).\n"
    )


def _validate_config_contract(state: ResearchState) -> None:
    """Graph-wide config-contract validation (TASK-0 Phase 1 / D9).

    Before any LLM call: resolve every model alias in the config and validate
    capability-gated options against the active backend. Hard-errors with an
    actionable message naming the offending key.

    Skipped when skip_config_contract_check is set in the config (escape hatch
    for test fixtures or partial configs).
    """
    from aido.auth import AuthError, check_family_available
    from aido.families import Family, UnknownModelFamilyError, resolve_family
    from aido.research.backends import BackendConfig, make_backend, resolve_claude_model
    from aido.research_config import resolve_spec_family

    cfg = state.get("research_config") or {}
    if cfg.get("skip_config_contract_check"):
        return

    # -- model alias resolution --
    # Collect all model alias lists from the config and validate each entry.
    # An alias is invalid if resolve_claude_model returns it unchanged AND it
    # doesn't look like a known Anthropic model id.
    alias_fields: list[tuple[str, str]] = []
    researcher_cfg = cfg.get("claude_researcher") or {}
    for field_name in ("analysis_model", "compile_model", "search_prompt_model"):
        val = researcher_cfg.get(field_name)
        if isinstance(val, list):
            alias_fields.extend((field_name, alias) for alias in val)
        elif isinstance(val, str):
            alias_fields.append((field_name, val))

    synthesis_cfg = cfg.get("synthesis") or {}
    for field_name in ("model", "summarize_model", "summarize_history_model"):
        val = synthesis_cfg.get(field_name)
        if isinstance(val, list):
            alias_fields.extend((field_name, alias) for alias in val)
        elif isinstance(val, str):
            alias_fields.append((field_name, val))

    for worker_spec in (cfg.get("stage1_workers") or {}).get("specs", []):
        try:
            resolve_spec_family(worker_spec)
        except UnknownModelFamilyError as error:
            raise SystemExit(f"\n[research_preflight] ✗ FATAL: {error}\n") from error
        model_val = worker_spec.get("model")
        if isinstance(model_val, list):
            alias_fields.extend(("stage1_workers[].model", m) for m in model_val)
        elif isinstance(model_val, str):
            alias_fields.append(("stage1_workers[].model", model_val))

    # Critic models — mirror _dispatch_critics exactly: explicit specs if present,
    # else the flag-expansion path (critics.model / model_map / heterogeneous_model).
    # The earlier version only read stage2_critics.specs[].model, so the common
    # perspectives/heterogeneous flag path (which produces the default "sonnet"
    # critics) went unchecked — that gap is what let TASK-0 through.
    depth = state.get("depth", "normal")
    critics_raw = cfg.get("critics", cfg.get("stage2_critics", {}))
    critic_specs = critics_raw.get("specs") or _expand_specs_from_flags(cfg, depth)
    for critic_spec in critic_specs:
        try:
            resolve_spec_family(critic_spec)
        except UnknownModelFamilyError as error:
            raise SystemExit(f"\n[research_preflight] ✗ FATAL: {error}\n") from error
        model_val = critic_spec.get("model")
        if isinstance(model_val, list):
            alias_fields.extend(("critics[].model", m) for m in model_val)
        elif isinstance(model_val, str):
            alias_fields.append(("critics[].model", model_val))

    for field_name, alias in alias_fields:
        if not alias:
            continue
        try:
            family = resolve_family(alias)
        except UnknownModelFamilyError:
            family = None
        if family is Family.CODEX:
            try:
                check_family_available(Family.CODEX)
            except AuthError as error:
                raise SystemExit(
                    "\n[research_preflight] ✗ FATAL: Codex model is unavailable\n"
                    f"  Field: '{field_name}'\n"
                    f"  Value: '{alias}'\n"
                    f"  {error}\n"
                ) from error
            continue
        resolved = resolve_claude_model(alias)
        # Aliases that resolve to themselves and don't look like a claude- id
        # are unrecognised. The exception: Gemini model ids (they're valid but
        # not Claude models; ignore them here — they are validated elsewhere).
        if (
            resolved == alias
            and not alias.startswith("claude-")
            and not alias.startswith("gemini")
            and not alias.startswith("deep-research")
        ):
            raise SystemExit(
                f"\n[research_preflight] ✗ FATAL: unresolvable model alias in config\n"
                f"  Field: '{field_name}'\n"
                f"  Value: '{alias}'\n"
                f"  resolve_claude_model('{alias}') returned it unchanged — "
                f"not a known alias (opus/sonnet/haiku) or a full claude-* id.\n"
                f"  Fix: use a valid alias or a full Claude model id (e.g. 'claude-opus-4-7').\n"
            )

    # -- capability-gated option validation --
    # If thinking is enabled in the config, validate that the active backend
    # supports it. CLIBridgeBackend (personal-cli solo mode) routes to the CC
    # subprocess and cannot use API thinking blocks.
    backend_raw = cfg.get("backend", {}) if isinstance(cfg, dict) else {}
    try:
        backend = make_backend(
            BackendConfig(
                **{k: v for k, v in backend_raw.items() if k in BackendConfig.__dataclass_fields__}
            )
        )
    except Exception:  # noqa: BLE001
        return  # Backend construction failed — _check_web_search_capability handles this

    # -- registry routability --
    # RoutingBackend dispatches every call through MODEL_BACKEND_REGISTRY via
    # select_backend(); a resolved Claude model absent from the registry raises
    # BackendModelMismatchError at call time. For the critic panel that error was
    # swallowed per-persona into a "weak/failed" stub, so the whole adversarial pass
    # silently no-opped and synthesis shipped un-challenged. Fail loud here instead.
    # Only meaningful for RoutingBackend — CCAgent/Fallback pass a bare alias to the
    # `claude` CLI (which resolves latest) and never consult the registry, so a
    # resolvable-but-unregistered id is fine there.
    from aido.research.backends import RoutingBackend

    if isinstance(backend, RoutingBackend):
        from aido.model_registry import backends_for_model

        for field_name, alias in alias_fields:
            if not alias:
                continue
            resolved = resolve_claude_model(alias)
            if not resolved.startswith("claude-"):
                continue  # gemini/other ids route off-registry; validated elsewhere
            if not backends_for_model(resolved):
                raise SystemExit(
                    f"\n[research_preflight] ✗ FATAL: model not routable on RoutingBackend\n"
                    f"  Field: '{field_name}'\n"
                    f"  Alias: '{alias}'  →  resolved: '{resolved}'\n"
                    f"  '{resolved}' is not in MODEL_BACKEND_REGISTRY, so RoutingBackend cannot\n"
                    f"  serve it — the call would raise BackendModelMismatchError at run time\n"
                    f"  (e.g. the critic panel degrades to zero critics and synthesis ships\n"
                    f"  un-challenged). Fix: register '{resolved}' in src/aido/model_registry.py\n"
                    f"  for the backend(s) that serve it, or point the alias's env default\n"
                    f"  (ANTHROPIC_DEFAULT_*_MODEL) at a model the registry serves.\n"
                )

    thinking_cfg = cfg.get("claude_thinking") or {}
    thinking_api_cfg = (cfg.get("claude_api") or {}).get("thinking") or {}

    thinking_enabled = any(
        bool(v) and v != "" for v in thinking_cfg.values() if isinstance(v, (str, int, float))
    ) or bool(thinking_api_cfg.get("budget_tokens", 0))

    if thinking_enabled:
        try:
            backend.validate_config("", {"thinking": True})
        except ValueError as exc:
            raise SystemExit(
                f"\n[research_preflight] ✗ FATAL: config-contract violation\n"
                f"  {exc}\n"
                f"  The active config enables extended thinking but the resolved backend\n"
                f"  ({type(backend).__name__}) does not support it.\n"
                f"  Fix: switch to an API/Vertex backend (set ANTHROPIC_API_KEY or\n"
                f"  ANTHROPIC_VERTEX_PROJECT_ID), or disable thinking in the config.\n"
            ) from exc

    log.info(
        "preflight_config_contract_ok",
        msg="[research_preflight] ✓ config-contract validation passed",
        backend=type(backend).__name__,
        thinking_enabled=thinking_enabled,
        alias_fields_checked=len(alias_fields),
    )


def _check_grounding_anchor(state: ResearchState) -> None:
    """Fail-loud if the resolved research prompt lacks the ``<grounding_instructions>``
    CoVe anchor (TASK-0 mandate).

    Enforced here on the *fully-resolved* prompt — after positional args,
    ``--report``/``--stub`` extraction, and shell-variable expansion have all landed
    in ``state`` — instead of by a PreToolUse shell hook grepping the raw command
    string. The hook was both over-inclusive (it blocked innocent monitoring
    commands that merely mentioned the phrase in an echo/grep label) and
    under-inclusive (a prompt passed via a shell variable or a stub file carried the
    anchor in the file, not the command string, so the guard only "passed" by
    accident). This check runs in milliseconds before any LLM call, so it catches the
    mistake just as early as the hook did — but precisely, on the real prompt. Smoke
    runs make no LLM calls and are exempt.
    """
    if state.get("smoke_mode"):
        return
    prompt_text = "\n".join(str(state.get(field) or "") for field in ("query", "research_prompt"))
    if not prompt_text.strip():
        # No user prompt resolved into state (e.g. a topology/smoke invocation) —
        # there is nothing to enforce here.
        return
    if "<grounding_instructions>" in prompt_text:
        log.info(
            "preflight_grounding_ok",
            msg="[research_preflight] ✓ grounding anchor present in research prompt",
        )
        return
    raise SystemExit(
        "\n[research_preflight] ✗ FATAL: research prompt is missing the "
        "<grounding_instructions> CoVe anchor (TASK-0 mandate).\n"
        "  Append the grounding block (with a domain-specific role identity) from:\n"
        "    docs/research/prompts/TEMPLATE.md\n"
        "  and re-run. Smoke runs (--smoke / AIDO_SMOKE=1) are exempt.\n"
    )


def research_preflight(state: ResearchState) -> dict:
    """Quota gate + web_search capability check before research begins.

    Sets claude_quota_tier / gemini_quota_tier. Adjusts depth/model for
    constrained states. Issues AskUserQuestion interrupt if quota is
    CAUTIOUS, RESTRICTED, or EXHAUSTED.

    Also verifies that the researcher will have web_search available
    (via default backend OR Foundry fallback) — fails loudly if not.
    """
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

    # Prompt-integrity gate: the fully-resolved research prompt must carry the
    # <grounding_instructions> anchor. Cheapest check, run first — no point
    # touching backends/quota for a malformed prompt.
    _check_grounding_anchor(state)

    # Capability gates: fail early if web_search is needed but unavailable, or if
    # citation validation is enabled but its deps are missing. Done BEFORE the
    # quota check so a misconfigured machine fails immediately without burning a
    # quota lookup roundtrip.
    _check_web_search_capability(state)
    _check_citation_deps(state)
    _validate_config_contract(state)

    # D1 trigger (a): push CC events before first quota gate so decisions use current data
    push_cc_events_async(aido_run_id=state.get("jira_key") or None)

    if _is_quota_stale():
        log.info("quota_stale", msg="[research_preflight] quota data stale — re-fetching...")
        claude_tier, gemini_tier = _get_quota_tiers(force_refresh=True)
    else:
        claude_tier, gemini_tier = _get_quota_tiers()

    log.info(
        "preflight_quota",
        msg=f"[research_preflight] quota: Claude={claude_tier} | Gemini={gemini_tier}",
        claude_tier=claude_tier,
        gemini_tier=gemini_tier,
    )

    results: dict = {
        "claude_quota_tier": claude_tier,
        "gemini_quota_tier": gemini_tier,
    }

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
        from langgraph.types import interrupt as _interrupt

        # D1 trigger (b): push CC events again so user sees accurate numbers at the gate
        push_cc_events_async(aido_run_id=state.get("jira_key") or None)

        _interrupt(
            {
                "type": "quota_gate",
                "message": (
                    f"Quota constraints detected:\n"
                    f"  Claude: {claude_tier} | Gemini: {gemini_tier}\n"
                    "This research run may be impacted. Continue?"
                ),
                "claude_tier": claude_tier,
                "gemini_tier": gemini_tier,
                "options": ["continue", "abort"],
            }
        )

    return results


def build_research_graph():
    """Build the research graph — T-10 unified round architecture.

    ```
    START → preflight → [read_jira?] → craft_prompt → dispatch(Send) ─┬→ researcher ──→ _dispatch_critics(Send) ──→ critic_node(s)─┐
                                                                       └→ gemini_researcher ──────────────────────────────────────┐  │
                                                                                                                                  ▼  ▼
                                                            deliberation_node → round_synthesis_node → convergence_node
                                                                                                                │
                                                                        ┌───────────────────── continue ────────┘
                                                                        │            commit_report → write_to_jira → END
    ```

    Dual-strategist prompt mode (craft_prompt: "dual"):
    craft_claude_search_prompt → craft_gemini_search_prompt → merge_search_prompts → dispatch

    Solo mode: only researcher_node runs. Dual mode: researcher + gemini_researcher in parallel.
    Critics dispatch from researcher_node via Send fan-out. All critics + gemini fan-in to deliberation.
    convergence_node returns Command(goto=...) to loop back or commit.
    """
    from aido.dispatch import build_authorized_invoke, build_dispatcher

    graph = StateGraph(ResearchState)
    invoke = build_authorized_invoke(build_dispatcher())

    w = _wrap_node  # TASK-0: quota prelude + test_mode interrupt
    r = _retry_wrap

    # -- Preamble nodes --
    graph.add_node("research_preflight", research_preflight)
    graph.add_node("read_jira", w(_bind_invoke(read_jira_for_research_node, invoke), "read_jira"))
    graph.add_node(
        "refine_analysis", w(_bind_invoke(refine_analysis_node, invoke), "refine_analysis")
    )

    # -- Prompt crafting --
    graph.add_node(
        "craft_claude_search_prompt",
        w(_bind_invoke(craft_claude_search_prompt_node, invoke), "craft_claude_search_prompt"),
    )
    graph.add_node(
        "craft_gemini_search_prompt",
        w(_bind_invoke(craft_gemini_search_prompt_node, invoke), "craft_gemini_search_prompt"),
    )
    graph.add_node(
        "merge_search_prompts",
        w(_bind_invoke(merge_search_prompts_node, invoke), "merge_search_prompts"),
    )

    # -- T-10 unified round nodes --
    # researcher_worker: spec-driven dispatcher (TASK-0 Phase 3). Claude-family
    # specs land here; Gemini-family specs still route to gemini_researcher directly
    # from _dispatch_t10_researchers so each path keeps its own post-node edge.
    graph.add_node(
        "researcher_worker",
        w(
            r(
                _bind_invoke(researcher_worker, invoke),
                "researcher_worker",
                "researcher_draft",
            ),
            "researcher_worker",
        ),
    )
    graph.add_node(
        "researcher", w(r(researcher_node, "researcher", "researcher_draft"), "researcher")
    )
    graph.add_node(
        "gemini_researcher",
        w(
            r(
                _bind_invoke(gemini_researcher_node, invoke),
                "gemini_researcher",
                "gemini_findings",
            ),
            "gemini_researcher",
        ),
    )
    graph.add_node("critic_node", w(_bind_invoke(critic_node, invoke), "critic_node"))
    graph.add_node("deliberation_node", w(deliberation_node, "deliberation_node"))
    graph.add_node("round_synthesis_node", w(round_synthesis_node, "round_synthesis_node"))
    graph.add_node("convergence_node", convergence_node)  # returns Command — no wrap needed

    # -- TASK-0: provenance ledger (extraction → reconcile → validation) --
    # Runs between deliberation and synthesis so synthesis sees the validated
    # ledger and tags entailed claims [VERIFIABLE] (no false downgrade).
    # Each node no-ops when provenance is disabled or there's nothing to do.
    # TASK-0 T-3: provenance_fetch runs first — fetches search-surfaced sources
    # into the ledger + live-validates URLs (closes the OQ1 fetch-coverage gap).
    graph.add_node("provenance_fetch", w(provenance_fetch_node, "provenance_fetch"))
    graph.add_node("provenance_extraction", w(provenance_extraction_node, "provenance_extraction"))
    graph.add_node("provenance_reconcile", w(provenance_reconcile_node, "provenance_reconcile"))
    graph.add_node("provenance_validation", w(provenance_validation_node, "provenance_validation"))

    # -- TASK-0: Citation validation (pre-commit, optional) --
    graph.add_node("citation_validation", w(_maybe_validate_citations, "citation_validation"))

    # -- TASK-0: verify_and_remediate (pre-commit auto-fix integrity verifier; D7) --
    graph.add_node("verify_and_remediate", w(verify_and_remediate_node, "verify_and_remediate"))

    # -- TASK-0: citation-enforcement gate + bounded self-healing loop --
    # The gate (returns Command — no wrap) deterministically blocks any URL-less /
    # unvalidated [VERIFIABLE]; resolve_citations does surgical repair and
    # loops back; classify_and_tag is the terminal exit on MAX-attempt exhaustion.
    graph.add_node("citation_enforcement_gate", citation_enforcement_gate)
    graph.add_node("citation_format", w(citation_format_node, "citation_format"))
    graph.add_node("resolve_citations", w(resolve_citations_node, "resolve_citations"))
    graph.add_node("classify_and_tag", w(classify_and_tag_node, "classify_and_tag"))

    # -- Commit --
    graph.add_node("commit_report", w(commit_report_node, "commit_report"))
    graph.add_node(
        "write_to_jira", w(_bind_invoke(write_research_to_jira_node, invoke), "write_to_jira")
    )

    # START → preflight → routing
    graph.add_edge(START, "research_preflight")
    graph.add_conditional_edges(
        "research_preflight",
        _route_start_research,
        ["refine_analysis", "read_jira", "craft_claude_search_prompt"],
    )

    # After Jira read / refine → craft_prompt
    graph.add_edge("read_jira", "craft_claude_search_prompt")
    graph.add_edge("refine_analysis", "craft_claude_search_prompt")

    # After craft_prompt → dual strategist or dispatch researchers
    researchers = ["gemini_researcher", "researcher_worker"]
    critics = ["deliberation_node", "critic_node"]
    graph.add_conditional_edges(
        "craft_claude_search_prompt",
        _route_after_search_prompt_craft,
        ["craft_gemini_search_prompt", *researchers],
    )
    graph.add_edge("craft_gemini_search_prompt", "merge_search_prompts")
    graph.add_conditional_edges("merge_search_prompts", _dispatch_t10_researchers, researchers)

    # T-10 round: researcher_worker (spec-driven) → critics dispatch (fan-out via Send)
    # Legacy researcher node keeps its edge for any direct callers / tests.
    graph.add_conditional_edges("researcher_worker", _dispatch_critics, critics)
    graph.add_conditional_edges("researcher", _dispatch_critics, critics)

    # Dual mode: gemini_researcher → deliberation_node directly
    graph.add_edge("gemini_researcher", "deliberation_node")

    # Each critic_node → deliberation_node (fan-in — LangGraph waits for all parallel branches)
    graph.add_edge("critic_node", "deliberation_node")

    # deliberation → provenance (fetch → extract → reconcile → validate) → synthesis → convergence
    graph.add_edge("deliberation_node", "provenance_fetch")
    graph.add_edge("provenance_fetch", "provenance_extraction")
    graph.add_edge("provenance_extraction", "provenance_reconcile")
    graph.add_edge("provenance_reconcile", "provenance_validation")
    graph.add_edge("provenance_validation", "round_synthesis_node")
    graph.add_edge("round_synthesis_node", "convergence_node")

    # convergence_node returns Command(goto=...); its Command[Literal] annotation is its edges

    # TASK-0: citation_validation → verify_and_remediate → commit_report
    # TASK-0: verify_and_remediate runs immediately before commit_report; the node
    # itself decides to skip based on depth config (D8: skip quick, sonnet normal,
    # opus thorough+), --skip CLI flag, smoke mode, or first-run (no prior body).
    graph.add_edge("citation_validation", "verify_and_remediate")

    # TASK-0: verify_and_remediate → citation_enforcement_gate → {commit_report |
    # resolve_citations(loop) | classify_and_tag}. The gate's Command[Literal] annotation
    # declares those routes, so they need no static edges; resolve loops back, classify exits.
    graph.add_edge("verify_and_remediate", "citation_format")
    graph.add_edge("citation_format", "citation_enforcement_gate")
    graph.add_edge("resolve_citations", "citation_enforcement_gate")
    graph.add_edge("classify_and_tag", "commit_report")

    # commit_report → write_to_jira → END
    graph.add_edge("write_to_jira", END)

    return graph.compile(checkpointer=_get_checkpointer())
