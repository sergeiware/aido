"""Reflection system — graduated triage, metrics, and level handlers.

Provides:
- RunMetrics: per-run metrics collected from UsageTracker/ProgressTracker
- ReflectionLevel: L0-L4 graduated severity levels
- triage_reflection(): pure function that scores severity and returns a level
- L1/L2 handlers: pure functions for micro-fix and quick analysis
- AccumulatedFriction: tracks graph-level friction patterns across nodes
"""

from __future__ import annotations

import enum
import json
import logging
import os
import re
from dataclasses import dataclass, field

from aido.families import Family
from aido.node_calls import call_turn

log = logging.getLogger(__name__)


class ReflectionLevel(enum.IntEnum):
    """Graduated reflection levels — higher = more expensive analysis."""

    L0_PASS = 0  # Clean node, no action
    L1_MICRO_FIX = 1  # Minor issue, auto-apply T1 fix (<1ms, pure function)
    L2_QUICK_ANALYSIS = 2  # Moderate issue, pattern-based heuristics (<10ms, pure function)
    L3_FOCUSED = 3  # Significant issue, single haiku LLM call (~3-5s)
    L4_FULL = 4  # Severe/systemic issue, full 4-node subgraph (~5-10s)


@dataclass
class RunMetrics:
    """Collected after every aido graph run."""

    run_id: str
    graph_type: str  # research, implement, fix, review, build, tests
    depth: str = ""  # quick, normal, thorough, deep
    mode: str = ""  # solo, dual
    timestamp: str = ""  # ISO 8601

    # Timing
    total_duration_s: float = 0.0
    per_node_latency: dict[str, float] = field(default_factory=dict)

    # Token usage
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    per_node_tokens: dict[str, tuple[int, int]] = field(default_factory=dict)

    # Reliability
    retry_count: int = 0
    fallback_triggers: int = 0
    zero_output_events: int = 0
    errors: list[str] = field(default_factory=list)

    # Quality (graph-type specific — None if not applicable)
    source_count: int | None = None
    citation_count: int | None = None
    report_length: int | None = None
    test_pass_rate: float | None = None
    loops_completed: int | None = None

    # Project context for cross-machine sync filtering
    project_root: str | None = None


@dataclass
class TriageThresholds:
    """Configurable severity score → level mapping."""

    l1_max: int = 2  # score 1-2 → L1
    l2_max: int = 4  # score 3-4 → L2
    l3_max: int = 6  # score 5-6 → L3
    # score 7+ → L4


@dataclass
class AccumulatedFriction:
    """Tracks graph-level friction patterns across nodes within a single run."""

    total_fallbacks: int = 0
    total_retries: int = 0
    total_errors: int = 0
    total_timeouts: int = 0
    consecutive_issues: int = 0  # consecutive nodes with severity > 0
    l3_triggers: int = 0  # how many times L3 has fired this run
    l4_triggers: int = 0
    llm_reflection_count: int = 0  # total L3+L4 count for per-run cap
    nodes_processed: int = 0

    def record_node(self, node_metrics: dict, level: ReflectionLevel) -> None:
        """Update accumulated state after processing a node."""
        self.nodes_processed += 1
        self.total_fallbacks += node_metrics.get("fallback_count", 0)
        self.total_retries += node_metrics.get("retries", 0)
        if node_metrics.get("error"):
            self.total_errors += 1
        if node_metrics.get("timed_out"):
            self.total_timeouts += 1

        if level > ReflectionLevel.L0_PASS:
            self.consecutive_issues += 1
        else:
            self.consecutive_issues = 0

        if level == ReflectionLevel.L3_FOCUSED:
            self.l3_triggers += 1
            self.llm_reflection_count += 1
        elif level == ReflectionLevel.L4_FULL:
            self.l4_triggers += 1
            self.llm_reflection_count += 1


@dataclass
class ReflectionChange:
    """A single change proposed or applied by reflection."""

    parameter: str  # e.g., "timeouts.synthesis_call_s"
    current_value: str
    proposed_value: str
    reason: str
    level: str  # "L1", "L2", "L3", "L4"
    tier: str  # "T1", "T2", "T3", "T4"
    node_name: str = ""  # which node triggered this
    applied: bool = False


# --- T1 auto-apply bounds ---

T1_BOUNDS = {
    "claude_call_s": (30, 600),
    "gemini_call_s": (30, 600),
    "synthesis_call_s": (60, 3600),
    "compile_call_s": (60, 1200),
    "total_run_s": (600, 14400),
    "cli_timeout_retries": (0, 5),
}

# Mapping from node name patterns to timeout config keys
_NODE_TIMEOUT_MAP = {
    "synthesis": "synthesis_call_s",
    "compile": "compile_call_s",
    "claude": "claude_call_s",
    "gemini": "gemini_call_s",
}


def _timeout_key_for_node(node_name: str) -> str:
    """Map a node name to its timeout config key."""
    lower = node_name.lower()
    for pattern, key in _NODE_TIMEOUT_MAP.items():
        if pattern in lower:
            return key
    # Default to claude_call_s for unknown nodes
    return "claude_call_s"


def _get_timeout_for_node(node_name: str, config: dict) -> int:
    """Get the current timeout value for a node from research_config."""
    key = _timeout_key_for_node(node_name)
    timeouts = config.get("timeouts", {})
    return timeouts.get(key, 120)


def triage_reflection(
    node_name: str,
    node_metrics: dict,
    accumulated: AccumulatedFriction,
    thresholds: TriageThresholds | None = None,
) -> ReflectionLevel:
    """Determine how much reflection effort this node warrants.

    Pure function, <1ms. Runs after EVERY node.
    Computes a severity score from node-level and graph-level signals,
    then maps it to a reflection level using configurable thresholds.
    """
    if thresholds is None:
        thresholds = TriageThresholds()

    severity = 0

    # Capacity errors handled by fallback chain don't count as friction.
    # If the fallback chain succeeded (node produced valid output despite
    # capacity errors), there's nothing to reflect on.
    capacity_handled = node_metrics.get("capacity_handled", False)

    # Individual node signals
    if node_metrics.get("timed_out") and not capacity_handled:
        severity += 3
    if node_metrics.get("error"):
        severity += 3
    if node_metrics.get("zero_output"):
        severity += 2

    fallback_count = node_metrics.get("fallback_count", 0)
    if not capacity_handled:
        if fallback_count >= 2:
            severity += 2
        elif fallback_count >= 1:
            severity += 1

    retries = node_metrics.get("retries", 0)
    if retries >= 2:
        severity += 1

    # Accumulated graph-level signals (pattern detection)
    if accumulated.l3_triggers >= 2 or accumulated.consecutive_issues >= 3:
        severity += 4  # systemic pattern → escalate

    if accumulated.total_fallbacks >= 4:
        severity += 2  # fallback chain burning across the run

    # Map score to level
    if severity == 0:
        return ReflectionLevel.L0_PASS
    elif severity <= thresholds.l1_max:
        return ReflectionLevel.L1_MICRO_FIX
    elif severity <= thresholds.l2_max:
        return ReflectionLevel.L2_QUICK_ANALYSIS
    elif severity <= thresholds.l3_max:
        return ReflectionLevel.L3_FOCUSED
    else:
        return ReflectionLevel.L4_FULL


def apply_l1_fixes(
    node_name: str,
    node_metrics: dict,
    research_config: dict,
) -> list[ReflectionChange]:
    """L1 micro-fix: auto-apply bounded T1 changes.

    Pure function. Handles timeout bumps and retry adjustments.
    Only acts on genuine friction — skips timeouts that were handled
    gracefully (capacity_handled=True means the system already recovered).
    Returns list of applied changes.
    """
    changes: list[ReflectionChange] = []

    # Timeout bump — only if the timeout was NOT handled gracefully.
    # If capacity_handled is True, the system already recovered (e.g., fallback
    # chain succeeded, auto-skip by design). Bumping the timeout would just
    # make runs slower for no benefit.
    if node_metrics.get("timed_out") and not node_metrics.get("capacity_handled", False):
        key = _timeout_key_for_node(node_name)
        current = _get_timeout_for_node(node_name, research_config)
        bounds = T1_BOUNDS.get(key, (30, 600))
        proposed = min(int(current * 1.5), bounds[1])

        if proposed != current:
            # Apply to config
            research_config.setdefault("timeouts", {})[key] = proposed
            changes.append(
                ReflectionChange(
                    parameter=f"timeouts.{key}",
                    current_value=str(current),
                    proposed_value=str(proposed),
                    reason=f"{node_name} timed out at {current}s",
                    level="L1",
                    tier="T1",
                    node_name=node_name,
                    applied=True,
                )
            )

    return changes


def apply_l2_analysis(
    node_name: str,
    node_metrics: dict,
    accumulated: AccumulatedFriction,
    research_config: dict,
) -> list[ReflectionChange]:
    """L2 quick analysis: pattern-based heuristics.

    Pure function. Looks at accumulated run patterns, not just this node.
    Can adjust configs that require pattern context.
    Returns list of changes (applied or flagged).
    """
    changes: list[ReflectionChange] = []

    # First, apply any L1-level fixes
    changes.extend(apply_l1_fixes(node_name, node_metrics, research_config))

    # Flag high fallback counts as T2 (needs human review for model chain changes)
    fallback_count = node_metrics.get("fallback_count", 0)
    if fallback_count >= 2:
        changes.append(
            ReflectionChange(
                parameter=f"models.{node_name}",
                current_value="current chain",
                proposed_value="reorder (needs review)",
                reason=f"{node_name} triggered {fallback_count} fallbacks"
                f" ({accumulated.total_fallbacks} total this run)",
                level="L2",
                tier="T2",
                node_name=node_name,
                applied=False,  # T2 flagged, not auto-applied
            )
        )

    # Bump retries if consistently hitting retry limit
    if node_metrics.get("retries", 0) >= 2 and accumulated.total_retries >= 4:
        key = "cli_timeout_retries"
        current = research_config.get("retries", {}).get(key, 1)
        bounds = T1_BOUNDS.get(key, (0, 5))
        proposed = min(current + 1, bounds[1])
        if proposed != current:
            research_config.setdefault("retries", {})[key] = proposed
            changes.append(
                ReflectionChange(
                    parameter=f"retries.{key}",
                    current_value=str(current),
                    proposed_value=str(proposed),
                    reason=f"Accumulated {accumulated.total_retries} retries across "
                    f"{accumulated.nodes_processed} nodes",
                    level="L2",
                    tier="T1",
                    node_name=node_name,
                    applied=True,
                )
            )

    return changes


# --- JSON parsing helpers ---


def _parse_llm_json(raw: str) -> dict:
    """Parse JSON from an LLM response, handling markdown fences and malformed output."""
    if not raw or not raw.strip():
        return {}
    text = raw.strip()
    # Strip markdown code fences
    fence_match = re.search(r"```(?:json)?\s*\n?(.*?)```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return {}


def _classify_tier(parameter: str, current_value: str, proposed_value: str) -> str:
    """Classify a proposed change into T1-T4 risk tiers.

    T1: timeout/retry params within T1_BOUNDS (auto-apply safe)
    T2: model chain changes or out-of-bounds T1 params
    T3: prompt/style changes
    T4: graph topology changes
    """
    for bounds_key, (lo, hi) in T1_BOUNDS.items():
        if bounds_key in parameter:
            try:
                val = float(proposed_value)
                if lo <= val <= hi:
                    return "T1"
                return "T2"  # out of bounds
            except (ValueError, TypeError):
                return "T2"

    if any(kw in parameter.lower() for kw in ("prompt", "style", "citation", "craft")):
        return "T3"

    if any(kw in parameter.lower() for kw in ("graph", "topology", "node_order")):
        return "T4"

    return "T2"


def _compute_z_scores(current: dict, baselines: dict) -> dict:
    """Compute z-scores for current metrics vs historical baselines."""
    z_scores = {}
    for key, stats in baselines.items():
        if key in current and stats.get("std", 0) > 0:
            z_scores[key] = (current[key] - stats["mean"]) / stats["std"]
        elif key in current:
            z_scores[key] = 0.0
    return z_scores


def _build_l3_prompt(
    node_name: str,
    node_metrics: dict,
    accumulated: AccumulatedFriction,
    research_config: dict,
) -> str:
    """Build the prompt for L3 focused reflection."""
    timeout_key = _timeout_key_for_node(node_name)
    current_timeout = _get_timeout_for_node(node_name, research_config)

    return (
        "You are analyzing a single node in an aido orchestrator run that experienced friction.\n\n"
        f"## Node: {node_name}\n"
        f"Metrics: {json.dumps(node_metrics, default=str)}\n\n"
        f"## Accumulated Run Friction\n"
        f"Total fallbacks: {accumulated.total_fallbacks}, "
        f"Total retries: {accumulated.total_retries}, "
        f"Total errors: {accumulated.total_errors}, "
        f"Nodes processed: {accumulated.nodes_processed}\n\n"
        f"## Current Config\n"
        f"Timeout key: {timeout_key} = {current_timeout}s\n"
        f"Config snippet: {json.dumps({k: v for k, v in research_config.items() if k in ('timeouts', 'retries')}, default=str)}\n\n"
        "Explain WHY the friction occurred and propose a specific parameter change.\n"
        "Output JSON:\n"
        "{\n"
        '  "friction_points": [\n'
        '    {"description": "...", "severity": "low|medium|high", '
        '"parameter": "config.path", "current_value": "...", '
        '"proposed_value": "...", "rationale": "..."}\n'
        "  ],\n"
        '  "summary": "one sentence"\n'
        "}\n"
    )


def _build_l4_prompt(
    run_metrics: RunMetrics,
    baselines: dict,
    z_scores: dict,
    execution_events: list[str],
) -> str:
    """Build the prompt for L4 full reflection."""
    baseline_lines = []
    for key, stats in baselines.items():
        baseline_lines.append(
            f"  {key}: {stats['mean']:.1f} +/- {stats['std']:.1f} (n={stats['n']})"
        )
    baselines_str = "\n".join(baseline_lines) if baseline_lines else "  (no historical data)"

    anomaly_lines = []
    for key, z in z_scores.items():
        if abs(z) > 2:
            anomaly_lines.append(f"  {key}: z={z:.1f}")
    anomalies_str = "\n".join(anomaly_lines) if anomaly_lines else "  (none)"

    filtered = [
        e
        for e in execution_events
        if any(kw in e.lower() for kw in ("error", "retry", "fallback", "timeout", "fail"))
    ]
    events_str = "\n".join(f"  - {e}" for e in filtered[:20]) if filtered else "  (none)"

    return (
        "You are analyzing an aido orchestrator run for friction and improvement opportunities.\n\n"
        f"## Run Metrics\n"
        f"  Graph: {run_metrics.graph_type}, Depth: {run_metrics.depth}, Mode: {run_metrics.mode}\n"
        f"  Duration: {run_metrics.total_duration_s:.1f}s\n"
        f"  Tokens: {run_metrics.total_input_tokens} in / {run_metrics.total_output_tokens} out\n"
        f"  Retries: {run_metrics.retry_count}, Fallbacks: {run_metrics.fallback_triggers}\n"
        f"  Zero-output events: {run_metrics.zero_output_events}\n"
        f"  Errors: {', '.join(run_metrics.errors) if run_metrics.errors else 'none'}\n\n"
        f"## Historical Baselines (last N runs)\n{baselines_str}\n\n"
        f"## Z-Score Anomalies\n{anomalies_str}\n\n"
        f"## Execution Trace (errors/retries/fallbacks only)\n{events_str}\n\n"
        "Identify friction points and propose specific parameter changes.\n"
        "Output JSON:\n"
        "{\n"
        '  "friction_points": [\n'
        '    {"description": "...", "severity": "low|medium|high", '
        '"parameter": "config.path", "current_value": "...", '
        '"proposed_value": "...", "rationale": "..."}\n'
        "  ],\n"
        '  "summary": "one paragraph"\n'
        "}\n"
    )


def _changes_from_friction_points(
    friction_points: list[dict],
    level: str,
    node_name: str,
    research_config: dict,
    run_id: str,
    graph_type: str,
    conn=None,
) -> list[ReflectionChange]:
    """Convert parsed friction points into ReflectionChange objects.

    Auto-applies T1 within bounds (unless circuit-breaker frozen).
    Stores T2+ as proposals. Logs all to audit trail.
    """
    import aido.reflection_db as _db

    changes = []
    for fp in friction_points:
        param = fp.get("parameter", "")
        current = str(fp.get("current_value", ""))
        proposed = str(fp.get("proposed_value", ""))
        rationale = fp.get("rationale", fp.get("description", ""))
        severity = fp.get("severity", "medium")

        if not param:
            continue

        tier = _classify_tier(param, current, proposed)
        applied = False

        if tier == "T1":
            frozen = _db.is_parameter_frozen(param, conn=conn)
            if not frozen:
                applied = _apply_config_change(param, proposed, research_config)

        change = ReflectionChange(
            parameter=param,
            current_value=current,
            proposed_value=proposed,
            reason=rationale,
            level=level,
            tier=tier,
            node_name=node_name,
            applied=applied,
        )
        changes.append(change)

        try:
            _db.log_audit_entry(run_id, graph_type, change, conn=conn)
        except Exception:  # noqa: BLE001, S110 - audit persistence is best-effort
            pass

        if tier != "T1" or not applied:
            try:
                _db.insert_proposal(
                    run_id=run_id,
                    graph_type=graph_type,
                    parameter=param,
                    current_value=current,
                    proposed_value=proposed,
                    rationale=rationale,
                    risk_tier=tier,
                    severity=severity,
                    conn=conn,
                )
            except Exception:  # noqa: BLE001, S110 - proposal persistence is best-effort
                pass

    return changes


def _apply_config_change(parameter: str, proposed_value: str, config: dict) -> bool:
    """Apply a parameter change to the research config dict. Returns True if applied."""
    parts = parameter.split(".")
    if len(parts) != 2:
        return False

    section, key = parts
    try:
        val = _coerce_value(proposed_value)
    except ValueError:
        return False

    config.setdefault(section, {})[key] = val
    return True


def _coerce_value(value: str):
    """Coerce a string value to int or float if possible."""
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


# --- L3 Focused Reflection ---


def apply_l3_focused(
    node_name: str,
    node_metrics: dict,
    accumulated: AccumulatedFriction,
    research_config: dict,
    run_id: str = "",
    graph_type: str = "",
    conn=None,
    model: str = "haiku",
) -> list[ReflectionChange]:
    """L3 focused reflection -- single LLM call for targeted analysis.

    Scoped to this specific node's friction. Narrow prompt: this node's
    metrics + accumulated friction summary. Produces targeted proposals with
    causal explanation.
    """
    prompt = _build_l3_prompt(node_name, node_metrics, accumulated, research_config)

    try:
        response = call_turn(None, prompt, family=Family.CLAUDE, model=model, max_turns=1)
    except Exception as e:  # noqa: BLE001 - reflection must fail closed to no changes
        log.warning("L3 reflection LLM call failed: %s", e)
        return []

    if not response.success or not response.content:
        return []

    parsed = _parse_llm_json(response.content)
    if not parsed or "friction_points" not in parsed:
        return []

    return _changes_from_friction_points(
        parsed["friction_points"],
        level="L3",
        node_name=node_name,
        research_config=research_config,
        run_id=run_id,
        graph_type=graph_type,
        conn=conn,
    )


# --- L4 Full Reflection ---


def run_l4_reflection(
    run_metrics: RunMetrics,
    research_config: dict,
    execution_events: list[str],
    graph_type: str,
    run_id: str = "",
    conn=None,
    model: str = "sonnet",
) -> list[ReflectionChange]:
    """L4 full reflection -- the complete analysis pipeline.

    Four phases:
    1. collect_metrics: query historical baselines from SQLite
    2. analyze_friction: LLM analysis with baselines + z-scores
    3. classify_risk: map proposals to T1-T4 tiers
    4. persist: store proposals, auto-apply T1, log audit trail
    """
    import aido.reflection_db as _db

    baselines = _db.get_baseline_stats(graph_type, conn=conn)

    current_values = {
        "total_duration_s": run_metrics.total_duration_s,
        "retry_count": float(run_metrics.retry_count),
        "fallback_triggers": float(run_metrics.fallback_triggers),
        "total_input_tokens": float(run_metrics.total_input_tokens),
        "total_output_tokens": float(run_metrics.total_output_tokens),
    }
    z_scores = _compute_z_scores(current_values, baselines)

    prompt = _build_l4_prompt(run_metrics, baselines, z_scores, execution_events)

    try:
        response = call_turn(None, prompt, family=Family.CLAUDE, model=model, max_turns=1)
    except Exception as e:  # noqa: BLE001 - reflection must fail closed to no changes
        log.warning("L4 reflection LLM call failed: %s", e)
        return []

    if not response.success or not response.content:
        return []

    parsed = _parse_llm_json(response.content)
    if not parsed or "friction_points" not in parsed:
        return []

    changes = _changes_from_friction_points(
        parsed["friction_points"],
        level="L4",
        node_name="(full-run)",
        research_config=research_config,
        run_id=run_id,
        graph_type=graph_type,
        conn=conn,
    )

    # --- Post-analysis: outcome checking, promotions, experience bank ---
    try:
        refl_cfg_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            "configs",
            "reflection.yaml",
        )
        obs_window = 3
        try:
            import yaml as _yaml

            with open(refl_cfg_path) as _f:
                obs_window = _yaml.safe_load(_f).get("reflection", {}).get("observation_window", 3)
        except Exception:  # noqa: BLE001, S110 - optional config keeps its default
            pass

        # Check outcomes of previously applied proposals
        due = _db.outcome_check(graph_type, observation_window=obs_window, conn=conn)
        for item in due:
            log.info(
                "Outcome due for proposal %d (param=%s)", item["proposal_id"], item["parameter"]
            )

        # Check for episodic-to-semantic promotions
        promotions = _db.check_promotions(graph_type, conn=conn)
        for promo in promotions:
            log.info(
                "Promotion candidate: %s (%.0f%% success over %d applications)",
                promo["parameter"],
                promo["success_rate"] * 100,
                promo["total_applications"],
            )

        # Insert run into experience bank
        quality = 0.0
        if run_metrics.report_length and run_metrics.report_length > 0:
            quality = min(1.0, run_metrics.report_length / 100_000)
        _db.insert_experience(
            run_id=run_id or run_metrics.run_id,
            graph_type=graph_type,
            query_summary=f"{graph_type} run ({run_metrics.depth}/{run_metrics.mode})",
            depth=run_metrics.depth or "unknown",
            mode=run_metrics.mode or "solo",
            model_chain=[],
            quality_score=quality,
            source_count=run_metrics.source_count,
            total_duration_s=run_metrics.total_duration_s,
            total_tokens=run_metrics.total_input_tokens + run_metrics.total_output_tokens,
            success=len(run_metrics.errors) == 0,
            project_root=run_metrics.project_root,
            conn=conn,
        )
    except Exception as e:  # noqa: BLE001 - post-analysis must not block reflection results
        log.warning("L4 post-analysis (outcome/promotion/experience) failed: %s", e)

    return changes


# --- Terminal gate ---


def should_reflect(accumulated: AccumulatedFriction) -> bool:
    """Terminal gate: should L4 fire after the run completes?

    Returns True if notable friction occurred but L4 hasn't already fired.
    """
    if accumulated.l4_triggers > 0:
        return False
    return (
        accumulated.total_retries >= 3
        or accumulated.total_fallbacks >= 1
        or accumulated.total_errors >= 1
    )


# --- Summary formatting ---


def format_reflection_summary(
    changes: list[ReflectionChange],
    accumulated: AccumulatedFriction,
    level_counts: dict[int, int],
) -> str:
    """Format a summary of reflection actions for CLI output.

    Returns empty string if no reflection actions occurred.
    """
    if not changes and all(v == 0 for k, v in level_counts.items() if k > 0):
        return ""

    applied = [c for c in changes if c.applied]
    flagged = [c for c in changes if not c.applied]

    lines = ["", "-- Reflection " + "-" * 55]

    parts = []
    for lvl in sorted(level_counts.keys()):
        count = level_counts[lvl]
        if count > 0:
            parts.append(f"{count} L{lvl}")
    total = accumulated.nodes_processed
    lines.append(f"  Triage: {total} nodes ({', '.join(parts)})")

    if applied:
        details = ", ".join(
            f"{c.parameter.split('.')[-1]} {c.current_value}->{c.proposed_value}" for c in applied
        )
        lines.append(f"  Auto-applied: {len(applied)} ({details})")

    if flagged:
        details = ", ".join(
            f"{c.parameter.split('.')[-1]} -- {c.tier}, needs review" for c in flagged[:3]
        )
        lines.append(f"  Flagged: {len(flagged)} ({details})")

    if accumulated.llm_reflection_count > 0:
        lines.append(f"  LLM reflections: {accumulated.llm_reflection_count} (L3+L4)")

    lines.append("-" * 69)
    return "\n".join(lines)


# --- CLI formatting helpers ---


def _format_audit_log(entries: list[dict]) -> str:
    """Format audit log entries as a table."""
    if not entries:
        return "No audit log entries found."
    header = f"{'Time':<20} {'Run':<10} {'Node':<18} {'Level':<5} {'Parameter':<28} {'Change':<20} {'Status':<14}"
    lines = [header, "-" * len(header)]
    for e in entries:
        ts = (e.get("created_at") or "")[:19]
        run = (e.get("run_id") or "")[:9]
        node = (e.get("node_name") or "")[:17]
        level = e.get("level", "")
        param = (e.get("parameter") or "")[:27]
        change = f"{(e.get('old_value') or '')[:8]}->{(e.get('new_value') or '')[:8]}"
        status = (e.get("approval_status") or "")[:13]
        lines.append(
            f"{ts:<20} {run:<10} {node:<18} {level:<5} {param:<28} {change:<20} {status:<14}"
        )
    return "\n".join(lines)


def _format_experience_bank(entries: list[dict]) -> str:
    """Format experience bank entries as a table."""
    if not entries:
        return "No experience bank entries found."
    header = f"{'Time':<20} {'Run':<10} {'Graph':<10} {'Depth':<7} {'Query':<30} {'Score':<6} {'Sources':<8} {'OK':<3}"
    lines = [header, "-" * len(header)]
    for e in entries:
        ts = (e.get("created_at") or "")[:19]
        run = (e.get("run_id") or "")[:9]
        gt = (e.get("graph_type") or "")[:9]
        depth = (e.get("depth") or "")[:6]
        query = (e.get("query_summary") or "")[:29]
        score = f"{e.get('quality_score', 0):.2f}" if e.get("quality_score") is not None else ""
        sources = str(e.get("source_count", "") or "")[:7]
        ok = "Y" if e.get("success") else "N"
        lines.append(
            f"{ts:<20} {run:<10} {gt:<10} {depth:<7} {query:<30} {score:<6} {sources:<8} {ok:<3}"
        )
    return "\n".join(lines)


def _format_run_history(runs: list[dict]) -> str:
    """Format run metrics history as a table."""
    if not runs:
        return "No run history found."
    header = f"{'Time':<20} {'Run':<10} {'Graph':<10} {'Depth':<7} {'Duration':<10} {'Retries':<8} {'Fallbacks':<10}"
    lines = [header, "-" * len(header)]
    for r in runs:
        ts = (r.get("created_at") or "")[:19]
        run = (r.get("run_id") or "")[:9]
        gt = (r.get("graph_type") or "")[:9]
        depth = (r.get("depth") or "")[:6]
        dur = f"{r.get('total_duration_s', 0):.1f}s" if r.get("total_duration_s") else ""
        retries = str(r.get("retry_count", 0))
        fallbacks = str(r.get("fallback_triggers", 0))
        lines.append(
            f"{ts:<20} {run:<10} {gt:<10} {depth:<7} {dur:<10} {retries:<8} {fallbacks:<10}"
        )
    return "\n".join(lines)


def _format_run_review(run_id: str, entries: list[dict]) -> str:
    """Format changes from a specific run for review."""
    if not entries:
        return f"No reflection changes found for run {run_id}."
    lines = [f"Reflection changes for run: {run_id}", "-" * 60]
    for e in entries:
        level = e.get("level", "")
        param = e.get("parameter", "")
        old = e.get("old_value", "")
        new = e.get("new_value", "")
        reason = e.get("rationale", "")
        status = e.get("approval_status", "")
        lines.append(f"  [{level}] {param}: {old} -> {new}")
        lines.append(f"         Reason: {reason}")
        lines.append(f"         Status: {status}")
    return "\n".join(lines)


def _format_pending_proposals(proposals: list[dict]) -> str:
    """Format pending proposals as a table."""
    if not proposals:
        return "No pending proposals."
    header = f"{'ID':<5} {'Time':<20} {'Parameter':<28} {'Current->Proposed':<24} {'Reason':<30} {'Tier':<5}"
    lines = [header, "-" * len(header)]
    for p in proposals:
        pid = str(p.get("id", ""))[:4]
        ts = (p.get("created_at") or "")[:19]
        param = (p.get("parameter") or "")[:27]
        change = f"{(p.get('current_value') or '')[:10]}->{(p.get('proposed_value') or '')[:10]}"
        reason = (p.get("rationale") or "")[:29]
        tier = p.get("risk_tier", "")
        lines.append(f"{pid:<5} {ts:<20} {param:<28} {change:<24} {reason:<30} {tier:<5}")
    return "\n".join(lines)
