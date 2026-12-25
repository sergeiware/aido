"""Tier-1 deterministic metrics pass (TASK-0 Phase 2).

Exact, cheap, non-hallucinating analysis over the unified ``analyzer_events`` log
(design §"Tier 1"). Each metric computes a fixed signal — chronic verifier-failure
clusters, escalation hotspots, token-budget waste, retry storms, oracle-pin
mismatches, divergence counts — and emits deterministic :class:`Finding`s that need
**no calibration** and carry must-fix authority immediately. Tier-1 output is also
the noise anchor for tier-2 (a generative finding a metric corroborates is far more
trustworthy).

Storage-agnostic: every metric operates on a list of event dicts (rows shaped like
``analyzer_events``), so it is testable on a synthetic log and independent of the
substrate. :func:`load_events` reads them from a live engine when needed.

**Event attribute contract.** Metrics read ``gen_ai.*``-shaped attribute keys off
each event's ``attributes`` (the ingestion normalization populates them):
``gen_ai.node.name``, ``gen_ai.verifier.outcome`` (``pass``/``fail``),
``gen_ai.verifier.tier``, ``gen_ai.retry.count``, ``gen_ai.usage.total_tokens``,
``oracle_pin_mismatch`` (bool), ``decision_type``. A metric emits **nothing** when
its slice of the log is empty — never a zero-valued false finding.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

# --- severities (tier-1 may carry must_fix immediately; efficiency signals advise) ---
MUST_FIX = "must_fix"
WORTH_CONSIDERING = "worth_considering"
ADVISORY = "advisory"


@dataclass(frozen=True)
class Tier1Config:
    """Thresholds for the deterministic metrics (config over hardcoded values)."""

    verifier_failure_min: int = 3  # occurrences before a failure cluster is chronic
    escalation_hotspot_min: int = 3
    budget_waste_tokens: int = 500_000  # per-run total-token ceiling
    retry_storm_min: int = 3  # retries in one run
    divergence_min: int = 2  # recurrences of a divergence decision-type


@dataclass
class Finding:
    """A raw tier-1 occurrence. Deterministic → confidence 1.0, corroborated=True."""

    metric: str
    severity: str
    title: str
    fingerprint: str
    evidence: dict[str, Any] = field(default_factory=dict)
    tier: str = "deterministic"
    confidence: float = 1.0
    corroborated: bool = True


def _attr(event: dict, key: str, default: Any = None) -> Any:
    return (event.get("attributes") or {}).get(key, default)


def _node(event: dict) -> str:
    return _attr(event, "gen_ai.node.name") or event.get("type") or "unknown"


# --- the six metrics -------------------------------------------------------


def verifier_failure_clusters(events: list[dict], config: Tier1Config) -> list[Finding]:
    """Chronic verifier-failure clusters — repeated failures at the same node+tier."""
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for e in events:
        if e.get("type") == "verifier" and _attr(e, "gen_ai.verifier.outcome") == "fail":
            tier = str(_attr(e, "gen_ai.verifier.tier", ""))
            groups[(_node(e), tier)].append(e.get("run_id"))
    findings = []
    for (node, tier), run_ids in groups.items():
        if len(run_ids) >= config.verifier_failure_min:
            findings.append(
                Finding(
                    metric="verifier_failure_cluster",
                    severity=MUST_FIX,
                    title=f"Chronic verifier failures at {node} (tier {tier or '?'})",
                    fingerprint=f"verifier_failure:{node}:{tier}",
                    evidence={
                        "node": node,
                        "tier": tier,
                        "count": len(run_ids),
                        "run_ids": [r for r in run_ids if r],
                    },
                )
            )
    return findings


def escalation_hotspots(events: list[dict], config: Tier1Config) -> list[Finding]:
    """Escalation hotspots — a node that escalates to a human repeatedly."""
    groups: dict[str, list[str]] = defaultdict(list)
    for e in events:
        if e.get("type") == "escalation":
            groups[_node(e)].append(e.get("run_id"))
    findings = []
    for node, run_ids in groups.items():
        if len(run_ids) >= config.escalation_hotspot_min:
            findings.append(
                Finding(
                    metric="escalation_hotspot",
                    severity=MUST_FIX,
                    title=f"Escalation hotspot at {node}",
                    fingerprint=f"escalation_hotspot:{node}",
                    evidence={
                        "node": node,
                        "count": len(run_ids),
                        "run_ids": [r for r in run_ids if r],
                    },
                )
            )
    return findings


def budget_waste(events: list[dict], config: Tier1Config) -> list[Finding]:
    """Token-budget waste — a single run whose total token spend exceeds the ceiling."""
    per_run: dict[str, int] = defaultdict(int)
    for e in events:
        tokens = _attr(e, "gen_ai.usage.total_tokens")
        if tokens and e.get("run_id"):
            per_run[e["run_id"]] += int(tokens)
    findings = []
    for run_id, total in per_run.items():
        if total > config.budget_waste_tokens:
            findings.append(
                Finding(
                    metric="budget_waste",
                    severity=WORTH_CONSIDERING,
                    title=f"Token-budget waste in run {run_id} ({total:,} tokens)",
                    fingerprint=f"budget_waste:{run_id}",
                    evidence={
                        "run_id": run_id,
                        "total_tokens": total,
                        "ceiling": config.budget_waste_tokens,
                    },
                )
            )
    return findings


def retry_storms(events: list[dict], config: Tier1Config) -> list[Finding]:
    """Retry storms — a run accumulating an abnormal number of retries."""
    per_run: dict[str, int] = defaultdict(int)
    for e in events:
        count = _attr(e, "gen_ai.retry.count")
        if count and e.get("run_id"):
            per_run[e["run_id"]] += int(count)
    findings = []
    for run_id, retries in per_run.items():
        if retries >= config.retry_storm_min:
            findings.append(
                Finding(
                    metric="retry_storm",
                    severity=WORTH_CONSIDERING,
                    title=f"Retry storm in run {run_id} ({retries} retries)",
                    fingerprint=f"retry_storm:{run_id}",
                    evidence={"run_id": run_id, "retries": retries},
                )
            )
    return findings


def oracle_pin_mismatches(events: list[dict], config: Tier1Config) -> list[Finding]:
    """Oracle-pin mismatches — a correctness signal; any occurrence is must-fix."""
    findings = []
    for e in events:
        if _attr(e, "oracle_pin_mismatch") is True:
            node = _node(e)
            run_id = e.get("run_id")
            findings.append(
                Finding(
                    metric="oracle_pin_mismatch",
                    severity=MUST_FIX,
                    title=f"Oracle/pin mismatch at {node}",
                    fingerprint=f"oracle_pin_mismatch:{node}:{run_id}",
                    evidence={"node": node, "run_id": run_id},
                )
            )
    return findings


def divergence_counts(events: list[dict], config: Tier1Config) -> list[Finding]:
    """Divergence counts by decision-type — a recurring diverge-from-recommendation pattern."""
    groups: dict[str, list[str]] = defaultdict(list)
    for e in events:
        if e.get("source") == "divergence":
            groups[str(_attr(e, "decision_type", "unclassified"))].append(e.get("doc_id"))
    findings = []
    for decision_type, doc_ids in groups.items():
        if len(doc_ids) >= config.divergence_min:
            findings.append(
                Finding(
                    metric="divergence_count",
                    severity=WORTH_CONSIDERING,
                    title=f"Recurring divergence on {decision_type} decisions ({len(doc_ids)}×)",
                    fingerprint=f"divergence_count:{decision_type}",
                    evidence={
                        "decision_type": decision_type,
                        "count": len(doc_ids),
                        "doc_ids": [d for d in doc_ids if d],
                    },
                )
            )
    return findings


_METRICS = (
    verifier_failure_clusters,
    escalation_hotspots,
    budget_waste,
    retry_storms,
    oracle_pin_mismatches,
    divergence_counts,
)


def run_tier1(events: list[dict], config: Tier1Config | None = None) -> list[Finding]:
    """Run every deterministic metric over the event log; return all findings.

    An empty log (or a log with no signal for a metric) yields an empty list —
    tier-1 never manufactures a zero-valued finding (design §"Noise control").
    """
    config = config or Tier1Config()
    findings: list[Finding] = []
    for metric in _METRICS:
        findings.extend(metric(events, config))
    return findings


def load_events(engine, run_id: str | None = None, *, schema: str | None = None) -> list[dict]:
    """Load analyzer_events rows as dicts (optionally scoped to one run) for a tier-1 pass."""
    import json

    from sqlalchemy import text

    table = f'"{schema}".analyzer_events' if schema else "analyzer_events"
    sql = f"SELECT event_id, source, type, run_id, doc_id, ts, attributes FROM {table}"
    params: dict[str, Any] = {}
    if run_id is not None:
        sql += " WHERE run_id = :run_id"
        params["run_id"] = run_id
    with engine.connect() as conn:
        rows = conn.execute(text(sql), params).mappings().all()
    events = []
    for r in rows:
        e = dict(r)
        attrs = e.get("attributes")
        if isinstance(attrs, str):  # SQLite stores JSON as text
            e["attributes"] = json.loads(attrs) if attrs else {}
        events.append(e)
    return events
