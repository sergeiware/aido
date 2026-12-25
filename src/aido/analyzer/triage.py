"""Human-gated analyzer triage and promotion to Beads (TASK-0 Phase 5).

The analyzer can cluster and score evidence, but it cannot decide that work is
closed, edited, superseded, or worthy of a tracker issue.  Only the explicit
``accept`` and ``reject`` paths below perform those human-verdict transitions.
The Beads runner is injectable so this policy remains testable without either a
database or the ``bd`` binary.

Rejected fingerprints use a deliberately simple sticky-rejection bar: a caller
suppresses a re-file until it has counted ``sticky_rejection_occurrences`` new
occurrences after the rejection.  Three is the conservative default: it makes a
single recurrence visible in stored evidence but does not immediately re-open an
issue the operator just rejected.  The count is persistence-owned, so this module
only decides whether a supplied count crosses the configurable bar.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from aido.analyzer.recommendations import (
    SEVERITY_WEIGHTS,
    FindingOccurrence,
    Recommendation,
)
from aido.analyzer.themes import Theme

BdRunner = Callable[[tuple[str, ...], str], str]
HumanVerdict = Literal["accept", "reject", "edit", "defer"]
_HUMAN_ONLY_STATES = frozenset({"accepted", "rejected", "edited", "promoted", "superseded"})


@dataclass(frozen=True)
class TriageConfig:
    """Human-gate policy and severity-to-Beads mappings.

    ``worth_considering`` maps to P1: it is actionable, but still below an
    immediate must-fix P0.  Advisory work maps to P3.  Both mappings are kept in
    config rather than encoded in the promotion path so operating policy can be
    tuned without changing the state machine.
    """

    bd_type_by_severity: Mapping[str, str] = field(
        default_factory=lambda: {
            "must_fix": "bug",
            "worth_considering": "task",
            "advisory": "task",
        }
    )
    bd_priority_by_severity: Mapping[str, str] = field(
        default_factory=lambda: {
            "must_fix": "P0",
            "worth_considering": "P1",
            "advisory": "P3",
        }
    )
    sticky_rejection_occurrences: int = 3
    theme_epic_priority: str = "P2"

    def __post_init__(self) -> None:
        expected = set(SEVERITY_WEIGHTS)
        if set(self.bd_type_by_severity) != expected:
            raise ValueError("bd_type_by_severity must map every analyzer severity")
        if set(self.bd_priority_by_severity) != expected:
            raise ValueError("bd_priority_by_severity must map every analyzer severity")
        if self.sticky_rejection_occurrences < 1:
            raise ValueError("sticky_rejection_occurrences must be at least 1")


@dataclass(frozen=True)
class CalibrationLabel:
    """Persistence-ready subset shaped exactly like an ``analyzer_labels`` row."""

    label_id: str
    rec_id: str
    rubric: str
    human_verdict: HumanVerdict
    actioned: bool
    judge_verdict: str
    ts: datetime


@dataclass(frozen=True)
class TriageResult:
    """The recommendation update and human label for a single explicit verdict."""

    recommendation: Recommendation
    label: CalibrationLabel


@dataclass(frozen=True)
class ThemePromotionResult:
    """Persistence-ready epic mapping and separately promoted child recommendations."""

    theme: Theme
    recommendations: tuple[Recommendation, ...]


def _now() -> datetime:
    return datetime.now(UTC)


def run_bd(command: tuple[str, ...], body: str) -> str:
    """Create one Beads issue and return its ``--silent`` issue id."""
    completed = subprocess.run(
        command,
        input=body,
        text=True,
        capture_output=True,
        check=True,
    )
    issue_id = completed.stdout.strip()
    if not issue_id:
        raise RuntimeError("bd create returned no issue id")
    return issue_id


def _label(
    recommendation: Recommendation,
    verdict: HumanVerdict,
    *,
    now: datetime,
    judge_verdict: str,
    label_id_factory: Callable[[], str] | None,
) -> CalibrationLabel:
    return CalibrationLabel(
        label_id=(label_id_factory or (lambda: str(uuid4())))(),
        rec_id=recommendation.rec_id,
        rubric=recommendation.rubric,
        human_verdict=verdict,
        actioned=False,
        judge_verdict=judge_verdict,
        ts=now,
    )


def _linked_findings(
    recommendation: Recommendation, findings: Iterable[FindingOccurrence]
) -> tuple[FindingOccurrence, ...]:
    return tuple(
        finding for finding in findings if finding.recommendation_id == recommendation.rec_id
    )


def render_evidence_packet(
    recommendation: Recommendation, findings: Iterable[FindingOccurrence]
) -> str:
    """Render the recommendation's linked raw evidence, including reproduce queries."""
    linked = _linked_findings(recommendation, findings)
    evidence = [dict(finding.evidence) for finding in linked]
    reproduce_queries = [
        str(item["reproduce_query"]) for item in evidence if item.get("reproduce_query") is not None
    ]
    lines = [
        f"# Analyzer recommendation: {recommendation.title}",
        "",
        f"- Analyzer recommendation ID: {recommendation.rec_id}",
        f"- Fingerprint: {recommendation.fingerprint_sig}",
        f"- Severity: {recommendation.severity}",
        f"- Confidence: {recommendation.confidence}",
        f"- Occurrences: {recommendation.occurrence_count}",
        "",
        "## Reproduce queries",
    ]
    lines.extend(f"- {query}" for query in reproduce_queries)
    if not reproduce_queries:
        lines.append("- No reproduce query was captured.")
    lines.extend(("", "## Linked findings", json.dumps(evidence, indent=2, sort_keys=True)))
    return "\n".join(lines)


def _bd_command(
    title: str,
    *,
    issue_type: str,
    priority: str,
    external_ref: str,
    parent: str | None = None,
) -> tuple[str, ...]:
    command = (
        "bd",
        "create",
        title,
        "--silent",
        "--type",
        issue_type,
        "--priority",
        priority,
        "--labels",
        "analyzer",
        "--external-ref",
        external_ref,
        "--body-file",
        "-",
    )
    return command if parent is None else (*command, "--parent", parent)


def _child_command(
    recommendation: Recommendation, config: TriageConfig, parent: str | None = None
) -> tuple[str, ...]:
    if recommendation.severity not in config.bd_type_by_severity:
        raise ValueError(f"Unknown analyzer severity: {recommendation.severity}")
    return _bd_command(
        recommendation.title,
        issue_type=config.bd_type_by_severity[recommendation.severity],
        priority=config.bd_priority_by_severity[recommendation.severity],
        external_ref=recommendation.rec_id,
        parent=parent,
    )


def set_state_without_human_verdict(
    recommendation: Recommendation,
    state: str,
    *,
    now: datetime | None = None,
) -> Recommendation:
    """Refuse non-human code paths that attempt a protected lifecycle state."""
    if state in _HUMAN_ONLY_STATES:
        raise ValueError("a human verdict is required for this analyzer triage state")
    if state not in {"new", "archived_noise"}:
        raise ValueError(f"Unknown analyzer triage state: {state}")
    return replace(recommendation, triage_state=state, updated_at=now or _now())


def should_suppress_refile(
    rejected_recommendation: Recommendation,
    occurrences_since_rejection: int,
    config: TriageConfig | None = None,
) -> bool:
    """Return whether this fingerprint remains sticky-rejected for a new occurrence."""
    if occurrences_since_rejection < 0:
        raise ValueError("occurrences_since_rejection must not be negative")
    config = config or TriageConfig()
    return (
        rejected_recommendation.triage_state == "rejected"
        and occurrences_since_rejection < config.sticky_rejection_occurrences
    )


def accept_recommendation(
    recommendation: Recommendation,
    findings: Iterable[FindingOccurrence],
    *,
    bd_runner: BdRunner = run_bd,
    config: TriageConfig | None = None,
    now: datetime | None = None,
    judge_verdict: str = "defer",
    label_id_factory: Callable[[], str] | None = None,
    parent_bd_ref: str | None = None,
) -> TriageResult:
    """Apply a human acceptance and promote its evidence to Beads.

    A themed recommendation (``theme_id`` set) defers the actual ``bd create``
    to :func:`promote_theme`, which must create the epic before any child can
    be parented under it -- this call instead lands it in ``accepted`` state,
    the state ``promote_theme`` looks for. Pass ``parent_bd_ref`` to promote
    immediately under an epic that already exists.
    """
    if recommendation.triage_state not in {"new", "triage", "edited"}:
        raise ValueError("only a triageable recommendation may be accepted")
    config = config or TriageConfig()
    timestamp = now or _now()
    if recommendation.theme_id is not None and parent_bd_ref is None:
        accepted = replace(recommendation, triage_state="accepted", updated_at=timestamp)
        return TriageResult(
            recommendation=accepted,
            label=_label(
                accepted,
                "accept",
                now=timestamp,
                judge_verdict=judge_verdict,
                label_id_factory=label_id_factory,
            ),
        )
    bd_ref = bd_runner(
        _child_command(recommendation, config, parent=parent_bd_ref),
        render_evidence_packet(recommendation, findings),
    )
    if not bd_ref:
        raise ValueError("bd runner returned no issue id")
    accepted = replace(
        recommendation,
        triage_state="promoted",
        bd_ref=bd_ref,
        updated_at=timestamp,
    )
    return TriageResult(
        recommendation=accepted,
        label=_label(
            accepted,
            "accept",
            now=timestamp,
            judge_verdict=judge_verdict,
            label_id_factory=label_id_factory,
        ),
    )


def reject_recommendation(
    recommendation: Recommendation,
    *,
    now: datetime | None = None,
    judge_verdict: str = "defer",
    label_id_factory: Callable[[], str] | None = None,
) -> TriageResult:
    """Apply a human rejection and emit its calibration label without calling Beads."""
    if recommendation.triage_state not in {"new", "triage", "edited"}:
        raise ValueError("only a triageable recommendation may be rejected")
    timestamp = now or _now()
    rejected = replace(recommendation, triage_state="rejected", updated_at=timestamp)
    return TriageResult(
        recommendation=rejected,
        label=_label(
            rejected,
            "reject",
            now=timestamp,
            judge_verdict=judge_verdict,
            label_id_factory=label_id_factory,
        ),
    )


def promote_theme(
    theme: Theme,
    recommendations: Iterable[Recommendation],
    findings: Iterable[FindingOccurrence],
    *,
    bd_runner: BdRunner = run_bd,
    config: TriageConfig | None = None,
    now: datetime | None = None,
    human_confirmed: bool = False,
) -> ThemePromotionResult:
    """Create one Beads epic and promote accepted themed leaves as its children."""
    if theme.origin == "auto_suggested" and not human_confirmed:
        raise ValueError("an auto-suggested theme requires human confirmation")
    config = config or TriageConfig()
    timestamp = now or _now()
    items = list(recommendations)
    if len({recommendation.rec_id for recommendation in items}) != len(items):
        raise ValueError("theme promotion may not merge duplicate recommendation identities")
    if any(recommendation.theme_id != theme.theme_id for recommendation in items):
        raise ValueError("theme promotion may only include recommendations adjacent to that theme")
    accepted = [
        recommendation for recommendation in items if recommendation.triage_state == "accepted"
    ]
    if not accepted:
        raise ValueError("theme promotion requires at least one accepted recommendation")
    epic = theme
    if epic.bd_epic_ref is None:
        epic = replace(
            epic,
            bd_epic_ref=bd_runner(
                _bd_command(
                    theme.title,
                    issue_type="epic",
                    priority=config.theme_epic_priority,
                    external_ref=theme.theme_id,
                ),
                f"# Analyzer theme: {theme.title}\n\n{theme.description}",
            ),
        )
    if not epic.bd_epic_ref:
        raise ValueError("bd runner returned no epic id")
    accepted_by_id = {recommendation.rec_id: recommendation for recommendation in accepted}
    updated: list[Recommendation] = []
    for recommendation in items:
        if recommendation.rec_id not in accepted_by_id:
            updated.append(recommendation)
            continue
        bd_ref = bd_runner(
            _child_command(recommendation, config, parent=epic.bd_epic_ref),
            render_evidence_packet(recommendation, findings),
        )
        if not bd_ref:
            raise ValueError("bd runner returned no issue id")
        updated.append(
            replace(
                recommendation,
                triage_state="promoted",
                bd_ref=bd_ref,
                updated_at=timestamp,
            )
        )
    return ThemePromotionResult(theme=epic, recommendations=tuple(updated))
