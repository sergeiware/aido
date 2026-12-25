"""Recommendation clustering, scoring, and noise control (TASK-0 Phase 5).

Recommendations are an analyzer-owned human-review queue, not Beads issues.  Raw
findings stay immutable evidence records; clustering returns a copy with only its
``recommendation_id`` re-pointed, so an incorrect exact-fingerprint grouping can
always be reversed.  This module deliberately has no database or Beads client:
callers persist the returned values and the later triage layer decides whether a
human acceptance is promoted.

Recurrence is evidence, but not an independent severity axis.  Each additional
occurrence moves rolled-up confidence a configurable fraction of the remaining
distance to 1.0: ``C_next = C_current + gain * (1 - C_current)``.  The function
is monotonic, bounded, and makes repeat evidence useful without allowing it to
change the recommendation's severity.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any, Literal, TypeAlias
from uuid import uuid4

from aido.analyzer.deterministic import ADVISORY, MUST_FIX, WORTH_CONSIDERING

TriageState: TypeAlias = Literal[
    "new",
    "triage",
    "accepted",
    "rejected",
    "edited",
    "promoted",
    "archived_noise",
    "superseded",
]

_TRIAGE_STATES = frozenset(
    {
        "new",
        "triage",
        "accepted",
        "rejected",
        "edited",
        "promoted",
        "archived_noise",
        "superseded",
    }
)

# Scores order the queue only; severity and confidence remain independently visible.
SEVERITY_WEIGHTS: Mapping[str, float] = {
    MUST_FIX: 1.0,
    WORTH_CONSIDERING: 0.6,
    ADVISORY: 0.3,
}


@dataclass(frozen=True)
class RecommendationConfig:
    """Tunable queue controls, kept separate from persisted recommendation rows."""

    promote_threshold: float = 0.7
    per_sweep_promote_cap: int = 5
    recurrence_gain: float = 0.2

    def __post_init__(self) -> None:
        if not 0.0 <= self.promote_threshold <= 1.0:
            raise ValueError("promote_threshold must be between 0 and 1")
        if self.per_sweep_promote_cap < 1:
            raise ValueError("per_sweep_promote_cap must be at least 1")
        if not 0.0 < self.recurrence_gain <= 1.0:
            raise ValueError("recurrence_gain must be greater than 0 and at most 1")


@dataclass(frozen=True)
class FindingOccurrence:
    """A raw ``analyzer_findings`` row.  Its non-FK fields are immutable evidence."""

    finding_id: str
    sweep_id: str
    run_id: str | None
    doc_id: str | None
    tier: Literal["deterministic", "generative"]
    raw_severity: str
    raw_confidence: float
    fingerprint: str
    evidence: Mapping[str, object]
    recommendation_id: str | None
    created_at: datetime


@dataclass(frozen=True)
class Recommendation:
    """A plain-data representation of one ``analyzer_recommendations`` row."""

    rec_id: str
    recommendation_type: str
    title: str
    severity: str
    confidence: float
    priority_score: float | None
    fingerprint_sig: str
    occurrence_count: int
    corroborated: bool
    rubric: str
    triage_state: TriageState
    bd_ref: str | None
    theme_id: str | None
    parent_id: str | None
    first_seen: datetime
    last_seen: datetime
    updated_at: datetime


@dataclass(frozen=True)
class ClusterResult:
    """The new association and its created or updated recommendation cluster."""

    finding: FindingOccurrence
    recommendation: Recommendation
    created: bool


@dataclass(frozen=True)
class NoiseControlEvent:
    """A persistence-ready audit record for an item held out of this sweep's queue."""

    rec_id: str
    reason: Literal["below_threshold", "over_promote_cap"]


@dataclass(frozen=True)
class NoiseControlResult:
    """The complete, non-destructive result of applying a sweep's noise gate."""

    recommendations: tuple[Recommendation, ...]
    promotable: tuple[Recommendation, ...]
    withheld: tuple[Recommendation, ...]
    overflow: tuple[NoiseControlEvent, ...]
    status: Literal["recommendations_available", "no_improvement_found"]
    no_improvement_found: bool


def _now() -> datetime:
    return datetime.now(UTC)


def _validate_confidence(confidence: float) -> None:
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be between 0 and 1")


def _validate_severity(severity: str) -> None:
    if severity not in SEVERITY_WEIGHTS:
        raise ValueError(f"Unknown analyzer severity: {severity}")


def _as_recommendation(value: Recommendation | Mapping[str, Any]) -> Recommendation:
    """Accept rows loaded as mappings as well as the in-memory dataclass shape."""
    if isinstance(value, Recommendation):
        return value
    return Recommendation(**value)


def _highest_severity(first: str, second: str) -> str:
    _validate_severity(first)
    _validate_severity(second)
    return max((first, second), key=SEVERITY_WEIGHTS.__getitem__)


def roll_up_confidence(
    confidence: float,
    additional_occurrences: int,
    config: RecommendationConfig | None = None,
) -> float:
    """Increase confidence for each additional linked occurrence without exceeding 1.0."""
    _validate_confidence(confidence)
    if additional_occurrences < 0:
        raise ValueError("additional_occurrences must not be negative")
    config = config or RecommendationConfig()
    remaining = 1.0 - confidence
    return 1.0 - remaining * (1.0 - config.recurrence_gain) ** additional_occurrences


def score_recommendation(recommendation: Recommendation | Mapping[str, Any]) -> Recommendation:
    """Derive queue priority while keeping severity and confidence as distinct fields."""
    recommendation = _as_recommendation(recommendation)
    _validate_severity(recommendation.severity)
    _validate_confidence(recommendation.confidence)
    if recommendation.occurrence_count < 0:
        raise ValueError("occurrence_count must not be negative")
    if recommendation.occurrence_count == 0:
        return replace(recommendation, priority_score=None)
    return replace(
        recommendation,
        priority_score=SEVERITY_WEIGHTS[recommendation.severity] * recommendation.confidence,
    )


def queue_recommendations(
    recommendations: Iterable[Recommendation | Mapping[str, Any]],
) -> list[Recommendation]:
    """Return score-ordered, non-phantom recommendations still visible to triage."""
    scored = (score_recommendation(recommendation) for recommendation in recommendations)
    return sorted(
        (
            recommendation
            for recommendation in scored
            if recommendation.priority_score is not None
            and recommendation.triage_state != "archived_noise"
        ),
        key=lambda recommendation: recommendation.priority_score or 0.0,
        reverse=True,
    )


def assert_raw_occurrences_immutable(
    original: Iterable[FindingOccurrence], proposed: Iterable[FindingOccurrence]
) -> None:
    """Refuse any clustering result that deletes or alters raw occurrence evidence.

    A changed ``recommendation_id`` is the sole permitted difference: it is the
    reversible association, not a mutation of the raw finding itself.
    """
    original_list = list(original)
    proposed_list = list(proposed)
    originals = {finding.finding_id: finding for finding in original_list}
    candidates = {finding.finding_id: finding for finding in proposed_list}
    if (
        len(originals) != len(original_list)
        or len(candidates) != len(proposed_list)
        or len(originals) != len(candidates)
        or originals.keys() != candidates.keys()
    ):
        raise ValueError("clustering may not delete or create a raw finding")
    for finding_id, original_finding in originals.items():
        candidate = candidates[finding_id]
        if (
            replace(candidate, recommendation_id=original_finding.recommendation_id)
            != original_finding
        ):
            raise ValueError("clustering may not overwrite a raw finding")


def recluster_findings(
    findings: Iterable[FindingOccurrence], assignments: Mapping[str, str | None]
) -> list[FindingOccurrence]:
    """Re-point selected finding FKs without merging, deleting, or rewriting evidence."""
    original = list(findings)
    ids = {finding.finding_id for finding in original}
    unknown = set(assignments) - ids
    if unknown:
        raise ValueError(
            f"clustering assignment references unknown raw finding: {sorted(unknown)!r}"
        )
    updated = [
        replace(
            finding,
            recommendation_id=assignments.get(finding.finding_id, finding.recommendation_id),
        )
        for finding in original
    ]
    assert_raw_occurrences_immutable(original, updated)
    return updated


def cluster_finding(
    finding: FindingOccurrence,
    recommendations: Iterable[Recommendation | Mapping[str, Any]],
    *,
    title: str | None = None,
    rubric: str = "unclassified",
    recommendation_type: str = "enhancement",
    config: RecommendationConfig | None = None,
    now: datetime | None = None,
    rec_id_factory: Callable[[], str] | None = None,
) -> ClusterResult:
    """Exact-deduplicate one unclustered finding into a new or existing recommendation."""
    if finding.recommendation_id is not None:
        raise ValueError("clustering may not overwrite a raw finding association")
    _validate_severity(finding.raw_severity)
    _validate_confidence(finding.raw_confidence)
    matches = [
        recommendation
        for recommendation in map(_as_recommendation, recommendations)
        if recommendation.fingerprint_sig == finding.fingerprint
    ]
    if len(matches) > 1:
        raise ValueError("multiple recommendations share a fingerprint signature")

    timestamp = now or _now()
    if matches:
        recommendation = matches[0]
        updated = score_recommendation(
            replace(
                recommendation,
                severity=_highest_severity(recommendation.severity, finding.raw_severity),
                confidence=roll_up_confidence(recommendation.confidence, 1, config),
                occurrence_count=recommendation.occurrence_count + 1,
                corroborated=recommendation.corroborated or finding.tier == "deterministic",
                last_seen=timestamp,
                updated_at=timestamp,
            )
        )
        return ClusterResult(replace(finding, recommendation_id=updated.rec_id), updated, False)

    rec_id = (rec_id_factory or (lambda: str(uuid4())))()
    created = Recommendation(
        rec_id=rec_id,
        recommendation_type=recommendation_type,
        title=title or finding.fingerprint,
        severity=finding.raw_severity,
        confidence=finding.raw_confidence,
        priority_score=None,
        fingerprint_sig=finding.fingerprint,
        occurrence_count=1,
        corroborated=finding.tier == "deterministic",
        rubric=rubric,
        triage_state="new",
        bd_ref=None,
        theme_id=None,
        parent_id=None,
        first_seen=timestamp,
        last_seen=timestamp,
        updated_at=timestamp,
    )
    return ClusterResult(
        replace(finding, recommendation_id=rec_id), score_recommendation(created), True
    )


def set_automated_triage_state(
    recommendation: Recommendation | Mapping[str, Any], state: str, *, now: datetime | None = None
) -> Recommendation:
    """Apply the only lifecycle states this automated layer may set.

    Human verdict states intentionally belong to the follow-up triage layer.  In
    particular, ``false_positive`` is not a lifecycle state and must never be an
    automated verdict.
    """
    recommendation = _as_recommendation(recommendation)
    if state == "false_positive":
        raise ValueError("false positive is only ever a human verdict")
    if state not in _TRIAGE_STATES:
        raise ValueError(f"Unknown analyzer triage state: {state}")
    if state not in {"new", "archived_noise"}:
        raise ValueError("automated triage may only set new or archived_noise")
    return replace(recommendation, triage_state=state, updated_at=now or _now())


def is_promotable(
    recommendation: Recommendation | Mapping[str, Any], config: RecommendationConfig
) -> bool:
    """Return whether one recommendation clears this layer's threshold and state gate."""
    recommendation = _as_recommendation(recommendation)
    _validate_confidence(recommendation.confidence)
    return (
        recommendation.occurrence_count > 0
        and recommendation.confidence >= config.promote_threshold
        and recommendation.triage_state == "new"
    )


def apply_noise_control(
    recommendations: Iterable[Recommendation | Mapping[str, Any]],
    config: RecommendationConfig | None = None,
    *,
    now: datetime | None = None,
) -> NoiseControlResult:
    """Apply threshold and cap without deleting a recommendation or filing Beads work.

    ``promotable`` means eligible for the later human triage layer, not that this
    function has promoted anything to Beads.  Overflow and below-threshold records
    are returned in full and marked ``archived_noise`` for persistence.
    """
    config = config or RecommendationConfig()
    timestamp = now or _now()
    scored = [score_recommendation(recommendation) for recommendation in recommendations]
    eligible = sorted(
        (recommendation for recommendation in scored if is_promotable(recommendation, config)),
        key=lambda recommendation: recommendation.priority_score or 0.0,
        reverse=True,
    )
    selected_ids = {
        recommendation.rec_id for recommendation in eligible[: config.per_sweep_promote_cap]
    }
    overflow_ids = {
        recommendation.rec_id for recommendation in eligible[config.per_sweep_promote_cap :]
    }

    updated: list[Recommendation] = []
    withheld: list[Recommendation] = []
    overflow: list[NoiseControlEvent] = []
    for recommendation in scored:
        if recommendation.rec_id in overflow_ids:
            held = set_automated_triage_state(recommendation, "archived_noise", now=timestamp)
            updated.append(held)
            withheld.append(held)
            overflow.append(NoiseControlEvent(held.rec_id, "over_promote_cap"))
        elif recommendation.rec_id in selected_ids:
            updated.append(recommendation)
        elif (
            recommendation.occurrence_count > 0
            and recommendation.confidence < config.promote_threshold
        ):
            held = set_automated_triage_state(recommendation, "archived_noise", now=timestamp)
            updated.append(held)
            withheld.append(held)
        else:
            updated.append(recommendation)

    promotable = tuple(
        recommendation for recommendation in updated if recommendation.rec_id in selected_ids
    )
    no_improvement_found = not promotable
    return NoiseControlResult(
        recommendations=tuple(updated),
        promotable=promotable,
        withheld=tuple(withheld),
        overflow=tuple(overflow),
        status="no_improvement_found" if no_improvement_found else "recommendations_available",
        no_improvement_found=no_improvement_found,
    )
