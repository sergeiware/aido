"""Calibration gate for tier-2 findings (TASK-0 Phase 4).

Open-scope tier-2 analysis is deliberately a hypothesis generator: without proof
that its verdicts agree with the operator's longitudinal triage labels, it must not
gain must-fix authority. This module measures exact judge-versus-human agreement
per existing tier-1 rubric and caps an uncalibrated rubric at advisory.

Storage-agnostic: the gate operates only on label mappings shaped like
``analyzer_labels`` rows. Callers load those rows through their own substrate path;
this keeps agreement calculation testable on a synthetic gold set and independent
of a live database. The caller persists the returned cadence timestamps alongside
its own sweep state.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from aido.analyzer.deterministic import ADVISORY
from aido.analyzer.shadow import RUBRICS


@dataclass(frozen=True)
class CalibrationConfig:
    """Thresholds for tier-2 authority (config over hardcoded values)."""

    agreement_bar: float = 0.6
    cadence: timedelta = timedelta(days=7)
    minimum_label_floor: int = 10

    def __post_init__(self) -> None:
        if not 0.0 <= self.agreement_bar <= 1.0:
            raise ValueError("agreement_bar must be between 0 and 1")
        if self.cadence <= timedelta():
            raise ValueError("cadence must be positive")
        if self.minimum_label_floor < 1:
            raise ValueError("minimum_label_floor must be at least 1")


@dataclass(frozen=True)
class RubricAssessment:
    """Measured agreement and calibration state for one established rubric."""

    rubric: str
    label_count: int
    agreement: float | None
    calibrated: bool


@dataclass(frozen=True)
class CalibrationDecision:
    """The effective severity and the cadence information a caller must persist."""

    severity: str
    assessment: RubricAssessment
    recheck_due: bool
    next_recheck_at: datetime


def _validate_rubric(rubric: str) -> None:
    if rubric not in RUBRICS:
        raise ValueError(f"Unknown analyzer rubric: {rubric}")


def assess_rubric(
    labels: Iterable[Mapping[str, Any]], rubric: str, config: CalibrationConfig
) -> RubricAssessment:
    """Measure exact verdict agreement for one rubric's longitudinal gold set.

    A rubric below ``minimum_label_floor`` is deliberately uncalibrated even if all
    available labels agree: single-labeler data needs an accumulated sample before
    it can grant tier-2 authority.
    """
    _validate_rubric(rubric)
    rubric_labels = [label for label in labels if label.get("rubric") == rubric]
    for label in rubric_labels:
        if label.get("human_verdict") is None:
            raise ValueError("gold-set label missing human_verdict")
        if label.get("judge_verdict") is None:
            raise ValueError("gold-set label missing judge_verdict")

    label_count = len(rubric_labels)
    if label_count < config.minimum_label_floor:
        return RubricAssessment(rubric, label_count, None, False)

    matches = sum(label["human_verdict"] == label["judge_verdict"] for label in rubric_labels)
    agreement = matches / label_count
    return RubricAssessment(rubric, label_count, agreement, agreement >= config.agreement_bar)


def gate_tier2_severity(
    requested_severity: str,
    labels: Iterable[Mapping[str, Any]],
    rubric: str,
    config: CalibrationConfig,
    *,
    last_checked_at: datetime | None = None,
    now: datetime | None = None,
) -> CalibrationDecision:
    """Apply the per-rubric advisory cap and report the next cadence re-check.

    The agreement is evaluated against the supplied current gold set on every call;
    ``recheck_due`` tells a scheduling caller when it must refresh its persisted
    calibration state even when no new tier-2 finding is being gated.
    """
    assessment = assess_rubric(labels, rubric, config)
    checked_at = now or datetime.now(UTC)
    recheck_due = last_checked_at is None or checked_at - last_checked_at >= config.cadence
    next_recheck_at = checked_at + config.cadence
    return CalibrationDecision(
        severity=requested_severity if assessment.calibrated else ADVISORY,
        assessment=assessment,
        recheck_due=recheck_due,
        next_recheck_at=next_recheck_at,
    )
