"""Shadow-mode characterization for the tier-2 analyzer (TASK-0 Phase 0).

Tier 2 deliberately treats its open-ended output as hypotheses because it is prone
to over-critique. Before a later phase can expose any such output to triage, this
module runs the same evidence self-check in memory and records the result only.
That preserves unverifiable hypotheses for measurement while ensuring nothing here
creates a ``Finding``, recommendation, triage entry, or database write.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from aido.analyzer.generative import Analyst, Candidate, is_rederivable
from aido.families import Family

# Tier 1's existing finding-category vocabulary is the calibration vocabulary for
# Phase 0; a shadow sweep must select one of these rather than create a new rubric.
RUBRICS = frozenset(
    {
        "verifier_failure_cluster",
        "escalation_hotspot",
        "budget_waste",
        "retry_storm",
        "oracle_pin_mismatch",
        "divergence_count",
    }
)


@dataclass(frozen=True)
class ShadowLogRecord:
    """One tier-2 hypothesis retained for measurement, never a filed finding."""

    rubric: str
    description: str
    tier2_confidence: float
    fingerprint: str
    evidence_event_ids: tuple[str, ...]
    evidence_run_ids: tuple[str, ...]
    verifiable: bool


@dataclass(frozen=True)
class FalseAlarmRate:
    """Per-rubric measurement consumed later to tune confidence and sweep caps."""

    rubric: str
    status: str
    false_alarm_count: int
    false_alarm_denominator: int
    false_alarm_rate: float | None


def _record(candidate: Candidate, rubric: str, events: list[dict]) -> ShadowLogRecord:
    """Copy a candidate into the shadow-only shape after the shared self-check."""
    return ShadowLogRecord(
        rubric=rubric,
        description=candidate.description,
        tier2_confidence=candidate.stated_confidence,
        fingerprint=candidate.fingerprint or f"generative:{candidate.description[:60]}",
        evidence_event_ids=candidate.evidence_event_ids,
        evidence_run_ids=candidate.evidence_run_ids,
        verifiable=is_rederivable(candidate, events),
    )


def run_shadow(events: list[dict], analyst: Analyst, *, rubric: str) -> list[ShadowLogRecord]:
    """Run tier 2 in measure-only mode and return shadow-log records.

    The same :func:`generative.is_rederivable` Verification-Matrix check used by
    tier 2 marks unsupported hypotheses unverifiable instead of dropping them.
    They remain measurable audit records, but are excluded from the denominator by
    :func:`false_alarm_report`.
    """
    if rubric not in RUBRICS:
        message = f"Unknown analyzer rubric: {rubric}"
        raise ValueError(message)
    return [_record(candidate, rubric, events) for candidate in analyst(events)]


def run_shadow_comparison(
    events: list[dict], analysts: Mapping[Family, Analyst], *, rubric: str
) -> dict[Family, list[ShadowLogRecord]]:
    """Record multiple family verdicts over one trace without filing any finding."""
    return {
        family: run_shadow(events, analyst, rubric=rubric) for family, analyst in analysts.items()
    }


def false_alarm_report(
    hand_labeled_samples: Iterable[tuple[ShadowLogRecord, bool]], *, rubrics: Iterable[str]
) -> dict[str, FalseAlarmRate]:
    """Measure false-alarm rates from ``(shadow_record, is_false_alarm)`` labels.

    Unverifiable records do not enter a false-alarm denominator, even if a fixture
    includes a label for one. A rubric with no eligible human labels is explicitly
    reported as ``insufficient labels`` rather than receiving an invented rate.
    """
    requested_rubrics = tuple(rubrics)
    unknown_rubrics = set(requested_rubrics) - RUBRICS
    if unknown_rubrics:
        unknown = ", ".join(sorted(unknown_rubrics))
        raise ValueError(f"Unknown analyzer rubric(s): {unknown}")

    counts = {rubric: [0, 0] for rubric in requested_rubrics}
    for record, is_false_alarm in hand_labeled_samples:
        if record.rubric in counts and record.verifiable:
            counts[record.rubric][1] += 1
            counts[record.rubric][0] += int(is_false_alarm)

    report: dict[str, FalseAlarmRate] = {}
    for rubric, (false_alarm_count, denominator) in counts.items():
        if denominator == 0:
            report[rubric] = FalseAlarmRate(
                rubric=rubric,
                status="insufficient labels",
                false_alarm_count=0,
                false_alarm_denominator=0,
                false_alarm_rate=None,
            )
            continue
        report[rubric] = FalseAlarmRate(
            rubric=rubric,
            status="measured",
            false_alarm_count=false_alarm_count,
            false_alarm_denominator=denominator,
            false_alarm_rate=false_alarm_count / denominator,
        )
    return report
