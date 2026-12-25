"""TASK-0 Phase 0 — tier-2 shadow-mode characterization."""

from __future__ import annotations

import pytest

from aido.analyzer import generative as gen
from aido.analyzer import shadow


def _events(*run_ids: str) -> list[dict]:
    return [
        {"event_id": f"e{index}", "source": "runtrace", "type": "node", "run_id": run_id}
        for index, run_id in enumerate(run_ids)
    ]


def _candidate(
    description: str,
    *,
    confidence: float = 0.9,
    event_ids: tuple[str, ...] = (),
    run_ids: tuple[str, ...] = (),
) -> gen.Candidate:
    return gen.Candidate(
        description=description,
        stated_severity="must_fix",
        stated_confidence=confidence,
        evidence_event_ids=event_ids,
        evidence_run_ids=run_ids,
        fingerprint="test-fingerprint",
    )


class TestShadowFilesNothing:
    def test_completed_run_records_would_be_finding_without_triage_entry(self):
        """When the shadow runner processes a completed run, the system shall record each would-be finding with its tier-2 confidence and file zero triage entries."""
        records = shadow.run_shadow(
            _events("run-1"),
            lambda events: [_candidate("Verifier issue", confidence=0.72, run_ids=("run-1",))],
            rubric="verifier_failure_cluster",
        )

        assert len(records) == 1
        assert records[0].description == "Verifier issue"
        assert records[0].tier2_confidence == 0.72
        assert records[0].rubric == "verifier_failure_cluster"
        assert records[0].verifiable is True
        assert not hasattr(records[0], "triage_entry")

    def test_unknown_rubric_is_rejected(self):
        """If a shadow run requests an unknown rubric, then the system shall reject it rather than record a category outside the tier-1 vocabulary."""
        with pytest.raises(ValueError, match="Unknown analyzer rubric"):
            shadow.run_shadow(
                _events("run-1"),
                lambda events: [],
                rubric="invented-category",
            )

    def test_unverifiable_finding_is_logged_and_excluded_from_denominator(self):
        """If a would-be finding lacks a re-derivable evidence trace, then the system shall mark it unverifiable in the shadow log and exclude it from the false-alarm denominator."""
        records = shadow.run_shadow(
            _events("run-1"),
            lambda events: [_candidate("Unsupported issue", run_ids=("missing-run",))],
            rubric="retry_storm",
        )
        report = shadow.false_alarm_report([(records[0], True)], rubrics=("retry_storm",))

        assert records[0].verifiable is False
        assert report["retry_storm"].false_alarm_denominator == 0
        assert report["retry_storm"].status == "insufficient labels"


class TestFalseAlarmReport:
    def test_shadow_batch_emits_false_alarm_rate_per_rubric(self):
        """When a shadow batch completes, the system shall emit a false-alarm-rate report per rubric."""
        verifier_record = shadow.run_shadow(
            _events("run-1"),
            lambda events: [_candidate("Verifier issue", run_ids=("run-1",))],
            rubric="verifier_failure_cluster",
        )[0]
        escalation_record = shadow.run_shadow(
            _events("run-2"),
            lambda events: [_candidate("Escalation issue", run_ids=("run-2",))],
            rubric="escalation_hotspot",
        )[0]

        report = shadow.false_alarm_report(
            [(verifier_record, False), (escalation_record, True)],
            rubrics=("verifier_failure_cluster", "escalation_hotspot"),
        )

        assert report["verifier_failure_cluster"].false_alarm_rate == 0.0
        assert report["escalation_hotspot"].false_alarm_rate == 1.0
        assert report["escalation_hotspot"].false_alarm_denominator == 1

    def test_empty_rubric_labels_are_insufficient(self):
        """If a rubric's hand-labeled sample is empty, then the system shall report \"insufficient labels\" for that rubric rather than divide by zero or fabricate a rate."""
        report = shadow.false_alarm_report([], rubrics=("oracle_pin_mismatch",))

        result = report["oracle_pin_mismatch"]
        assert result.status == "insufficient labels"
        assert result.false_alarm_rate is None
        assert result.false_alarm_denominator == 0

    def test_unknown_report_rubric_is_rejected(self):
        """If a false-alarm report requests an unknown rubric, then the system shall reject it rather than fabricate a category report."""
        with pytest.raises(ValueError, match="Unknown analyzer rubric"):
            shadow.false_alarm_report([], rubrics=("invented-category",))
