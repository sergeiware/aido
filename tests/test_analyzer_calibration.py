"""TASK-0 Phase 4 T-4.1 — gold-set calibration gate."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from aido.analyzer import calibration
from aido.analyzer.deterministic import ADVISORY, MUST_FIX


def _label(rubric: str, human_verdict: str, judge_verdict: str) -> dict[str, str]:
    return {
        "rubric": rubric,
        "human_verdict": human_verdict,
        "judge_verdict": judge_verdict,
    }


class TestGoldSetAgreementGate:
    def test_below_bar_caps_tier2_finding_at_advisory(self):
        """When per-rubric agreement on the single-labeler gold set is below the configured bar, the system shall cap that rubric's tier-2 findings at advisory."""
        labels = [
            _label("verifier_failure_cluster", "accept", "accept"),
            _label("verifier_failure_cluster", "reject", "accept"),
            _label("verifier_failure_cluster", "edit", "reject"),
        ]
        config = calibration.CalibrationConfig(agreement_bar=0.7, minimum_label_floor=3)

        decision = calibration.gate_tier2_severity(
            MUST_FIX, labels, "verifier_failure_cluster", config
        )

        assert decision.severity == ADVISORY
        assert decision.assessment.agreement == pytest.approx(1 / 3)
        assert decision.assessment.calibrated is False

    def test_agreement_at_bar_permits_must_fix_and_marks_cadenced_recheck(self):
        """When agreement for a rubric meets the bar, the system shall permit must-fix severity for that rubric and re-check agreement on the configured cadence."""
        labels = [
            _label("retry_storm", "accept", "accept"),
            _label("retry_storm", "reject", "reject"),
            _label("retry_storm", "edit", "reject"),
        ]
        now = datetime(2026, 7, 20, tzinfo=UTC)
        config = calibration.CalibrationConfig(
            agreement_bar=2 / 3,
            cadence=timedelta(days=7),
            minimum_label_floor=3,
        )

        decision = calibration.gate_tier2_severity(
            MUST_FIX,
            labels,
            "retry_storm",
            config,
            last_checked_at=now - timedelta(days=7),
            now=now,
        )

        assert decision.severity == MUST_FIX
        assert decision.assessment.agreement == pytest.approx(2 / 3)
        assert decision.recheck_due is True
        assert decision.next_recheck_at == now + timedelta(days=7)

    def test_fewer_than_minimum_labels_is_uncalibrated(self):
        """If a rubric has fewer than the minimum gold-set labels, then the system shall treat it as un-calibrated (advisory-capped), not as passing."""
        labels = [_label("oracle_pin_mismatch", "accept", "accept")]
        config = calibration.CalibrationConfig(agreement_bar=0.0, minimum_label_floor=2)

        decision = calibration.gate_tier2_severity(MUST_FIX, labels, "oracle_pin_mismatch", config)

        assert decision.severity == ADVISORY
        assert decision.assessment.agreement is None
        assert decision.assessment.label_count == 1
        assert decision.assessment.calibrated is False

    def test_unknown_rubric_is_rejected(self):
        """If a calibration gate receives a rubric outside the tier-1 vocabulary, then the system shall reject it rather than calibrate an invented category."""
        with pytest.raises(ValueError, match="Unknown analyzer rubric"):
            calibration.gate_tier2_severity(
                MUST_FIX,
                [],
                "invented-category",
                calibration.CalibrationConfig(),
            )

    def test_missing_judge_verdict_is_rejected(self):
        """If a gold-set label lacks a judge verdict, then the system shall reject it rather than fabricate agreement."""
        with pytest.raises(ValueError, match="missing judge_verdict"):
            calibration.assess_rubric(
                [{"rubric": "budget_waste", "human_verdict": "accept"}],
                "budget_waste",
                calibration.CalibrationConfig(minimum_label_floor=1),
            )
