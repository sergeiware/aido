"""TASK-0 Phase 7 — periodic, guarded score tuning."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime

import pytest

from aido.analyzer.calibration import CalibrationConfig
from aido.analyzer.deterministic import ADVISORY, MUST_FIX
from aido.analyzer.recommendations import Recommendation, score_recommendation
from aido.analyzer.tuning import MustFixAuthorityError, TuningConfig, run_tuning_pass

NOW = datetime(2026, 7, 28, tzinfo=UTC)
RUBRIC = "retry_storm"


def _recommendation(rec_id: str, confidence: float, *, severity: str = ADVISORY) -> Recommendation:
    return score_recommendation(
        Recommendation(
            rec_id=rec_id,
            recommendation_type="enhancement",
            title=rec_id,
            severity=severity,
            confidence=confidence,
            priority_score=None,
            fingerprint_sig=rec_id,
            occurrence_count=1,
            corroborated=severity == MUST_FIX,
            rubric=RUBRIC,
            triage_state="new",
            bd_ref=None,
            theme_id=None,
            parent_id=None,
            first_seen=NOW,
            last_seen=NOW,
            updated_at=NOW,
        )
    )


def _label(rec_id: str, confidence: float, verdict: str, *, actioned: bool = False) -> dict:
    return {
        "label_id": f"label-{rec_id}",
        "rec_id": rec_id,
        "rubric": RUBRIC,
        "human_verdict": verdict,
        "actioned": actioned,
        "judge_verdict": verdict,
        "original_confidence": confidence,
    }


def _config(**kwargs) -> TuningConfig:
    return TuningConfig(
        calibration=CalibrationConfig(minimum_label_floor=4),
        proxy_gold_drift_threshold=0.1,
        **kwargs,
    )


def _synthetic_corpus(prefix: str) -> tuple[list[dict], list[Recommendation]]:
    labels = [
        _label(f"{prefix}-accept-{number}", 0.65, "accept", actioned=True) for number in range(2)
    ]
    labels.extend(_label(f"{prefix}-reject-{number}", 0.35, "reject") for number in range(2))
    recommendations = [
        _recommendation(label["rec_id"], label["original_confidence"]) for label in labels
    ]
    return labels, recommendations


class TestPeriodicTuning:
    def test_tunes_synthetic_batch_with_platt_and_training_free_guidance(self):
        """A sufficient synthetic corpus shall yield Platt-adjusted queue scores and selected corrections."""
        training, training_recommendations = _synthetic_corpus("train")
        gold, gold_recommendations = _synthetic_corpus("gold")

        result = run_tuning_pass(
            training, gold, training_recommendations + gold_recommendations, _config()
        )

        rubric = result.rubrics[0]
        assert result.status == "completed"
        assert rubric.status == "tuned"
        assert rubric.recalibration_method == "platt"
        assert rubric.platt_parameters is not None
        assert rubric.prompt_rubric_guidance is not None
        assert {exemplar.human_verdict for exemplar in rubric.exemplars} == {"accept", "reject"}
        adjusted = {
            recommendation.rec_id: recommendation for recommendation in result.recommendations
        }
        assert adjusted["gold-accept-0"].confidence > 0.65
        assert adjusted["gold-reject-0"].confidence < 0.35
        assert adjusted["gold-accept-0"].priority_score == pytest.approx(
            0.3 * adjusted["gold-accept-0"].confidence
        )

    def test_below_label_floor_is_an_observable_skip(self):
        """A rubric below the shared calibration floor shall not fit a handful of labels."""
        labels, recommendations = _synthetic_corpus("small")

        result = run_tuning_pass(labels[:3], labels[:3], recommendations, _config())

        assert result.status == "skipped"
        assert result.recommendations == ()
        assert result.rubrics[0].status == "skipped_label_floor"
        assert result.rubrics[0].gold_label_count == 3
        assert result.rubrics[0].recalibration_method is None

    def test_halts_when_proxy_improves_but_held_out_gold_degrades(self):
        """A proxy/gold divergence shall return a halt instead of applying any score adjustment."""
        training, training_recommendations = _synthetic_corpus("train")
        gold = [
            _label("gold-reject-high", 0.65, "reject"),
            _label("gold-reject-high-2", 0.65, "reject"),
            _label("gold-accept-low", 0.35, "accept", actioned=True),
            _label("gold-accept-low-2", 0.35, "accept", actioned=True),
        ]
        gold_recommendations = [
            _recommendation(label["rec_id"], label["original_confidence"]) for label in gold
        ]

        result = run_tuning_pass(
            training, gold, training_recommendations + gold_recommendations, _config()
        )

        assert result.status == "halted"
        assert result.recommendations == ()
        assert result.rubrics[0].status == "drift_detected"
        assert result.rubrics[0].proxy_improvement > 0
        assert result.rubrics[0].gold_improvement < 0

    def test_uncorroborated_rubric_cannot_receive_must_fix_authority(self):
        """Tuning shall refuse a must-fix recommendation without tier-1 corroboration."""
        training, _ = _synthetic_corpus("train")
        gold, _ = _synthetic_corpus("gold")
        uncorroborated = _recommendation("unsafe", 0.65, severity=MUST_FIX)
        uncorroborated = replace(uncorroborated, corroborated=False)

        with pytest.raises(MustFixAuthorityError, match="tier-1 deterministic corroboration"):
            run_tuning_pass(training, gold, [uncorroborated], _config())
