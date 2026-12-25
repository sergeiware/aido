"""TASK-0 Phase 5 T-5.1/T-5.2/T-5.3 — recommendation clustering and noise control."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime

import pytest

from aido.analyzer import recommendations as recs
from aido.analyzer.deterministic import ADVISORY, MUST_FIX, WORTH_CONSIDERING

NOW = datetime(2026, 7, 20, tzinfo=UTC)


def _finding(
    finding_id: str = "finding-1",
    *,
    fingerprint: str = "retry_storm:run-1",
    severity: str = WORTH_CONSIDERING,
    confidence: float = 0.6,
    tier: str = "generative",
    recommendation_id: str | None = None,
) -> recs.FindingOccurrence:
    return recs.FindingOccurrence(
        finding_id=finding_id,
        sweep_id="sweep-1",
        run_id="run-1",
        doc_id=None,
        tier=tier,
        raw_severity=severity,
        raw_confidence=confidence,
        fingerprint=fingerprint,
        evidence={"run_id": "run-1"},
        recommendation_id=recommendation_id,
        created_at=NOW,
    )


def _recommendation(
    rec_id: str = "rec-1",
    *,
    fingerprint: str = "retry_storm:run-1",
    severity: str = WORTH_CONSIDERING,
    confidence: float = 0.6,
    occurrence_count: int = 1,
    triage_state: recs.TriageState = "new",
) -> recs.Recommendation:
    return recs.Recommendation(
        rec_id=rec_id,
        recommendation_type="enhancement",
        title="Reduce retry storms",
        severity=severity,
        confidence=confidence,
        priority_score=None,
        fingerprint_sig=fingerprint,
        occurrence_count=occurrence_count,
        corroborated=False,
        rubric="retry_storm",
        triage_state=triage_state,
        bd_ref=None,
        theme_id=None,
        parent_id=None,
        first_seen=NOW,
        last_seen=NOW,
        updated_at=NOW,
    )


class TestOccurrenceRecommendationClustering:
    def test_matching_finding_links_to_existing_recommendation_without_destroying_occurrence(self):
        """When a new finding matches an existing recommendation's fingerprint, the system shall link the finding to that recommendation and increment occurrence_count + last_seen, without deleting the finding."""
        finding = _finding()
        existing = _recommendation()
        later = datetime(2026, 7, 21, tzinfo=UTC)

        result = recs.cluster_finding(finding, [existing.__dict__], now=later)

        assert result.created is False
        assert result.finding.recommendation_id == existing.rec_id
        assert result.recommendation.occurrence_count == 2
        assert result.recommendation.last_seen == later
        assert finding.recommendation_id is None

    def test_unmatched_finding_creates_and_links_new_recommendation(self):
        """When a new finding matches no existing recommendation, the system shall create a new recommendation and link the finding to it."""
        finding = _finding(fingerprint="budget_waste:run-9")

        result = recs.cluster_finding(
            finding,
            [_recommendation()],
            title="Reduce token budget waste",
            rubric="budget_waste",
            rec_id_factory=lambda: "rec-new",
            now=NOW,
        )

        assert result.created is True
        assert result.recommendation.rec_id == "rec-new"
        assert result.recommendation.fingerprint_sig == finding.fingerprint
        assert result.recommendation.occurrence_count == 1
        assert result.finding.recommendation_id == "rec-new"

    def test_reclustering_can_split_findings_by_repointing_only_their_foreign_keys(self):
        """When a recommendation's linked findings are re-clustered, the system shall be able to split them by re-pointing finding FKs (a mis-grouping is reversible — OQ4)."""
        first = _finding("finding-1", recommendation_id="rec-merged")
        second = _finding("finding-2", recommendation_id="rec-merged")

        split = recs.recluster_findings(
            [first, second],
            {"finding-1": "rec-a", "finding-2": "rec-b"},
        )

        assert [finding.recommendation_id for finding in split] == ["rec-a", "rec-b"]
        assert [finding.finding_id for finding in split] == ["finding-1", "finding-2"]
        assert [finding.evidence for finding in split] == [first.evidence, second.evidence]

    def test_raw_occurrence_deletion_or_overwrite_is_refused(self):
        """If a clustering pass would delete or overwrite a raw finding, then the system shall refuse and raise (raw occurrences are immutable)."""
        original = _finding()

        with pytest.raises(ValueError, match="raw finding"):
            recs.assert_raw_occurrences_immutable([original], [])
        with pytest.raises(ValueError, match="raw finding"):
            recs.assert_raw_occurrences_immutable(
                [original],
                [replace(original, raw_confidence=0.1)],
            )


class TestRecommendationScoring:
    def test_scoring_exposes_severity_and_confidence_and_derives_priority(self):
        """When a recommendation is scored, the system shall compute priority_score from severity_weight x confidence and expose confidence and severity as separate fields."""
        recommendation = _recommendation(severity=MUST_FIX, confidence=0.75)

        scored = recs.score_recommendation(recommendation)

        assert scored.severity == MUST_FIX
        assert scored.confidence == 0.75
        assert scored.priority_score == pytest.approx(
            recs.SEVERITY_WEIGHTS[MUST_FIX] * recommendation.confidence
        )

    def test_recurrence_raises_rolled_up_confidence(self):
        """When a recommendation recurs (occurrence_count rises), the system shall raise its rolled-up confidence per the configured recurrence function."""
        existing = _recommendation(confidence=0.5)

        result = recs.cluster_finding(_finding(confidence=0.2), [existing], now=NOW)

        assert result.recommendation.occurrence_count == 2
        assert result.recommendation.confidence > existing.confidence
        assert result.recommendation.confidence < 1.0

    def test_phantom_recommendation_is_not_scored_or_queued(self):
        """If a recommendation has no linked findings (occurrence_count = 0), then the system shall not compute a priority_score and shall exclude it from the queue rather than rank a phantom."""
        phantom = _recommendation(occurrence_count=0)

        assert recs.score_recommendation(phantom).priority_score is None
        assert recs.queue_recommendations([phantom]) == []


class TestNeverAutoSuppressAndCaps:
    def test_below_threshold_is_withheld_but_retained(self):
        """When a recommendation's confidence is below the promote threshold, the system shall keep it in analyzer_recommendations (queryable) and NOT file it to Beads — it is withheld, never deleted or marked false-positive."""
        recommendation = _recommendation(confidence=0.49)

        result = recs.apply_noise_control(
            [recommendation], recs.RecommendationConfig(promote_threshold=0.5)
        )

        assert result.promotable == ()
        assert result.recommendations[0].rec_id == recommendation.rec_id
        assert result.recommendations[0].triage_state == "archived_noise"
        assert result.recommendations[0].triage_state != "false_positive"

    def test_auto_false_positive_verdict_is_refused(self):
        """If the analyzer attempts to auto-mark any recommendation as false-positive, then the system shall refuse — \"false positive\" is only ever a human verdict."""
        with pytest.raises(ValueError, match="false positive"):
            recs.set_automated_triage_state(_recommendation(), "false_positive")

    def test_cap_keeps_and_logs_overflow_instead_of_dropping_it(self):
        """When a sweep exceeds the per-sweep promote cap, the system shall promote up to the cap and log the overflow (kept in the store) rather than dropping it."""
        recommendations = [
            _recommendation("rec-high", confidence=0.95),
            _recommendation("rec-mid", confidence=0.85, fingerprint="retry_storm:run-2"),
            _recommendation("rec-low", confidence=0.75, fingerprint="retry_storm:run-3"),
        ]

        result = recs.apply_noise_control(
            recommendations,
            recs.RecommendationConfig(promote_threshold=0.7, per_sweep_promote_cap=2),
        )

        assert [recommendation.rec_id for recommendation in result.promotable] == [
            "rec-high",
            "rec-mid",
        ]
        assert [event.rec_id for event in result.overflow] == ["rec-low"]
        assert result.recommendations[2].triage_state == "archived_noise"
        assert len(result.recommendations) == 3

    def test_no_recommendation_above_threshold_records_no_improvement_found(self):
        """When a sweep produces nothing above threshold, the system shall record a first-class \"no improvement found\" result."""
        result = recs.apply_noise_control(
            [_recommendation(confidence=0.2, severity=ADVISORY)],
            recs.RecommendationConfig(promote_threshold=0.5),
        )

        assert result.status == "no_improvement_found"
        assert result.no_improvement_found is True
        assert result.promotable == ()
