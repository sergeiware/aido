"""TASK-0 Phase 5 T-5.5 — human-curated analyzer theme hierarchy."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime

import pytest

from aido.analyzer import recommendations as recs
from aido.analyzer import themes

NOW = datetime(2026, 7, 20, tzinfo=UTC)


def _recommendation(
    rec_id: str,
    *,
    triage_state: recs.TriageState = "triage",
) -> recs.Recommendation:
    return recs.Recommendation(
        rec_id=rec_id,
        recommendation_type="enhancement",
        title=f"Recommendation {rec_id}",
        severity="worth_considering",
        confidence=0.8,
        priority_score=0.48,
        fingerprint_sig=f"fingerprint:{rec_id}",
        occurrence_count=1,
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


class TestThemeHierarchy:
    def test_confirmed_theme_groups_recommendations_by_adjacency_without_merging(self):
        """When recommendations are grouped under a theme, the system shall keep each recommendation separately actionable (its own triage_state + promote path) and set theme_id via adjacency, never merging them."""
        first = _recommendation("rec-1", triage_state="accepted")
        second = _recommendation("rec-2", triage_state="triage")
        suggestion = themes.suggest_theme_grouping(
            [first, second],
            title="Retry reliability",
            description="Distinct retry-related improvements.",
            theme_id_factory=lambda: "theme-1",
            now=NOW,
        )

        result = themes.confirm_theme_grouping(suggestion, [first, second], now=NOW)

        assert [recommendation.rec_id for recommendation in result.recommendations] == [
            "rec-1",
            "rec-2",
        ]
        assert [recommendation.theme_id for recommendation in result.recommendations] == [
            "theme-1",
            "theme-1",
        ]
        assert [recommendation.triage_state for recommendation in result.recommendations] == [
            "accepted",
            "triage",
        ]

    def test_similarity_suggestion_is_not_applied_until_human_confirmation(self):
        """When a similarity step suggests a theme grouping, the system shall record it as origin=auto_suggested and require human confirmation before it takes effect."""
        recommendations = [_recommendation("rec-1"), _recommendation("rec-2")]

        suggestion = themes.suggest_theme_grouping(
            recommendations,
            title="Retry reliability",
            description="Distinct retry-related improvements.",
            theme_id_factory=lambda: "theme-1",
            now=NOW,
        )

        assert suggestion.theme.origin == "auto_suggested"
        assert suggestion.recommendation_ids == ("rec-1", "rec-2")
        assert all(recommendation.theme_id is None for recommendation in recommendations)

    def test_confirmation_refuses_a_grouping_that_hides_or_deletes_a_recommendation(self):
        """If a grouping operation would hide or delete a distinct recommendation, then the system shall refuse (over-grouping guard — a suggestion is a hypothesis, never auto-applied)."""
        first = _recommendation("rec-1")
        second = _recommendation("rec-2")
        suggestion = themes.suggest_theme_grouping(
            [first, second],
            title="Retry reliability",
            description="Distinct retry-related improvements.",
            theme_id_factory=lambda: "theme-1",
            now=NOW,
        )

        with pytest.raises(ValueError, match="hide or delete"):
            themes.confirm_theme_grouping(suggestion, [first], now=NOW)
        with pytest.raises(ValueError, match="hide or delete"):
            themes.confirm_theme_grouping(
                suggestion,
                [first, second, replace(_recommendation("rec-3"), theme_id="theme-other")],
                now=NOW,
            )
