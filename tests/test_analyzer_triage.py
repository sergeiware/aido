"""TASK-0 Phase 5 T-5.4 — human-gated analyzer triage and Beads promotion."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from aido.analyzer import recommendations as recs
from aido.analyzer import themes, triage

NOW = datetime(2026, 7, 20, tzinfo=UTC)


def _recommendation(
    rec_id: str = "rec-1",
    *,
    severity: str = "worth_considering",
    triage_state: recs.TriageState = "triage",
    theme_id: str | None = None,
    occurrence_count: int = 1,
) -> recs.Recommendation:
    return recs.Recommendation(
        rec_id=rec_id,
        recommendation_type="enhancement",
        title="Reduce retry storms",
        severity=severity,
        confidence=0.8,
        priority_score=0.48,
        fingerprint_sig="retry_storm:service-a",
        occurrence_count=occurrence_count,
        corroborated=False,
        rubric="retry_storm",
        triage_state=triage_state,
        bd_ref=None,
        theme_id=theme_id,
        parent_id=None,
        first_seen=NOW,
        last_seen=NOW,
        updated_at=NOW,
    )


def _finding() -> recs.FindingOccurrence:
    return recs.FindingOccurrence(
        finding_id="finding-1",
        sweep_id="sweep-1",
        run_id="run-1",
        doc_id=None,
        tier="generative",
        raw_severity="worth_considering",
        raw_confidence=0.8,
        fingerprint="retry_storm:service-a",
        evidence={"reproduce_query": "run_id:run-1", "excerpt": "retry budget exhausted"},
        recommendation_id="rec-1",
        created_at=NOW,
    )


class FakeBd:
    def __init__(self, ids: list[str]) -> None:
        self.ids = iter(ids)
        self.calls: list[tuple[tuple[str, ...], str]] = []

    def __call__(self, command: tuple[str, ...], body: str) -> str:
        self.calls.append((command, body))
        return next(self.ids)


class TestHumanGateAndPromotion:
    def test_accept_creates_a_severity_mapped_bd_task_with_evidence_and_bidirectional_link(self):
        """When aido analyzer accept <rec_id> runs, the system shall bd-create a task (type+priority mapped from severity) carrying the evidence packet + a reproduce query, and set bd_ref <-> rec_id bidirectionally."""
        bd = FakeBd(["bd-123"])

        result = triage.accept_recommendation(
            _recommendation(), [_finding()], bd_runner=bd, now=NOW
        )

        assert result.recommendation.triage_state == "promoted"
        assert result.recommendation.bd_ref == "bd-123"
        command, body = bd.calls[0]
        assert "task" in command
        assert "P1" in command
        assert command[command.index("--external-ref") + 1] == "rec-1"
        assert "run_id:run-1" in body
        assert "retry budget exhausted" in body

    def test_accept_of_a_themed_recommendation_defers_bd_create_to_theme_promotion(self):
        """Accepting a themed recommendation must not bd-create a parentless issue -- it lands in `accepted` state so promote_theme() can create the epic first, matching the design's epic-then-children flow."""
        bd = FakeBd(["should-not-be-used"])

        result = triage.accept_recommendation(
            _recommendation(theme_id="theme-1"), [_finding()], bd_runner=bd, now=NOW
        )

        assert result.recommendation.triage_state == "accepted"
        assert result.recommendation.bd_ref is None
        assert bd.calls == []

    def test_reject_records_a_calibration_label_without_creating_a_bd_issue(self):
        """When aido analyzer reject <rec_id> runs, the system shall set triage_state=rejected and record the verdict as a calibration label WITHOUT creating a bd issue."""
        result = triage.reject_recommendation(_recommendation(), now=NOW)

        assert result.recommendation.triage_state == "rejected"
        assert result.label.human_verdict == "reject"
        assert result.label.rec_id == "rec-1"

    def test_sticky_rejection_blocks_identical_fingerprint_until_configured_reopen_bar(self):
        """While a recommendation is in triage_state=rejected, the system shall suppress re-filing an identical-fingerprint recommendation on subsequent sweeps (sticky rejection) until a re-open bar is crossed."""
        rejected = _recommendation(triage_state="rejected")
        config = triage.TriageConfig(sticky_rejection_occurrences=3)

        assert triage.should_suppress_refile(rejected, 2, config) is True
        assert triage.should_suppress_refile(rejected, 3, config) is False

    @pytest.mark.parametrize("state", ["accepted", "rejected", "edited", "promoted", "superseded"])
    def test_programmatic_human_verdict_states_are_refused(self, state: str):
        """If the analyzer attempts to close, edit, or auto-promote a recommendation without a human verdict, then the system shall refuse and raise."""
        with pytest.raises(ValueError, match="human verdict"):
            triage.set_state_without_human_verdict(_recommendation(), state, now=NOW)


class TestThemePromotion:
    def test_auto_suggested_theme_cannot_promote_without_human_confirmation(self):
        """When a similarity step suggests a theme grouping, the system shall record it as origin=auto_suggested and require human confirmation before it takes effect."""
        theme = themes.Theme(
            theme_id="theme-1",
            title="Retry reliability",
            description="Distinct retry-related improvements.",
            origin="auto_suggested",
            bd_epic_ref=None,
            created_at=NOW,
        )
        accepted = _recommendation("rec-1", triage_state="accepted", theme_id="theme-1")

        with pytest.raises(ValueError, match="requires human confirmation"):
            triage.promote_theme(theme, [accepted], [_finding()], bd_runner=FakeBd(["bd-epic"]))

    def test_themed_promotion_creates_epic_then_accepted_children(self):
        """When a themed set is promoted, the system shall map the theme to a Beads epic and its accepted recommendations to child bd issues under that epic."""
        theme = themes.Theme(
            theme_id="theme-1",
            title="Retry reliability",
            description="Distinct retry-related improvements.",
            origin="human_created",
            bd_epic_ref=None,
            created_at=NOW,
        )
        accepted = _recommendation("rec-1", triage_state="accepted", theme_id="theme-1")
        bd = FakeBd(["bd-epic", "bd-child"])

        result = triage.promote_theme(
            theme,
            [accepted],
            [_finding()],
            bd_runner=bd,
            now=NOW,
        )

        assert result.theme.bd_epic_ref == "bd-epic"
        assert result.recommendations[0].bd_ref == "bd-child"
        assert result.recommendations[0].triage_state == "promoted"
        assert "epic" in bd.calls[0][0]
        assert bd.calls[1][0][bd.calls[1][0].index("--parent") + 1] == "bd-epic"
