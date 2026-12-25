"""Tests for L3 focused reflection, L4 full reflection, and aido reflect CLI."""

import json
from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy import create_engine

from aido.reflection import (
    AccumulatedFriction,
    ReflectionChange,
    RunMetrics,
    _classify_tier,
    _compute_z_scores,
    _parse_llm_json,
    apply_l3_focused,
    format_reflection_summary,
    run_l4_reflection,
    should_reflect,
)
from aido.reflection_db import (
    _ensure_schema,
    freeze_parameter,
    get_audit_log,
    get_pending_proposals,
    insert_proposal,
    insert_run_metrics,
)


@pytest.fixture
def db():
    """In-memory SQLite engine for testing."""
    engine = create_engine("sqlite:///:memory:")
    _ensure_schema(engine)
    return engine


def _mock_haiku_response(content: str, success: bool = True):
    """Create a mock CLIResponse."""
    mock = MagicMock()
    mock.success = success
    mock.content = content
    mock.error = None
    mock.usage = {"input_tokens": 100, "output_tokens": 50}
    return mock


# --- L3 Tests ---


class TestL3FocusedReflection:
    def test_l3_focused_produces_changes(self, db):
        """Mock the authorized call seam and verify it produces ReflectionChange objects."""
        llm_response = json.dumps(
            {
                "friction_points": [
                    {
                        "description": "Synthesis timed out due to large input",
                        "severity": "medium",
                        "parameter": "timeouts.synthesis_call_s",
                        "current_value": "1200",
                        "proposed_value": "1800",
                        "rationale": "Input size exceeded expectation, 50% bump keeps within T1 bounds",
                    }
                ],
                "summary": "Synthesis node was slow due to large input.",
            }
        )
        with patch("aido.reflection.call_turn", return_value=_mock_haiku_response(llm_response)):
            changes = apply_l3_focused(
                node_name="synthesis",
                node_metrics={"timed_out": True, "fallback_count": 0},
                accumulated=AccumulatedFriction(),
                research_config={"timeouts": {"synthesis_call_s": 1200}},
                run_id="test-run",
                graph_type="research",
                conn=db,
            )
        assert len(changes) >= 1
        assert changes[0].parameter == "timeouts.synthesis_call_s"
        assert changes[0].level == "L3"

    def test_l3_respects_circuit_breaker(self, db):
        """Frozen parameter not auto-applied."""
        freeze_parameter("timeouts.synthesis_call_s", "regression", "old-run", conn=db)
        llm_response = json.dumps(
            {
                "friction_points": [
                    {
                        "description": "timeout",
                        "severity": "medium",
                        "parameter": "timeouts.synthesis_call_s",
                        "current_value": "1200",
                        "proposed_value": "1800",
                        "rationale": "bump timeout",
                    }
                ],
                "summary": "test",
            }
        )
        with patch("aido.reflection.call_turn", return_value=_mock_haiku_response(llm_response)):
            changes = apply_l3_focused(
                node_name="synthesis",
                node_metrics={"timed_out": True},
                accumulated=AccumulatedFriction(),
                research_config={"timeouts": {"synthesis_call_s": 1200}},
                run_id="test-run",
                graph_type="research",
                conn=db,
            )
        # The change should exist but NOT be auto-applied
        t1_changes = [c for c in changes if c.tier == "T1"]
        for c in t1_changes:
            assert c.applied is False, "Frozen parameter should not be auto-applied"

    def test_l3_logs_audit_entry(self, db):
        """Verify audit trail is written."""
        llm_response = json.dumps(
            {
                "friction_points": [
                    {
                        "description": "timeout issue",
                        "severity": "low",
                        "parameter": "timeouts.claude_call_s",
                        "current_value": "120",
                        "proposed_value": "180",
                        "rationale": "bump for stability",
                    }
                ],
                "summary": "minor timeout",
            }
        )
        with patch("aido.reflection.call_turn", return_value=_mock_haiku_response(llm_response)):
            apply_l3_focused(
                node_name="claude_research",
                node_metrics={"timed_out": True},
                accumulated=AccumulatedFriction(),
                research_config={"timeouts": {"claude_call_s": 120}},
                run_id="audit-test",
                graph_type="research",
                conn=db,
            )
        entries = get_audit_log(run_id="audit-test", conn=db)
        assert len(entries) >= 1
        assert entries[0]["level"] == "L3"

    def test_l3_handles_malformed_json(self, db):
        """Gracefully handle malformed LLM output."""
        with patch(
            "aido.reflection.call_turn", return_value=_mock_haiku_response("not valid json {")
        ):
            changes = apply_l3_focused(
                node_name="synthesis",
                node_metrics={"timed_out": True},
                accumulated=AccumulatedFriction(),
                research_config={},
                run_id="bad-json",
                graph_type="research",
                conn=db,
            )
        assert changes == []

    def test_l3_handles_failed_llm_call(self, db):
        """Gracefully handle failed LLM call."""
        with patch(
            "aido.reflection.call_turn", return_value=_mock_haiku_response("", success=False)
        ):
            changes = apply_l3_focused(
                node_name="synthesis",
                node_metrics={"timed_out": True},
                accumulated=AccumulatedFriction(),
                research_config={},
                run_id="fail-run",
                graph_type="research",
                conn=db,
            )
        assert changes == []

    def test_l3_t1_auto_applies_within_bounds(self, db):
        """T1 proposals within bounds get auto-applied."""
        llm_response = json.dumps(
            {
                "friction_points": [
                    {
                        "description": "timeout",
                        "severity": "low",
                        "parameter": "timeouts.claude_call_s",
                        "current_value": "120",
                        "proposed_value": "180",
                        "rationale": "bump",
                    }
                ],
                "summary": "test",
            }
        )
        config = {"timeouts": {"claude_call_s": 120}}
        with patch("aido.reflection.call_turn", return_value=_mock_haiku_response(llm_response)):
            changes = apply_l3_focused(
                node_name="claude_research",
                node_metrics={"timed_out": True},
                accumulated=AccumulatedFriction(),
                research_config=config,
                run_id="auto-apply",
                graph_type="research",
                conn=db,
            )
        applied = [c for c in changes if c.applied]
        assert len(applied) == 1
        assert config["timeouts"]["claude_call_s"] == 180


# --- L4 Tests ---


class TestL4FullReflection:
    def test_l4_queries_baselines(self, db):
        """Verify it calls get_baseline_stats."""
        # Insert some historical runs
        for i in range(3):
            insert_run_metrics(
                RunMetrics(
                    run_id=f"hist-{i}",
                    graph_type="research",
                    total_duration_s=100.0 + i * 10,
                    retry_count=i,
                    fallback_triggers=i,
                ),
                conn=db,
            )

        llm_response = json.dumps(
            {
                "friction_points": [],
                "summary": "No major issues.",
            }
        )
        with patch(
            "aido.reflection.call_turn", return_value=_mock_haiku_response(llm_response)
        ) as mock_call:
            run_l4_reflection(
                run_metrics=RunMetrics(
                    run_id="current",
                    graph_type="research",
                    total_duration_s=300.0,
                    retry_count=5,
                ),
                research_config={},
                execution_events=["[error] timeout in synthesis"],
                graph_type="research",
                run_id="current",
                conn=db,
            )
        # LLM was called with prompt containing baselines
        assert mock_call.called
        prompt = mock_call.call_args[0][1]
        assert "Historical Baselines" in prompt

    def test_l4_computes_z_scores(self):
        """Verify z-score computation."""
        baselines = {
            "total_duration_s": {"mean": 100.0, "std": 20.0, "n": 5},
            "retry_count": {"mean": 2.0, "std": 1.0, "n": 5},
        }
        current = {"total_duration_s": 160.0, "retry_count": 5.0}
        z_scores = _compute_z_scores(current, baselines)
        assert abs(z_scores["total_duration_s"] - 3.0) < 0.01
        assert abs(z_scores["retry_count"] - 3.0) < 0.01

    def test_l4_computes_z_scores_zero_std(self):
        """Z-score with zero std returns 0."""
        baselines = {"total_duration_s": {"mean": 100.0, "std": 0.0, "n": 1}}
        current = {"total_duration_s": 200.0}
        z_scores = _compute_z_scores(current, baselines)
        assert z_scores["total_duration_s"] == 0.0

    def test_l4_parses_llm_json(self):
        """Verify JSON parsing from haiku response."""
        raw = json.dumps(
            {
                "friction_points": [
                    {
                        "description": "slow",
                        "severity": "high",
                        "parameter": "timeouts.synthesis_call_s",
                        "current_value": "1200",
                        "proposed_value": "1800",
                        "rationale": "too slow",
                    },
                ],
                "summary": "one issue",
            }
        )
        result = _parse_llm_json(raw)
        assert len(result["friction_points"]) == 1
        assert result["friction_points"][0]["parameter"] == "timeouts.synthesis_call_s"

    def test_l4_parses_json_with_markdown_fence(self):
        """Handle JSON wrapped in markdown code fences."""
        raw = (
            "```json\n"
            + json.dumps(
                {
                    "friction_points": [
                        {
                            "description": "x",
                            "severity": "low",
                            "parameter": "p",
                            "current_value": "1",
                            "proposed_value": "2",
                            "rationale": "r",
                        }
                    ],
                    "summary": "ok",
                }
            )
            + "\n```"
        )
        result = _parse_llm_json(raw)
        assert len(result["friction_points"]) == 1

    def test_l4_auto_applies_t1(self, db):
        """T1 proposals within bounds applied."""
        llm_response = json.dumps(
            {
                "friction_points": [
                    {
                        "description": "timeout",
                        "severity": "medium",
                        "parameter": "timeouts.claude_call_s",
                        "current_value": "120",
                        "proposed_value": "180",
                        "rationale": "increase for stability",
                    }
                ],
                "summary": "timeout fix",
            }
        )
        config = {"timeouts": {"claude_call_s": 120}}
        with patch("aido.reflection.call_turn", return_value=_mock_haiku_response(llm_response)):
            changes = run_l4_reflection(
                run_metrics=RunMetrics(
                    run_id="t1-test", graph_type="research", total_duration_s=300.0, retry_count=5
                ),
                research_config=config,
                execution_events=[],
                graph_type="research",
                run_id="t1-test",
                conn=db,
            )
        applied = [c for c in changes if c.applied]
        assert len(applied) >= 1
        assert config["timeouts"]["claude_call_s"] == 180

    def test_l4_flags_t2_plus(self, db):
        """T2+ proposals stored but not applied."""
        llm_response = json.dumps(
            {
                "friction_points": [
                    {
                        "description": "model chain issue",
                        "severity": "high",
                        "parameter": "models.gemini_researcher",
                        "current_value": "current chain",
                        "proposed_value": "reorder",
                        "rationale": "fallback chain burning",
                    }
                ],
                "summary": "model issue",
            }
        )
        with patch("aido.reflection.call_turn", return_value=_mock_haiku_response(llm_response)):
            changes = run_l4_reflection(
                run_metrics=RunMetrics(run_id="t2-test", graph_type="research"),
                research_config={},
                execution_events=[],
                graph_type="research",
                run_id="t2-test",
                conn=db,
            )
        assert all(not c.applied for c in changes)
        # Should be stored as proposals
        proposals = get_pending_proposals(conn=db)
        assert len(proposals) >= 1


# --- Tier Classification ---


class TestClassifyTier:
    def test_t1_timeout_within_bounds(self):
        tier = _classify_tier("timeouts.claude_call_s", "120", "180")
        assert tier == "T1"

    def test_t1_timeout_out_of_bounds(self):
        tier = _classify_tier("timeouts.claude_call_s", "120", "9999")
        assert tier == "T2"  # exceeds bounds -> not T1

    def test_t2_model_parameter(self):
        tier = _classify_tier("models.gemini_researcher", "a", "b")
        assert tier == "T2"

    def test_t3_prompt_parameter(self):
        tier = _classify_tier("prompt_style.craft_prompt", "brief", "detailed")
        assert tier == "T3"

    def test_t4_graph_parameter(self):
        tier = _classify_tier("graph.topology", "a", "b")
        assert tier == "T4"

    def test_unknown_defaults_to_t2(self):
        tier = _classify_tier("some.random.param", "a", "b")
        assert tier == "T2"


# --- should_reflect terminal gate ---


class TestShouldReflect:
    def test_should_reflect_with_friction(self):
        acc = AccumulatedFriction(total_retries=5, total_fallbacks=2, total_errors=1)
        assert should_reflect(acc) is True

    def test_should_reflect_no_friction(self):
        acc = AccumulatedFriction()
        assert should_reflect(acc) is False

    def test_should_reflect_only_retries(self):
        acc = AccumulatedFriction(total_retries=4)
        assert should_reflect(acc) is True

    def test_should_reflect_already_had_l4(self):
        """If L4 already fired, terminal gate should not fire again."""
        acc = AccumulatedFriction(total_retries=5, l4_triggers=1)
        assert should_reflect(acc) is False


# --- JSON parsing ---


class TestParseJson:
    def test_valid_json(self):
        raw = json.dumps({"friction_points": [], "summary": "ok"})
        result = _parse_llm_json(raw)
        assert result["summary"] == "ok"

    def test_malformed_json(self):
        result = _parse_llm_json("not json {")
        assert result == {}

    def test_json_in_markdown_fence(self):
        raw = '```json\n{"friction_points": [], "summary": "ok"}\n```'
        result = _parse_llm_json(raw)
        assert result["summary"] == "ok"

    def test_empty_response(self):
        result = _parse_llm_json("")
        assert result == {}


# --- insert_proposal ---


class TestInsertProposal:
    def test_insert_and_retrieve(self, db):
        insert_proposal(
            run_id="r1",
            graph_type="research",
            parameter="timeouts.claude_call_s",
            current_value="120",
            proposed_value="180",
            rationale="timeout bump",
            risk_tier="T1",
            severity="medium",
            conn=db,
        )
        proposals = get_pending_proposals(conn=db)
        assert len(proposals) == 1
        assert proposals[0]["parameter"] == "timeouts.claude_call_s"
        assert proposals[0]["risk_tier"] == "T1"


# --- Reflection Summary ---


class TestReflectionSummary:
    def test_summary_with_changes(self):
        changes = [
            ReflectionChange(
                parameter="timeouts.synthesis_call_s",
                current_value="120",
                proposed_value="180",
                reason="timeout",
                level="L1",
                tier="T1",
                node_name="synthesis",
                applied=True,
            ),
            ReflectionChange(
                parameter="models.gemini",
                current_value="a",
                proposed_value="b",
                reason="fallback",
                level="L2",
                tier="T2",
                node_name="gemini",
                applied=False,
            ),
        ]
        acc = AccumulatedFriction(nodes_processed=10)
        # Simulate level counts
        level_counts = {0: 7, 1: 1, 2: 1, 3: 1}
        summary = format_reflection_summary(changes, acc, level_counts)
        assert "Triage:" in summary
        assert "Auto-applied:" in summary

    def test_summary_no_changes(self):
        changes = []
        acc = AccumulatedFriction(nodes_processed=5)
        level_counts = {0: 5}
        summary = format_reflection_summary(changes, acc, level_counts)
        # Should indicate no reflection actions
        assert summary == ""


# --- CLI reflect commands ---


class TestReflectCLI:
    def test_reflect_log_command(self, db):
        """Verify log output formatting."""
        from aido.reflection import ReflectionChange
        from aido.reflection_db import log_audit_entry

        log_audit_entry(
            "r1",
            "research",
            ReflectionChange(
                parameter="timeouts.x",
                current_value="1",
                proposed_value="2",
                reason="test",
                level="L3",
                tier="T1",
                node_name="n1",
                applied=True,
            ),
            conn=db,
        )

        from aido.reflection import _format_audit_log

        entries = get_audit_log(conn=db)
        output = _format_audit_log(entries)
        assert "timeouts.x" in output
        assert "L3" in output

    def test_reflect_pending_command(self, db):
        """Verify pending output formatting."""
        insert_proposal(
            run_id="r1",
            graph_type="research",
            parameter="timeouts.claude_call_s",
            current_value="120",
            proposed_value="180",
            rationale="bump",
            risk_tier="T2",
            severity="medium",
            conn=db,
        )
        from aido.reflection import _format_pending_proposals

        proposals = get_pending_proposals(conn=db)
        output = _format_pending_proposals(proposals)
        assert "120" in output
        assert "180" in output
        assert "T2" in output

    def test_reflect_approve_command(self, db):
        """Verify approve works."""
        from aido.reflection_db import approve_proposal

        insert_proposal(
            run_id="r1",
            graph_type="research",
            parameter="p",
            current_value="1",
            proposed_value="2",
            rationale="test",
            risk_tier="T1",
            severity="low",
            conn=db,
        )
        proposals = get_pending_proposals(conn=db)
        assert approve_proposal(proposals[0]["id"], conn=db) is True
        assert len(get_pending_proposals(conn=db)) == 0

    def test_reflect_reject_command(self, db):
        """Verify reject works."""
        from aido.reflection_db import reject_proposal

        insert_proposal(
            run_id="r1",
            graph_type="research",
            parameter="p",
            current_value="1",
            proposed_value="2",
            rationale="test",
            risk_tier="T1",
            severity="low",
            conn=db,
        )
        proposals = get_pending_proposals(conn=db)
        assert reject_proposal(proposals[0]["id"], conn=db) is True
        assert len(get_pending_proposals(conn=db)) == 0
