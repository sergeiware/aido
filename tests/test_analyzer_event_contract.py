"""Regression coverage for normalized-event contract v1 real producer shapes."""

from __future__ import annotations

from datetime import UTC, datetime

from aido.analyzer.deterministic import Tier1Config, run_tier1
from aido.analyzer.ingest import (
    NORMALIZED_EVENT_CONTRACT_VERSION,
    divergence_event,
    normalize_observation,
)
from aido.run_trace import Observation


def _observation(
    order: int, run_id: str, obs_type: str, name: str, attributes: dict
) -> Observation:
    return Observation(
        order,
        run_id,
        datetime(2026, 7, 28, tzinfo=UTC),
        f"{order:010d}",
        obs_type,
        name,
        attributes,
    )


def test_verifier_observations_fire_failure_cluster():
    rows = [
        normalize_observation(
            _observation(
                index, f"run-{index}", "verifier", "tier-1:fail", {"tier": 1, "verdict": "fail"}
            )
        )
        for index in range(3)
    ]

    findings = run_tier1(rows, Tier1Config(verifier_failure_min=3))

    assert NORMALIZED_EVENT_CONTRACT_VERSION == "v1"
    assert rows[0]["attributes"]["gen_ai.verifier.outcome"] == "fail"
    assert rows[0]["attributes"]["gen_ai.verifier.tier"] == 1
    assert [finding.metric for finding in findings] == ["verifier_failure_cluster"]


def test_loop_runner_budget_observations_fire_budget_and_escalation_metrics():
    rows = [
        normalize_observation(
            _observation(
                index,
                f"run-{index}",
                "escalation",
                "budget-exhausted",
                {"tokens_used": 1_200, "token_budget": 1_000},
            )
        )
        for index in range(3)
    ]

    findings = run_tier1(
        rows,
        Tier1Config(budget_waste_tokens=1_000, escalation_hotspot_min=3),
    )

    assert rows[0]["attributes"]["gen_ai.usage.total_tokens"] == 1_200
    assert {finding.metric for finding in findings} == {"budget_waste", "escalation_hotspot"}


def test_verifier_oracle_mismatch_observation_fires_metric():
    row = normalize_observation(
        _observation(
            1,
            "run-1",
            "verifier",
            "tier-1:fail",
            {"tier": 1, "verdict": "fail", "oracle_pin_mismatches": [{"path": "pins.json"}]},
        )
    )

    findings = run_tier1([row])

    assert row["attributes"]["oracle_pin_mismatch"] is True
    assert [finding.metric for finding in findings] == ["oracle_pin_mismatch"]


def test_explicit_retry_count_observation_fires_retry_metric():
    row = normalize_observation(
        _observation(
            1,
            "run-1",
            "agent_call",
            "sdk:sonnet",
            {"route": "sdk", "model": "sonnet", "retry_count": 3},
        )
    )

    findings = run_tier1([row])

    assert row["attributes"]["gen_ai.retry.count"] == 3
    assert [finding.metric for finding in findings] == ["retry_storm"]


def test_divergence_adapter_emits_decision_type_and_fires_metric():
    rows = [
        divergence_event(
            {
                "diverged": "yes",
                "doc_id": f"D-{index}",
                "recommended": "(a)",
                "chosen": "(b)",
                "rationale": "cost",
                "decision": "model_routing",
            }
        )
        for index in range(2)
    ]

    findings = run_tier1(rows)

    assert all(row is not None for row in rows)
    assert rows[0]["attributes"]["decision_type"] == "model_routing"
    assert [finding.metric for finding in findings] == ["divergence_count"]


def test_unknown_observation_adds_no_metric_contract_attributes():
    row = normalize_observation(
        _observation(1, "run-1", "future_event", "unrecognized", {"opaque": "value"})
    )

    assert row["attributes"] == {
        "opaque": "value",
        "gen_ai.operation.name": "unrecognized",
    }
    assert run_tier1([row]) == []
