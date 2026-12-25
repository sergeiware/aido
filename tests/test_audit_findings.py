from __future__ import annotations

import pytest

from aido.audit_findings import (
    AuditSchemaError,
    CheckResult,
    Location,
    NormalizedSymptomEvidence,
    ObservedEffect,
    TaxonomyPredicate,
    TaxonomyRepository,
    normalize_findings,
    vector_improved,
)


@pytest.fixture
def taxonomy():
    return TaxonomyRepository(
        {
            "1.0.0": (
                {"missing"},
                [
                    TaxonomyPredicate(
                        1,
                        "missing",
                        "OBSERVED_EFFECT_EQUALS",
                        {"observed_effect": "MISSING_BEHAVIOR"},
                    )
                ],
            )
        }
    )


def test_normalization_derives_paraphrase_resistant_fingerprint(taxonomy):
    item = {
        "id": "N-1",
        "severity": "MAJOR",
        "invariant": "must validate",
        "location": {"path": "x.py", "symbol": "f"},
        "symptom": "first wording",
        "evidence": "test",
        "symptom_evidence": {
            "invariant_key": "must validate",
            "location": {"path": "x.py", "symbol": "f"},
            "check_id": "test",
            "check_result": "PASS",
            "observed_effect": "MISSING_BEHAVIOR",
        },
    }
    first = normalize_findings([item], taxonomy, taxonomy_version="1.0.0")[0]
    item["symptom"] = "different wording"
    item["severity"] = "MINOR"
    second = normalize_findings([item], taxonomy, taxonomy_version="1.0.0")[0]
    assert first.fingerprint == second.fingerprint


def test_ambiguous_taxonomy_and_invalid_vectors_refuse():
    repo = TaxonomyRepository(
        {
            "1.0.0": (
                {"a", "b"},
                [
                    TaxonomyPredicate(
                        1, "a", "OBSERVED_EFFECT_EQUALS", {"observed_effect": "MISSING_BEHAVIOR"}
                    ),
                    TaxonomyPredicate(
                        2, "b", "OBSERVED_EFFECT_EQUALS", {"observed_effect": "MISSING_BEHAVIOR"}
                    ),
                ],
            )
        }
    )
    evidence = NormalizedSymptomEvidence(
        "x", Location("x", "y"), "c", CheckResult.PASS, ObservedEffect.MISSING_BEHAVIOR
    )
    with pytest.raises(AuditSchemaError):
        repo.classify(evidence, "1.0.0")
    with pytest.raises(AuditSchemaError):
        vector_improved((1,), (0,))


def test_vector_uses_lexicographic_severity_order():
    assert vector_improved((2, 0, 0, 0, 0, 0), (1, 99, 99, 99, 99, 99))
