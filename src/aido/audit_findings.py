"""Versioned finding algebra for the durable audit-loop adapter."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from typing import Any, ClassVar


class AuditSchemaError(ValueError):
    """Auditor data is not safe to classify or persist."""


class ScopeHalt(AuditSchemaError):
    """A deterministic classification prerequisite was not satisfied."""


class Severity(str, Enum):
    CRITICAL = "CRITICAL"
    MAJOR = "MAJOR"
    MINOR = "MINOR"
    COSMETIC = "COSMETIC"


class Disposition(str, Enum):
    OPEN = "OPEN"
    FIXED = "FIXED"
    DEFERRED = "DEFERRED"
    WITHDRAWN = "WITHDRAWN"
    NEEDS_DECISION = "NEEDS_DECISION"


class CheckResult(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    NOT_RUN = "NOT_RUN"


class ObservedEffect(str, Enum):
    WRONG_OUTPUT = "WRONG_OUTPUT"
    MISSING_BEHAVIOR = "MISSING_BEHAVIOR"
    UNEXPECTED_BEHAVIOR = "UNEXPECTED_BEHAVIOR"
    SAFETY_OR_SCOPE_BREACH = "SAFETY_OR_SCOPE_BREACH"


@dataclass(frozen=True)
class Location:
    path: str
    symbol: str

    def __post_init__(self) -> None:
        if not self.path.strip() or not self.symbol.strip():
            raise ScopeHalt("location requires non-empty repo-relative path and symbol")


@dataclass(frozen=True)
class NormalizedSymptomEvidence:
    invariant_key: str
    location: Location
    check_id: str
    check_result: CheckResult
    observed_effect: ObservedEffect


@dataclass(frozen=True)
class Finding:
    schema_version: str
    id: str
    severity: Severity
    invariant: str
    location: Location
    symptom: str
    symptom_evidence: NormalizedSymptomEvidence
    auditor_suggested_symptom_code: str | None
    symptom_code: str
    taxonomy_version: str
    evidence: str
    disposition: Disposition
    fingerprint: str
    suggestion_disagreed: bool = False


@dataclass(frozen=True)
class TaxonomyPredicate:
    ordinal: int
    symptom_code: str
    kind: str
    parameters: dict[str, str]

    def matches(self, evidence: NormalizedSymptomEvidence) -> bool:
        values = {
            "INVARIANT_EQUALS": {"invariant_key": evidence.invariant_key},
            "LOCATION_EQUALS": {"path": evidence.location.path, "symbol": evidence.location.symbol},
            "CHECK_EQUALS": {
                "check_id": evidence.check_id,
                "check_result": evidence.check_result.value,
            },
            "OBSERVED_EFFECT_EQUALS": {"observed_effect": evidence.observed_effect.value},
        }
        return self.kind in values and values[self.kind] == self.parameters


class TaxonomyRepository:
    """Read-only, version-addressed taxonomy projection.

    Publishing/migrations live outside the hot path; this constructor validates a
    complete immutable snapshot before it can be used by a run.
    """

    _SHAPES: ClassVar[dict[str, set[str]]] = {
        "INVARIANT_EQUALS": {"invariant_key"},
        "LOCATION_EQUALS": {"path", "symbol"},
        "CHECK_EQUALS": {"check_id", "check_result"},
        "OBSERVED_EFFECT_EQUALS": {"observed_effect"},
    }

    def __init__(self, versions: dict[str, tuple[set[str], Iterable[TaxonomyPredicate]]]) -> None:
        self._versions: dict[str, tuple[frozenset[str], tuple[TaxonomyPredicate, ...]]] = {}
        for version, (codes, predicates) in versions.items():
            ordered = tuple(sorted(predicates, key=lambda item: item.ordinal))
            if not version or not all(part.isdigit() for part in version.split(".")):
                raise AuditSchemaError(f"taxonomy version is not semver: {version!r}")
            if len({item.ordinal for item in ordered}) != len(ordered) or any(
                item.ordinal < 1 for item in ordered
            ):
                raise AuditSchemaError(
                    f"taxonomy {version} has duplicate/invalid predicate ordinal"
                )
            for item in ordered:
                if item.symptom_code not in codes or item.kind not in self._SHAPES:
                    raise AuditSchemaError(f"taxonomy {version} has unknown code or predicate kind")
                if set(item.parameters) != self._SHAPES[item.kind]:
                    raise AuditSchemaError(
                        f"taxonomy {version} has invalid parameters for {item.kind}"
                    )
            self._versions[version] = (frozenset(codes), ordered)

    def classify(self, evidence: NormalizedSymptomEvidence, version: str) -> str:
        try:
            _, predicates = self._versions[version]
        except KeyError as exc:
            raise ScopeHalt(f"unknown taxonomy version {version!r}") from exc
        matches = [item.symptom_code for item in predicates if item.matches(evidence)]
        if len(matches) != 1:
            raise ScopeHalt(
                f"taxonomy classification requires exactly one match, got {len(matches)}"
            )
        return matches[0]

    def has_code(self, code: str, version: str) -> bool:
        return code in self._versions.get(version, (frozenset(), ()))[0]


def fingerprint(invariant: str, location: Location, symptom_code: str) -> str:
    if not invariant.strip() or not symptom_code.strip():
        raise ScopeHalt("fingerprint requires invariant and engine-derived symptom code")
    canonical = f"{invariant.strip()}\x00{location.path.strip()}\x00{location.symbol.strip()}\x00{symptom_code.strip()}"
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def _evidence(raw: dict[str, Any]) -> NormalizedSymptomEvidence:
    value = raw.get("symptom_evidence")
    if not isinstance(value, dict):
        raise AuditSchemaError("symptom_evidence is required")
    location = value.get("location") or raw.get("location")
    if not isinstance(location, dict):
        raise AuditSchemaError("normalized location is required")
    try:
        return NormalizedSymptomEvidence(
            str(value["invariant_key"]),
            Location(str(location["path"]), str(location["symbol"])),
            str(value["check_id"]),
            CheckResult(value["check_result"]),
            ObservedEffect(value["observed_effect"]),
        )
    except (KeyError, ValueError) as exc:
        raise AuditSchemaError(f"invalid normalized symptom evidence: {exc}") from exc


def normalize_findings(
    raw: str | list[dict[str, Any]], taxonomy: TaxonomyRepository, *, taxonomy_version: str
) -> tuple[Finding, ...]:
    try:
        items = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError as exc:
        raise AuditSchemaError("findings are not valid JSON") from exc
    if not isinstance(items, list):
        raise AuditSchemaError("findings must be a JSON array")
    findings: list[Finding] = []
    for item in items:
        if (
            not isinstance(item, dict)
            or item.get("schema_version", "audit-finding/1") != "audit-finding/1"
        ):
            raise AuditSchemaError("each finding requires schema_version audit-finding/1")
        try:
            location = item["location"]
            normal_location = Location(str(location["path"]), str(location["symbol"]))
            evidence = _evidence(item)
            derived = taxonomy.classify(evidence, taxonomy_version)
            invariant = str(item["invariant"])
            findings.append(
                Finding(
                    "audit-finding/1",
                    str(item["id"]),
                    Severity(item["severity"]),
                    invariant,
                    normal_location,
                    str(item["symptom"]),
                    evidence,
                    item.get("symptom_code"),
                    derived,
                    taxonomy_version,
                    str(item["evidence"]),
                    Disposition(item.get("disposition", "OPEN")),
                    fingerprint(invariant, normal_location, derived),
                    item.get("symptom_code") not in {None, derived},
                )
            )
        except (KeyError, ValueError, TypeError) as exc:
            raise AuditSchemaError(f"invalid finding: {exc}") from exc
    return tuple(findings)


def validate_vector(vector: tuple[int, ...]) -> tuple[int, int, int, int, int, int]:
    if len(vector) != 6 or any(not isinstance(value, int) or value < 0 for value in vector):
        raise AuditSchemaError("severity vector must contain exactly six non-negative integers")
    return vector  # type: ignore[return-value]


def vector_improved(previous: tuple[int, ...], current: tuple[int, ...]) -> bool:
    return validate_vector(current) < validate_vector(previous)


def recurrence_of(fingerprint_value: str, rounds: Iterable[Iterable[Finding]]) -> int:
    count = 0
    for round_findings in rounds:
        for finding in round_findings:
            if finding.schema_version != "audit-finding/1":
                raise AuditSchemaError("cannot compare an unrecognized finding schema")
            count += finding.fingerprint == fingerprint_value
    return count
