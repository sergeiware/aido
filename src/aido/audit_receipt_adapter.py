"""Emit the ai-harness audit-loop receipt contract from aido's durable rounds.

The LangGraph checkpoint remains aido's resume cursor.  This adapter deliberately
does not treat it as promotion authority: it writes the adjacent, append-only
``.receipt.jsonl`` shape consumed by ai-harness' implementation gate.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from aido.audit_contract import AuditContract
from aido.audit_findings import Disposition, Severity
from aido.devflow_terminals import TerminalOutcome


class AuditReceiptAdapterError(ValueError):
    """The aido run cannot be represented by the promotion receipt contract."""


_DIGEST_PREFIX = "sha256:"
_STAGES = {"doc-audit", "impl-audit"}
_DISPOSITIONS = {
    Disposition.OPEN: "open-blocking",
    Disposition.FIXED: "fixed",
    Disposition.DEFERRED: "deferred",
    Disposition.WITHDRAWN: "fixed",
    Disposition.NEEDS_DECISION: "open-blocking",
}
_TERMINALS = {
    TerminalOutcome.HALTED_FINGERPRINT: "halted-recurrence",
    TerminalOutcome.HALTED_STAGNATION: "halted-recurrence",
    TerminalOutcome.HALTED_BUDGET: "halted-cap",
    TerminalOutcome.HALTED_TIMEOUT: "halted-cap",
}


def receipt_path(audit_document: str | Path) -> Path:
    """Return the adjacent state file used by the ai-harness promotion gate."""
    return Path(audit_document).with_suffix(".receipt.jsonl")


def _digest(path: Path) -> str:
    return _DIGEST_PREFIX + hashlib.sha256(path.read_bytes()).hexdigest()


def _value(record: object, name: str) -> object:
    if isinstance(record, Mapping):
        return record.get(name)
    return getattr(record, name, None)


def _timestamp() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _event(
    kind: str,
    round_number: int,
    *,
    target: dict[str, str],
    stage: str,
    **payload: object,
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "kind": kind,
        "round": round_number,
        "ts": _timestamp(),
        "target": target,
        "stage": stage,
        "spec_epoch": 0,
        "writer": "audit_loop.py",
        **payload,
    }


def _finding(round_number: int, item: object) -> dict[str, object]:
    severity = _value(item, "severity")
    disposition = _value(item, "disposition")
    if not isinstance(severity, Severity) or not isinstance(disposition, Disposition):
        raise AuditReceiptAdapterError("round contains an invalid typed finding")
    finding_id = _value(item, "id")
    fingerprint = _value(item, "fingerprint")
    symptom = _value(item, "symptom")
    location = _value(item, "location")
    symptom_code = _value(item, "symptom_code")
    if not all(isinstance(value, str) and value for value in (finding_id, fingerprint, symptom)):
        raise AuditReceiptAdapterError("round finding is missing identity evidence")
    location_path = _value(location, "path")
    if not isinstance(location_path, str) or not location_path:
        raise AuditReceiptAdapterError("round finding is missing a location path")
    violation_kind = symptom_code if isinstance(symptom_code, str) and symptom_code else "unknown"
    # The ai-harness v1 contract has no cosmetic tier.  Treating it as minor is
    # conservative for promotion while retaining the finding in the fold.
    severity_value = "minor" if severity is Severity.COSMETIC else severity.value.lower()
    return {
        "finding_key": f"round{round_number}:{finding_id}",
        "id": finding_id,
        "submitted_severity": severity_value,
        "severity": severity_value,
        "fingerprint": fingerprint,
        "cluster": {
            "spec_version": None,
            "invariant_id": None,
            "subsystem": location_path,
            "violation_kind": violation_kind,
        },
        "reachable_behavior": symptom,
        "disposition": _DISPOSITIONS[disposition],
    }


def _alignment(path: Path, *, target_digest: str, stage: str) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AuditReceiptAdapterError("alignment file is not valid JSON") from exc
    required = {
        "schema_version",
        "run_id",
        "stage",
        "transition",
        "founding_ask_ref_sha256",
        "subject",
        "reviewer",
        "requirements",
        "scope_changes",
        "verdict",
        "confidence",
        "blocking",
        "evidence",
    }
    if not isinstance(value, dict) or set(value) != required:
        raise AuditReceiptAdapterError("alignment file has an unsupported field set")
    expected_transition = (
        "doc-audit->implement" if stage == "doc-audit" else "impl-audit->integrate"
    )
    artifact = (
        value.get("subject", {}).get("artifact") if isinstance(value.get("subject"), dict) else None
    )
    if (
        value.get("schema_version") != 1
        or value.get("transition") != expected_transition
        or value.get("verdict") != "ALIGNED"
        or value.get("blocking") is not False
        or not isinstance(artifact, dict)
        or artifact.get("sha256") != target_digest.removeprefix(_DIGEST_PREFIX)
    ):
        raise AuditReceiptAdapterError("alignment file does not bind this promotable artifact")
    return value


def _round_events(
    rounds: Sequence[object], *, target: dict[str, str], stage: str
) -> tuple[list[dict[str, object]], TerminalOutcome | None]:
    events: list[dict[str, object]] = []
    final_terminal: TerminalOutcome | None = None
    for expected_round, record in enumerate(rounds, start=1):
        number = _value(record, "round")
        findings = _value(record, "findings")
        terminal = _value(record, "terminal")
        if number != expected_round or not isinstance(findings, tuple | list):
            raise AuditReceiptAdapterError("durable rounds are not a contiguous typed sequence")
        if terminal is not None and not isinstance(terminal, TerminalOutcome):
            raise AuditReceiptAdapterError("round terminal is invalid")
        rendered = [_finding(expected_round, finding) for finding in findings]
        counts = dict.fromkeys(("critical", "major", "minor"), 0)
        for finding in rendered:
            counts[str(finding["severity"])] += 1
        justifications = {
            str(finding["finding_key"]): "aido finding is not blocking"
            for finding in rendered
            if finding["severity"] == "major" and finding["disposition"] != "open-blocking"
        }
        events.append(
            _event(
                "audit",
                expected_round,
                target=target,
                stage=stage,
                scope={
                    "kind": "verify" if terminal is TerminalOutcome.CONVERGED else "full",
                    "backlog": [],
                    "diff_since": None,
                    "diff_summary": {"aido_round": expected_round},
                },
                findings=rendered,
                new_by_severity=counts,
                major_nonblocking_justifications=justifications,
                source_event_id=f"aido:{expected_round}:audit",
            )
        )
        if terminal is not None:
            final_terminal = terminal
    return events, final_terminal


def build_receipt(
    *,
    audit_document: str | Path,
    repo_root: str | Path,
    contract: AuditContract,
    rounds: Sequence[object],
    stage: str,
    alignment_file: str | Path,
) -> list[dict[str, object]]:
    """Translate terminal aido rounds into the closed ai-harness receipt shape."""
    if stage not in _STAGES:
        raise AuditReceiptAdapterError("receipt stage must be doc-audit or impl-audit")
    document = Path(audit_document).resolve()
    target_path = (Path(repo_root).resolve() / contract.target).resolve()
    if not target_path.is_file():
        raise AuditReceiptAdapterError("audited target disappeared before receipt emission")
    target = {"path": contract.target, "digest": _digest(target_path)}
    contract_digest = _digest(document)
    events = [
        _event(
            "loop-start",
            0,
            target=target,
            stage=stage,
            budget={
                "tier": "standard",
                "audit_rounds": contract.max_rounds,
                "fix_passes": contract.max_rounds,
                "fingerprint_recurrence": contract.fingerprint_recurrence_halt,
                "stagnation_rounds": contract.stagnation_rounds,
            },
            tier_source="embedded",
            carrier={"digest": contract_digest, "tier": 2},
        )
    ]
    round_events, terminal = _round_events(rounds, target=target, stage=stage)
    if terminal is None:
        raise AuditReceiptAdapterError("audit loop ended without a terminal round")
    events.extend(round_events)
    last_round = len(rounds)
    if terminal is TerminalOutcome.CONVERGED:
        events.append(
            _event(
                "terminal",
                last_round,
                target=target,
                stage=stage,
                terminal="audit-converged",
                reason="aido durable rounds converged",
            )
        )
        events.append(
            _event(
                "intent-alignment",
                last_round,
                target=target,
                stage=stage,
                payload=_alignment(
                    Path(alignment_file), target_digest=target["digest"], stage=stage
                ),
            )
        )
        events.append(
            _event(
                "terminal",
                last_round,
                target=target,
                stage=stage,
                terminal="audit-stabilized",
                reason="aido terminal round and supplied independent alignment are current",
            )
        )
    else:
        harness_terminal = _TERMINALS.get(terminal)
        if harness_terminal is None:
            raise AuditReceiptAdapterError(
                "aido terminal cannot be represented by the receipt contract"
            )
        events.append(
            _event(
                "terminal",
                last_round,
                target=target,
                stage=stage,
                terminal=harness_terminal,
                reason=f"aido terminal: {terminal.value}",
            )
        )
    return events


def load_receipt(path: str | Path) -> list[dict[str, object]]:
    """Read back a complete non-blank JSONL receipt after its durable write."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        if not lines:
            raise ValueError("receipt is empty")
        return [json.loads(line) for line in lines if line]
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise AuditReceiptAdapterError("receipt read-back failed") from exc


def write_receipt(path: str | Path, events: Sequence[Mapping[str, object]]) -> Path:
    """Atomically create a new immutable receipt and verify it can be read back."""
    destination = Path(path)
    payload = b"".join(
        json.dumps(event, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
        for event in events
    )
    if not payload:
        raise AuditReceiptAdapterError("refusing to create an empty receipt")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise AuditReceiptAdapterError(f"receipt already exists: {destination}") from exc
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    load_receipt(destination)
    return destination
