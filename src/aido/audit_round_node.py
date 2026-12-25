"""Five-step injected audit-round node; live model transport stays fail-closed."""

from __future__ import annotations

import inspect
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, get_type_hints

from aido.audit_contract import AuditContract, scope_precheck
from aido.audit_findings import Finding, recurrence_of, vector_improved
from aido.checkpoint_request import (
    AuditorAttestation,
    CapUsage,
    CheckAttestation,
    CheckpointRefused,
    CheckpointRequest,
    CheckpointRequestError,
    CheckpointResult,
    CheckpointScopeError,
    LeaseProof,
    Usage,
    aggregate_usage,
    build_checkpoint_request,
    is_usage_outlier,
    request_digest,
    validate_oracle_hashes,
)
from aido.devflow_terminals import TerminalOutcome
from aido.exit_valves import PauseReason, ValveConditions, expiry_terminal, route_exit_valve


@dataclass(frozen=True)
class FixerResult:
    success: bool
    usage: Usage
    refusal_reason: str | None

    def __post_init__(self) -> None:
        if not isinstance(self.success, bool) or not isinstance(self.usage, Usage):
            raise TypeError("fixer result requires a boolean success and real Usage")
        if not self.success and not self.refusal_reason:
            raise ValueError("an unsuccessful fixer result requires its refusal reason")


@dataclass(frozen=True)
class CheckerResult:
    attestations: tuple[CheckAttestation, ...]
    failures: tuple[str, ...]
    unrunnable: bool = False

    def __post_init__(self) -> None:
        if not self.attestations or not all(
            isinstance(item, CheckAttestation) for item in self.attestations
        ):
            raise ValueError("checker result requires per-check attestations")
        if not isinstance(self.failures, tuple) or not all(
            isinstance(item, str) and item for item in self.failures
        ):
            raise ValueError("checker failures must be a tuple of non-empty strings")
        if any(item.exit_code != 0 for item in self.attestations) != bool(self.failures):
            raise ValueError("checker failures must agree with attested exit codes")
        if not isinstance(self.unrunnable, bool):
            raise TypeError("checker unrunnable must be a boolean")

    @property
    def passed(self) -> bool:
        return not self.failures


@dataclass(frozen=True)
class AuditorResult:
    findings: tuple[Finding, ...]
    attestation: AuditorAttestation
    usage: Usage
    unclassified: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.findings, tuple) or not all(
            isinstance(item, Finding) for item in self.findings
        ):
            raise ValueError("auditor findings must be a tuple of Finding values")
        if not isinstance(self.attestation, AuditorAttestation):
            raise TypeError("auditor result requires an AuditorAttestation")
        if not isinstance(self.usage, Usage):
            raise TypeError("auditor result requires real Usage")
        if not isinstance(self.unclassified, bool):
            raise TypeError("auditor unclassified must be a boolean")


@dataclass(frozen=True)
class RoundRecord:
    round: int
    base_sha: str
    head_sha: str | None
    contract_hash: str
    findings: tuple[Finding, ...]
    vector: tuple[int, int, int, int, int, int]
    recurring_fingerprints: tuple[str, ...]
    terminal: TerminalOutcome | None
    staged_tree: str | None
    oracle_hashes: dict[str, str]
    checks: tuple[CheckAttestation, ...]
    auditor: AuditorAttestation
    caps: CapUsage
    lease: LeaseProof
    usage: Usage
    receipt_digest: str | None
    # Absent only on deserialized v1 records; it is never inferred as zero.
    fixer_usage: Usage | None = None
    auditor_usage: Usage | None = None
    usage_outlier: bool = False


def select_terminal(conditions: dict[str, bool]) -> TerminalOutcome | None:
    """Implement the design's fixed precedence table, highest condition first."""
    rules = (
        ("cancelled", TerminalOutcome.CANCELLED),
        ("scope", TerminalOutcome.HALTED_SCOPE),
        ("infrastructure", TerminalOutcome.HALTED_INFRASTRUCTURE),
        ("verifier", TerminalOutcome.FAILED_VERIFIER),
        ("timeout", TerminalOutcome.HALTED_TIMEOUT),
        ("budget", TerminalOutcome.HALTED_BUDGET),
        ("decision", TerminalOutcome.NEEDS_HUMAN_DECISION),
        ("fingerprint", TerminalOutcome.HALTED_FINGERPRINT),
        ("stagnation", TerminalOutcome.HALTED_STAGNATION),
        ("converged", TerminalOutcome.CONVERGED),
    )
    return next((outcome for name, outcome in rules if conditions.get(name)), None)


def _vector(
    findings: tuple[Finding, ...], failing_checks: int, changed_lines: int
) -> tuple[int, int, int, int, int, int]:
    counts = [
        sum(finding.severity.value == name for finding in findings)
        for name in ("CRITICAL", "MAJOR", "MINOR", "COSMETIC")
    ]
    return (*counts, failing_checks, changed_lines)


def _return_annotation(function: Callable[..., Any]) -> object:
    target = function
    if not inspect.isfunction(function) and not inspect.ismethod(function):
        target = function.__call__
    try:
        hints = get_type_hints(target)
    except (NameError, TypeError) as exc:
        raise TypeError("injected callable return annotation could not be resolved") from exc
    return hints.get("return", inspect.Signature.empty)


def _require_evidence_contract(name: str, function: Callable[..., Any], expected: object) -> None:
    if _return_annotation(function) != expected:
        raise TypeError(f"{name} must declare the Phase-B return type {expected!r}")


def _infrastructure(payload: dict[str, Any], reason: str) -> dict[str, Any]:
    return {
        "done": True,
        "payload": {
            **payload,
            "terminal_outcome": TerminalOutcome.HALTED_INFRASTRUCTURE.value,
            "contributing_evidence": [reason],
        },
    }


def _usage_total(fixer: Usage, auditor: Usage) -> Usage:
    return aggregate_usage(fixer, auditor)


def make_audit_round_node(
    contract: AuditContract,
    *,
    base_sha: str,
    contract_hash: str,
    worktree: str | Path,
    lease: LeaseProof,
    fixer: Callable[[str], FixerResult],
    checker: Callable[[], CheckerResult],
    auditor: Callable[[int, tuple[Finding, ...]], AuditorResult],
    checkpoint: Callable[[CheckpointRequest], CheckpointResult],
    changed: Callable[[], tuple[dict[str, tuple[int, int]], int]],
    oracle_ok: Callable[[], dict[str, str]],
    pause_ttl_seconds: float = 86400.0,
    stop_children: Callable[[], None] | None = None,
    clock: Callable[[], float] = time.time,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Build an injected node. Unsafe routes fail before this node is constructed."""
    _require_evidence_contract("fixer", fixer, FixerResult)
    _require_evidence_contract("checker", checker, CheckerResult)
    _require_evidence_contract("auditor", auditor, AuditorResult)
    _require_evidence_contract("checkpoint", checkpoint, CheckpointResult)
    _require_evidence_contract("oracle_ok", oracle_ok, dict[str, str])
    if not isinstance(lease, LeaseProof):
        raise TypeError("lease must be a LeaseProof")
    if not isinstance(pause_ttl_seconds, int | float) or pause_ttl_seconds <= 0:
        raise ValueError("pause_ttl_seconds must be positive")
    if stop_children is not None and not callable(stop_children):
        raise TypeError("stop_children must be callable when supplied")
    captured_oracles = contract.task.knobs.get("oracle_pins", {})
    validate_oracle_hashes(captured_oracles)
    root = Path(worktree).resolve()

    def _pause(
        payload: dict[str, Any],
        prior: list[RoundRecord],
        record: RoundRecord | None,
        reason: PauseReason,
    ) -> dict[str, Any]:
        """Durably suspend only after every resource owned by this node is released."""
        try:
            lease.release()
            if stop_children is not None:
                stop_children()
        except Exception as exc:  # noqa: BLE001 -- an unreleased lease must fail closed
            return _infrastructure(payload, str(exc) or type(exc).__name__)
        paused_payload: dict[str, Any] = {
            **payload,
            "cursor": "PAUSED",
            "pause_reason": reason.value,
            "pause_expires_at": clock() + float(pause_ttl_seconds),
        }
        if record is not None:
            paused_payload["rounds"] = prior + [record]
        return {"payload": paused_payload}

    def _resume_payload(payload: dict[str, Any]) -> dict[str, Any] | None:
        """Consume a human disposition or terminally expire a paused cursor."""
        if payload.get("cursor") not in {"PAUSED", "RESUMING"}:
            return payload
        try:
            reason = PauseReason(payload["pause_reason"])
            expires_at = float(payload["pause_expires_at"])
        except (KeyError, TypeError, ValueError):
            return None
        if clock() >= expires_at:
            return {
                **payload,
                "terminal_outcome": expiry_terminal(reason).value,
                "cursor": "TERMINAL",
            }
        if not isinstance(payload.get("human_disposition"), dict):
            return None
        return {
            **payload,
            "cursor": None,
            "pause_reason": None,
            "pause_expires_at": None,
            "human_disposition": None,
        }

    def node(state: dict[str, Any]) -> dict[str, Any]:
        payload = dict(state.get("payload") or {})
        resumed = _resume_payload(payload)
        if resumed is None:
            return {"payload": payload}
        if resumed.get("cursor") == "TERMINAL":
            return {"done": True, "payload": resumed}
        payload = resumed
        prior: list[RoundRecord] = list(payload.get("rounds") or [])
        number = len(prior) + 1
        files, bytes_changed = changed()
        scope_errors = scope_precheck(contract, files, diff_bytes=bytes_changed)
        recomputed_oracles = oracle_ok()
        try:
            validate_oracle_hashes(recomputed_oracles)
        except (TypeError, ValueError) as exc:
            return _infrastructure(payload, str(exc))
        if recomputed_oracles != captured_oracles:
            mismatches = sorted(
                path
                for path in set(recomputed_oracles) | set(captured_oracles)
                if recomputed_oracles.get(path) != captured_oracles.get(path)
            )
            scope_errors.extend(f"oracle pin mismatch: {path}" for path in mismatches)
        structural_scope_errors = [
            item
            for item in scope_errors
            if "max_files_changed" not in item
            and "max_changed_lines" not in item
            and "max_total_diff_bytes" not in item
        ]
        route = route_exit_valve(
            ValveConditions(
                scope_breach=bool(structural_scope_errors),
            )
        )
        if route.halted:
            return {
                "done": True,
                "payload": {
                    **payload,
                    "terminal_outcome": route.terminal.value,
                    "contributing_evidence": scope_errors,
                },
            }
        # Fix receives every unresolved prior finding, not only the preceding delta.
        open_findings = tuple(
            finding
            for record in prior
            for finding in record.findings
            if finding.disposition.value == "OPEN"
        )
        fix = (
            fixer("\n".join(f"{item.id}: {item.invariant}" for item in open_findings))
            if open_findings
            else FixerResult(True, Usage(0, 0, 0, 0), None)
        )
        if not isinstance(fix, FixerResult):
            return _infrastructure(payload, "fixer returned evidence outside its declared contract")
        if not fix.success:
            return _infrastructure(payload, fix.refusal_reason or "fixer refused")
        checks = checker()
        if not isinstance(checks, CheckerResult):
            return _infrastructure(
                payload, "checker returned evidence outside its declared contract"
            )
        if len(checks.attestations) != len(contract.required_checks):
            return _infrastructure(payload, "checker did not attest every required check")
        if checks.unrunnable:
            return _pause(payload, prior, None, PauseReason.CHECK_UNRUNNABLE)
        if not checks.passed:
            return {
                "done": True,
                "payload": {
                    **payload,
                    "terminal_outcome": TerminalOutcome.FAILED_VERIFIER.value,
                    "check_failures": list(checks.failures),
                },
            }
        try:
            audit = auditor(number, open_findings)
        except Exception as exc:  # noqa: BLE001 -- malformed auditor output must fail closed
            return _infrastructure(payload, str(exc) or type(exc).__name__)
        if not isinstance(audit, AuditorResult):
            return _infrastructure(
                payload, "auditor returned evidence outside its declared contract"
            )
        if not audit.attestation.schema_valid:
            return _infrastructure(payload, "auditor schema validation failed")
        if not audit.attestation.prior_rounds_unchanged:
            return _infrastructure(payload, "auditor changed a prior round")
        findings = audit.findings
        files, bytes_changed = changed()
        changed_lines = sum(sum(value) for value in files.values())
        caps = CapUsage(len(files), changed_lines, bytes_changed)
        usage = _usage_total(fix.usage, audit.usage)
        vector = _vector(findings, 0, changed_lines)
        recurrence = tuple(
            sorted(
                {
                    item.fingerprint
                    for item in findings
                    if recurrence_of(
                        item.fingerprint, [record.findings for record in prior] + [findings]
                    )
                    >= contract.fingerprint_recurrence_halt
                }
            )
        )
        stagnation = len(prior) >= 1 and not vector_improved(tuple(prior[-1].vector), vector)
        scope_errors = scope_precheck(contract, files, diff_bytes=bytes_changed)
        cap_reached = bool(scope_errors) and not any(
            "changed path" in item or "forbidden" in item for item in scope_errors
        )
        new_findings = any(
            item.fingerprint not in {old.fingerprint for record in prior for old in record.findings}
            for item in findings
        )
        route = route_exit_valve(
            ValveConditions(
                scope_breach=bool(scope_errors) and not cap_reached,
                cap_without_progress=bool(recurrence) or stagnation,
                decision_needed=any(
                    item.disposition.value == "NEEDS_DECISION" for item in findings
                ),
                cap_with_progress=cap_reached and new_findings,
                major_unjustified=any(
                    item.severity.value == "MAJOR" and item.disposition.value == "OPEN"
                    for item in findings
                ),
                unclassified=audit.unclassified,
            ),
            cap_terminal=(
                TerminalOutcome.HALTED_FINGERPRINT
                if recurrence
                else TerminalOutcome.HALTED_STAGNATION
                if stagnation
                else TerminalOutcome.HALTED_BUDGET
            ),
        )
        record = RoundRecord(
            round=number,
            base_sha=base_sha,
            head_sha=None,
            contract_hash=contract_hash,
            findings=findings,
            vector=vector,
            recurring_fingerprints=recurrence,
            terminal=route.terminal,
            staged_tree=None,
            oracle_hashes=dict(recomputed_oracles),
            checks=checks.attestations,
            auditor=audit.attestation,
            caps=caps,
            lease=lease,
            usage=usage,
            fixer_usage=fix.usage,
            auditor_usage=audit.usage,
            usage_outlier=is_usage_outlier(fix.usage) or is_usage_outlier(audit.usage),
            receipt_digest=None,
        )
        if route.halted:
            return {
                "done": True,
                "payload": {
                    **payload,
                    "rounds": prior + [record],
                    "terminal_outcome": route.terminal.value,
                    "contributing_evidence": scope_errors,
                },
            }
        conditions = {
            "converged": not findings,
        }
        terminal = select_terminal(conditions)
        record = replace(record, terminal=terminal)
        if terminal is not None and terminal is not TerminalOutcome.CONVERGED:
            return {
                "done": True,
                "payload": {
                    **payload,
                    "rounds": prior + [record],
                    "terminal_outcome": terminal.value,
                },
            }
        if route.paused:
            return _pause(payload, prior, record, route.pause_reason)
        try:
            run_id = state.get("run_id")
            if not isinstance(run_id, str) or not run_id:
                raise CheckpointRequestError("checkpoint state has no run_id")
            request = build_checkpoint_request(
                worktree=root,
                run_id=run_id,
                round_number=number,
                contract_hash=contract_hash,
                allowed_paths=contract.allowed_paths,
                forbidden_surfaces=contract.forbidden_surfaces,
                oracle_hashes=recomputed_oracles,
                checks=checks.attestations,
                auditor=audit.attestation,
                caps=caps,
                lease=lease,
                usage=usage,
                fixer_usage=fix.usage,
                auditor_usage=audit.usage,
            )
        except CheckpointScopeError as exc:
            halted = replace(record, terminal=TerminalOutcome.HALTED_SCOPE)
            return {
                "done": True,
                "payload": {
                    **payload,
                    "rounds": prior + [halted],
                    "terminal_outcome": TerminalOutcome.HALTED_SCOPE.value,
                    "contributing_evidence": [str(exc)],
                },
            }
        except (CheckpointRequestError, TypeError, ValueError) as exc:
            return _infrastructure(payload, str(exc))
        try:
            result = checkpoint(request)
            if not isinstance(result, CheckpointResult):
                raise CheckpointRefused(
                    "checkpoint verifier returned evidence outside its declared contract"
                )
            digest = request_digest(request)
            if result.request_digest != digest:
                raise CheckpointRefused("checkpoint verifier returned the wrong request digest")
            record = replace(
                record,
                head_sha=result.commit_sha,
                staged_tree=request.staged_tree,
                receipt_digest=digest,
            )
        except Exception as exc:  # noqa: BLE001 -- verifier refusal creates no success path
            return _infrastructure(payload, str(exc) or type(exc).__name__)
        return {
            "done": terminal is TerminalOutcome.CONVERGED,
            "payload": {
                **payload,
                "rounds": prior + [record],
                "terminal_outcome": terminal.value if terminal else None,
                "tokens_used": int(payload.get("tokens_used", 0)) + (usage.output_tokens or 0),
            },
        }

    return node
