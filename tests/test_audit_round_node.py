from __future__ import annotations

import subprocess
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from aido import audit_round_node
from aido.audit_contract import AuditContract, parse_audit_section
from aido.audit_findings import (
    CheckResult,
    Disposition,
    Finding,
    Location,
    NormalizedSymptomEvidence,
    ObservedEffect,
    Severity,
)
from aido.audit_round_node import (
    AuditorResult,
    CheckerResult,
    FixerResult,
    RoundRecord,
    make_audit_round_node,
    select_terminal,
)
from aido.checkpoint_request import (
    AuditorAttestation,
    CapUsage,
    CheckAttestation,
    CheckpointRefused,
    CheckpointRequest,
    CheckpointResult,
    LeaseProof,
    Usage,
    request_digest,
)
from aido.devflow_terminals import TerminalOutcome


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)
    return result.stdout.strip()


def _contract(tmp_path: Path) -> tuple[Path, AuditContract]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    (repo / "target.md").write_text("initial\n", encoding="utf-8")
    _git(repo, "add", "target.md")
    _git(repo, "commit", "--no-verify", "-qm", "initial")
    contract = parse_audit_section(
        """## Goal
When start, it shall end. Check: `true`
## Exit Criteria
- When start, the system shall end. Check: `true`
## Audit
```yaml
target: target.md
kind: doc
allowed_paths: [target.md]
forbidden_surfaces: [.github/**]
required_checks: ["true"]
executor: {model: test, profile: test}
auditor: {model: test, profile: test}
stagnation_rounds: 2
fingerprint_recurrence_halt: 2
max_files_changed: 3
max_changed_lines: 400
max_total_diff_bytes: 65536
max_tokens_per_turn: 12
sandbox: workspace-write
network: disabled
credentials: absent
authority: local-checkpoint-only
```
""",
        repo_root=repo,
    )
    contract.task.knobs["oracle_pins"] = {}
    return repo, contract


def _usage(tokens: int = 3) -> Usage:
    return Usage(tokens, tokens, 0.01, 0.5)


def _check(exit_code: int = 0) -> CheckAttestation:
    return CheckAttestation("true", "a" * 64, exit_code, "b" * 64)


def _auditor_attestation() -> AuditorAttestation:
    return AuditorAttestation("target.md", "c" * 64, "d" * 64, True, True)


def _lease() -> LeaseProof:
    return LeaseProof("lease-1", 1234, 42.5)


def _finding(
    finding_id: str,
    *,
    severity: Severity = Severity.MAJOR,
    disposition: Disposition = Disposition.OPEN,
    fingerprint: str | None = None,
) -> Finding:
    location = Location("target.md", "section")
    evidence = NormalizedSymptomEvidence(
        "must-pass", location, "true", CheckResult.PASS, ObservedEffect.WRONG_OUTPUT
    )
    return Finding(
        "audit-finding/1",
        finding_id,
        severity,
        f"invariant-{finding_id}",
        location,
        "symptom",
        evidence,
        None,
        "wrong-output",
        "1.0.0",
        "evidence",
        disposition,
        fingerprint or f"fp-{finding_id}",
    )


def _prior_record(
    repo: Path,
    number: int,
    findings: tuple[Finding, ...],
    vector: tuple[int, int, int, int, int, int],
) -> RoundRecord:
    return RoundRecord(
        round=number,
        base_sha=_git(repo, "rev-list", "--max-parents=0", "HEAD"),
        head_sha=_git(repo, "rev-parse", "HEAD"),
        contract_hash="e" * 64,
        findings=findings,
        vector=vector,
        recurring_fingerprints=(),
        terminal=None,
        staged_tree=_git(repo, "rev-parse", "HEAD^{tree}"),
        oracle_hashes={},
        checks=(_check(),),
        auditor=_auditor_attestation(),
        caps=CapUsage(1, 1, 1),
        lease=_lease(),
        usage=_usage(),
        receipt_digest="f" * 64,
    )


def _make_node(
    repo: Path,
    contract: AuditContract,
    *,
    findings: tuple[Finding, ...] = (),
    check_exit_code: int = 0,
    fixer_success: bool = True,
    auditor_error: Exception | None = None,
    changed_result: tuple[dict[str, tuple[int, int]], int] | None = None,
    oracle_result: dict[str, str] | None = None,
    check_attestations: tuple[CheckAttestation, ...] | None = None,
    auditor_attestation: AuditorAttestation | None = None,
    checkpoint_impl: Callable[[CheckpointRequest], CheckpointResult] | None = None,
):
    calls: list[str] = []
    captured: dict[str, Any] = {}

    def fixer(brief: str) -> FixerResult:
        calls.append("fix")
        captured["brief"] = brief
        return FixerResult(fixer_success, _usage(2), None if fixer_success else "fix refused")

    def checker() -> CheckerResult:
        calls.append("check")
        attestations = check_attestations or (_check(check_exit_code),)
        failures = () if all(item.exit_code == 0 for item in attestations) else ("bad",)
        return CheckerResult(attestations, failures)

    def auditor(number: int, backlog: tuple[Finding, ...]) -> AuditorResult:
        calls.append("audit")
        captured["audit_number"] = number
        captured["backlog"] = backlog
        if auditor_error is not None:
            raise auditor_error
        return AuditorResult(findings, auditor_attestation or _auditor_attestation(), _usage(1))

    def checkpoint(request: CheckpointRequest) -> CheckpointResult:
        calls.append("checkpoint")
        captured["request"] = request
        if checkpoint_impl is not None:
            return checkpoint_impl(request)
        _git(repo, "commit", "--no-verify", "-qm", "checkpoint")
        return CheckpointResult(_git(repo, "rev-parse", "HEAD"), request_digest(request))

    def changed() -> tuple[dict[str, tuple[int, int]], int]:
        calls.append("changed")
        return changed_result or ({"target.md": (1, 1)}, 8)

    def oracle_ok() -> dict[str, str]:
        calls.append("oracle")
        return {} if oracle_result is None else oracle_result

    node = make_audit_round_node(
        contract,
        base_sha=_git(repo, "rev-parse", "HEAD"),
        contract_hash="e" * 64,
        worktree=repo,
        lease=_lease(),
        fixer=fixer,
        checker=checker,
        auditor=auditor,
        checkpoint=checkpoint,
        changed=changed,
        oracle_ok=oracle_ok,
    )
    return node, calls, captured


def _run(node, prior: list[RoundRecord] | None = None, **payload):
    return node({"run_id": "run-1", "payload": {"rounds": prior or [], **payload}})


def test_scope_precheck_runs_before_fixer(tmp_path: Path) -> None:
    repo, contract = _contract(tmp_path)
    (repo / ".github").mkdir()
    (repo / ".github" / "x").write_text("unsafe\n", encoding="utf-8")
    node, calls, _ = _make_node(repo, contract, changed_result=({".github/x": (1, 0)}, 7))

    out = _run(node)

    assert out["payload"]["terminal_outcome"] == TerminalOutcome.HALTED_SCOPE.value
    assert "fix" not in calls
    assert _git(repo, "rev-list", "--count", "HEAD") == "1"


def test_legacy_token_reservation_does_not_refuse_cx_round(tmp_path: Path) -> None:
    repo, contract = _contract(tmp_path)
    contract.task.knobs["token_budget"] = 15
    node, calls, _ = _make_node(repo, contract)

    _run(node, tokens_used=4)

    assert "audit" in calls
    assert "checkpoint" in calls


def test_oracle_hashes_are_compared_field_by_field_before_dispatch(tmp_path: Path) -> None:
    repo, contract = _contract(tmp_path)
    contract.task.knobs["oracle_pins"] = {
        "target.md": "1" * 64,
        "unchanged.md": "2" * 64,
    }
    node, calls, _ = _make_node(
        repo,
        contract,
        oracle_result={"target.md": "3" * 64, "unchanged.md": "2" * 64},
    )

    out = _run(node)

    assert out["payload"]["terminal_outcome"] == TerminalOutcome.HALTED_SCOPE.value
    assert out["payload"]["contributing_evidence"] == ["oracle pin mismatch: target.md"]
    assert "fix" not in calls


def test_fixer_receives_full_open_backlog(tmp_path: Path) -> None:
    repo, contract = _contract(tmp_path)
    first = _finding("F-1")
    closed = _finding("F-2", disposition=Disposition.FIXED)
    third = _finding("F-3")
    prior = [
        _prior_record(repo, 1, (first, closed), (0, 2, 0, 0, 0, 2)),
        _prior_record(repo, 2, (third,), (0, 1, 0, 0, 0, 1)),
    ]
    (repo / "target.md").write_text("changed\n", encoding="utf-8")
    node, _, captured = _make_node(repo, contract, findings=(_finding("F-4"),))

    _run(node, prior)

    assert captured["brief"] == "F-1: invariant-F-1\nF-3: invariant-F-3"
    assert captured["backlog"] == (first, third)


def test_round_one_without_open_findings_skips_fixer(tmp_path: Path) -> None:
    repo, contract = _contract(tmp_path)
    node, calls, _ = _make_node(repo, contract)

    _run(node)

    assert "fix" not in calls
    assert "audit" in calls


def test_failed_check_never_dispatches_auditor(tmp_path: Path) -> None:
    repo, contract = _contract(tmp_path)
    node, calls, _ = _make_node(repo, contract, check_exit_code=1)

    out = _run(node)

    assert out["payload"]["terminal_outcome"] == TerminalOutcome.FAILED_VERIFIER.value
    assert "audit" not in calls
    assert _git(repo, "rev-list", "--count", "HEAD") == "1"


def test_auditor_exception_fails_closed(tmp_path: Path) -> None:
    repo, contract = _contract(tmp_path)
    node, calls, _ = _make_node(repo, contract, auditor_error=RuntimeError("malformed"))

    out = _run(node)

    assert out["payload"]["terminal_outcome"] == TerminalOutcome.HALTED_INFRASTRUCTURE.value
    assert "checkpoint" not in calls
    assert _git(repo, "rev-list", "--count", "HEAD") == "1"


def test_invalid_auditor_schema_fails_closed_before_checkpoint(tmp_path: Path) -> None:
    repo, contract = _contract(tmp_path)
    invalid = replace(_auditor_attestation(), schema_valid=False)
    node, calls, _ = _make_node(repo, contract, auditor_attestation=invalid)

    out = _run(node)

    assert out["payload"]["terminal_outcome"] == TerminalOutcome.HALTED_INFRASTRUCTURE.value
    assert out["payload"]["contributing_evidence"] == ["auditor schema validation failed"]
    assert "checkpoint" not in calls


def test_fingerprint_recurrence_halts_without_checkpoint(tmp_path: Path) -> None:
    repo, contract = _contract(tmp_path)
    recurring = _finding("F-2", fingerprint="same")
    prior = [_prior_record(repo, 1, (_finding("F-1", fingerprint="same"),), (0, 1, 0, 0, 0, 2))]
    node, calls, _ = _make_node(repo, contract, findings=(recurring,))

    out = _run(node, prior)

    record = out["payload"]["rounds"][-1]
    assert record.terminal is TerminalOutcome.HALTED_FINGERPRINT
    assert record.recurring_fingerprints == ("same",)
    assert "checkpoint" not in calls


def test_stagnation_halts_without_checkpoint(tmp_path: Path) -> None:
    repo, contract = _contract(tmp_path)
    prior = [_prior_record(repo, 1, (_finding("F-1"),), (0, 1, 0, 0, 0, 2))]
    node, calls, _ = _make_node(repo, contract, findings=(_finding("F-2"),))

    out = _run(node, prior)

    assert out["payload"]["rounds"][-1].terminal is TerminalOutcome.HALTED_STAGNATION
    assert "checkpoint" not in calls


def test_convergence_is_checkpointed_and_terminal(tmp_path: Path) -> None:
    repo, contract = _contract(tmp_path)
    (repo / "target.md").write_text("fixed\n", encoding="utf-8")
    node, calls, _ = _make_node(repo, contract)

    out = _run(node)

    assert out["done"] is True
    assert out["payload"]["rounds"][-1].terminal is TerminalOutcome.CONVERGED
    assert calls.count("checkpoint") == 1
    assert _git(repo, "rev-list", "--count", "HEAD") == "2"


def test_terminal_precedence_remains_fixed() -> None:
    assert (
        select_terminal({"converged": True, "fingerprint": True, "scope": True})
        is TerminalOutcome.HALTED_SCOPE
    )
    assert select_terminal({"cancelled": True, "scope": True}) is TerminalOutcome.CANCELLED


@pytest.mark.parametrize(
    "outcome",
    [
        TerminalOutcome.CANCELLED,
        TerminalOutcome.HALTED_SCOPE,
        TerminalOutcome.HALTED_INFRASTRUCTURE,
        TerminalOutcome.FAILED_VERIFIER,
        TerminalOutcome.HALTED_TIMEOUT,
        TerminalOutcome.HALTED_BUDGET,
        TerminalOutcome.NEEDS_HUMAN_DECISION,
        TerminalOutcome.HALTED_FINGERPRINT,
        TerminalOutcome.HALTED_STAGNATION,
    ],
)
def test_r1_through_r9_halts_never_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: TerminalOutcome
) -> None:
    repo, contract = _contract(tmp_path)
    node, calls, _ = _make_node(repo, contract)
    monkeypatch.setattr(audit_round_node, "select_terminal", lambda _conditions: outcome)

    out = _run(node)

    assert out["payload"]["terminal_outcome"] == outcome.value
    assert "checkpoint" not in calls
    assert _git(repo, "rev-list", "--count", "HEAD") == "1"


def test_success_carries_all_evidence_stages_and_records_one_commit(tmp_path: Path) -> None:
    repo, contract = _contract(tmp_path)
    contract = replace(contract, required_checks=("true", "second"))
    contract.task.knobs["oracle_pins"] = {"target.md": "9" * 64}
    (repo / "target.md").write_text("fixed\n", encoding="utf-8")
    second = CheckAttestation("second", "7" * 64, 0, "8" * 64)
    node, calls, captured = _make_node(
        repo,
        contract,
        oracle_result={"target.md": "9" * 64},
        check_attestations=(_check(), second),
    )

    out = _run(node)

    request = captured["request"]
    record = out["payload"]["rounds"][-1]
    assert request.checks == (_check(), second)
    assert request.auditor == _auditor_attestation()
    assert request.oracle_hashes == {"target.md": "9" * 64}
    assert request.lease == _lease()
    assert request.caps == CapUsage(1, 2, 8)
    assert request.usage == Usage(1, 1, 0.01, 0.5)
    assert _git(repo, "show", "--pretty=", "--name-only", "HEAD").strip() == "target.md"
    assert calls.count("checkpoint") == 1
    assert record.head_sha == _git(repo, "rev-parse", "HEAD")
    assert record.staged_tree == request.staged_tree
    assert record.receipt_digest == request_digest(request)
    assert out["payload"]["tokens_used"] == 1


def test_verifier_refusal_halts_without_commit_and_preserves_reason(tmp_path: Path) -> None:
    repo, contract = _contract(tmp_path)
    before = _git(repo, "rev-parse", "HEAD")
    (repo / "target.md").write_text("fixed\n", encoding="utf-8")

    def refuse(_request: CheckpointRequest) -> CheckpointResult:
        raise CheckpointRefused("signature refused")

    node, _, _ = _make_node(repo, contract, checkpoint_impl=refuse)

    out = _run(node)

    assert out["payload"]["terminal_outcome"] == TerminalOutcome.HALTED_INFRASTRUCTURE.value
    assert out["payload"]["contributing_evidence"] == ["signature refused"]
    assert _git(repo, "rev-parse", "HEAD") == before


def test_hidden_outside_path_halts_scope_before_request(tmp_path: Path) -> None:
    repo, contract = _contract(tmp_path)
    before = _git(repo, "rev-parse", "HEAD")
    (repo / "target.md").write_text("fixed\n", encoding="utf-8")
    (repo / "outside.txt").write_text("hidden\n", encoding="utf-8")
    node, calls, captured = _make_node(repo, contract)

    out = _run(node)

    assert out["payload"]["terminal_outcome"] == TerminalOutcome.HALTED_SCOPE.value
    assert "request" not in captured
    assert "checkpoint" not in calls
    assert _git(repo, "diff", "--cached", "--name-only") == ""
    assert _git(repo, "rev-parse", "HEAD") == before


def _valid_construction_args(repo: Path, contract: AuditContract) -> dict[str, Any]:
    def fixer(_brief: str) -> FixerResult:
        return FixerResult(True, _usage(), None)

    def checker() -> CheckerResult:
        return CheckerResult((_check(),), ())

    def auditor(_number: int, _backlog: tuple[Finding, ...]) -> AuditorResult:
        return AuditorResult((), _auditor_attestation(), _usage())

    def checkpoint(request: CheckpointRequest) -> CheckpointResult:
        return CheckpointResult("a" * 40, request_digest(request))

    def changed() -> tuple[dict[str, tuple[int, int]], int]:
        return {}, 0

    def oracle_ok() -> dict[str, str]:
        return {}

    return {
        "contract": contract,
        "base_sha": "a" * 40,
        "contract_hash": "e" * 64,
        "worktree": repo,
        "lease": _lease(),
        "fixer": fixer,
        "checker": checker,
        "auditor": auditor,
        "checkpoint": checkpoint,
        "changed": changed,
        "oracle_ok": oracle_ok,
    }


def _legacy_fixer(_brief: str) -> dict[str, Any]:
    return {"success": True}


def _legacy_checker() -> tuple[bool, list[str]]:
    return True, []


def _legacy_auditor(_number: int, _backlog: tuple[Finding, ...]) -> tuple[Finding, ...]:
    return ()


def _legacy_checkpoint(_record: RoundRecord) -> str:
    return "sha"


def _legacy_oracle() -> bool:
    return True


def _unannotated_checker():
    return True, []


@pytest.mark.parametrize(
    ("name", "legacy"),
    [
        ("fixer", _legacy_fixer),
        ("checker", _legacy_checker),
        ("auditor", _legacy_auditor),
        ("checkpoint", _legacy_checkpoint),
        ("oracle_ok", _legacy_oracle),
        ("checker", _unannotated_checker),
    ],
)
def test_legacy_return_shapes_raise_at_node_construction(
    tmp_path: Path, name: str, legacy: Callable[..., Any]
) -> None:
    repo, contract = _contract(tmp_path)
    kwargs = _valid_construction_args(repo, contract)
    kwargs[name] = legacy

    with pytest.raises(TypeError, match=name):
        make_audit_round_node(**kwargs)


def test_callable_that_lies_about_new_shape_fails_closed_at_runtime(tmp_path: Path) -> None:
    repo, contract = _contract(tmp_path)
    kwargs = _valid_construction_args(repo, contract)

    def lying_checker() -> CheckerResult:
        return (True, [])  # type: ignore[return-value]

    kwargs["checker"] = lying_checker
    node = make_audit_round_node(**kwargs)

    out = _run(node)

    assert out["payload"]["terminal_outcome"] == TerminalOutcome.HALTED_INFRASTRUCTURE.value
    assert out["payload"]["contributing_evidence"] == [
        "checker returned evidence outside its declared contract"
    ]


def test_round_node_refuses_failed_checkpoint_or_actor_contract(tmp_path: Path) -> None:
    repo, contract = _contract(tmp_path)
    failed_checker, _, _ = _make_node(repo, contract, check_exit_code=1)

    failed_actor = _run(failed_checker)
    assert failed_actor["payload"]["terminal_outcome"] == TerminalOutcome.FAILED_VERIFIER.value
    assert failed_actor["done"] is True

    def refuse(_: CheckpointRequest) -> CheckpointResult:
        raise CheckpointRefused("authority refused")

    refused_checkpoint, _, _ = _make_node(repo, contract, checkpoint_impl=refuse)
    refused = _run(refused_checkpoint)
    assert refused["payload"]["terminal_outcome"] == TerminalOutcome.HALTED_INFRASTRUCTURE.value
    assert refused["done"] is True
