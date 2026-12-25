"""Regression coverage for the ai-harness promotion-receipt adapter."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from aido.audit_contract import parse_audit_section
from aido.audit_receipt_adapter import (
    AuditReceiptAdapterError,
    build_receipt,
    load_receipt,
    receipt_path,
    write_receipt,
)
from aido.devflow_terminals import TerminalOutcome


def _contract(target: str) -> str:
    return f"""## Goal
When audit starts, it shall finish. Check: `true`
## Exit Criteria
- When audit starts, the system shall finish. Check: `true`
## Audit
```yaml
target: {target}
kind: doc
allowed_paths: [{target}]
forbidden_surfaces: []
required_checks: ["true"]
executor: {{model: test, profile: test}}
auditor: {{model: test, profile: test}}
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
"""


def _alignment(target_digest: str) -> dict[str, object]:
    evidence = [{"kind": "citation", "value": "ask:A001", "source": "record"}]
    return {
        "schema_version": 1,
        "run_id": "run",
        "stage": "implement",
        "transition": "doc-audit->implement",
        "founding_ask_ref_sha256": "2" * 64,
        "subject": {
            "artifact": {"state": "present", "ref": "doc", "sha256": target_digest},
            "next_brief": {"state": "present", "sha256": "3" * 64},
        },
        "reviewer": {"family": "codex", "model": "model", "effort": "high", "persona": "audit"},
        "requirements": [
            {
                "requirement_id": "R1",
                "source_entry": "A001",
                "disposition": "SATISFIED",
                "applicability": "DIRECT",
                "rationale": "covered",
                "evidence": evidence,
                "authority_ref": None,
            }
        ],
        "scope_changes": [],
        "verdict": "ALIGNED",
        "confidence": "high",
        "blocking": False,
        "evidence": evidence,
    }


def test_converged_round_writes_adjacent_promotion_receipt(tmp_path) -> None:
    target = tmp_path / "target.md"
    target.write_text("target\n", encoding="utf-8")
    audit_document = tmp_path / "audit.md"
    audit_document.write_text(_contract("target.md"), encoding="utf-8")
    contract = parse_audit_section(audit_document.read_text(encoding="utf-8"), repo_root=tmp_path)
    digest = __import__("hashlib").sha256(target.read_bytes()).hexdigest()
    alignment = tmp_path / "alignment.json"
    alignment.write_text(json.dumps(_alignment(digest)), encoding="utf-8")

    events = build_receipt(
        audit_document=audit_document,
        repo_root=tmp_path,
        contract=contract,
        rounds=(SimpleNamespace(round=1, findings=(), terminal=TerminalOutcome.CONVERGED),),
        stage="doc-audit",
        alignment_file=alignment,
    )
    path = write_receipt(receipt_path(audit_document), events)

    persisted = load_receipt(path)
    assert [item["kind"] for item in persisted] == [
        "loop-start",
        "audit",
        "terminal",
        "intent-alignment",
        "terminal",
    ]
    assert persisted[-1]["terminal"] == "audit-stabilized"
    assert persisted[1]["scope"]["kind"] == "verify"


def test_receipt_refuses_alignment_not_bound_to_post_audit_target(tmp_path) -> None:
    target = tmp_path / "target.md"
    target.write_text("target\n", encoding="utf-8")
    audit_document = tmp_path / "audit.md"
    audit_document.write_text(_contract("target.md"), encoding="utf-8")
    contract = parse_audit_section(audit_document.read_text(encoding="utf-8"), repo_root=tmp_path)
    alignment = tmp_path / "alignment.json"
    alignment.write_text(json.dumps(_alignment("0" * 64)), encoding="utf-8")

    with pytest.raises(AuditReceiptAdapterError, match="does not bind"):
        build_receipt(
            audit_document=audit_document,
            repo_root=tmp_path,
            contract=contract,
            rounds=(SimpleNamespace(round=1, findings=(), terminal=TerminalOutcome.CONVERGED),),
            stage="doc-audit",
            alignment_file=alignment,
        )
