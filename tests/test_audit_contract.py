from __future__ import annotations

from aido.audit_contract import parse_audit_section, scope_precheck, validate_audit_contract
from aido.cx_attenuation import parse_cx_attenuation_attestation


def _evidence():
    return parse_cx_attenuation_attestation(
        'cx-aido-attestation:{"adapter":"bwrap","policy_version":'
        '"cx-aido-attenuation/1","result":"pass","route":"oauth"}\n',
        returncode=0,
    )


def _contract(target: str) -> str:
    return f"""## Goal
When audit starts, it shall finish. Check: `true`

## Exit Criteria
- When audit starts, the system shall finish. Check: `true`

## Audit
```yaml
target: {target}
kind: doc
allowed_paths: [docs/target.md]
forbidden_surfaces: [.github/**]
required_checks: ["true"]
executor: {{model: codex:implement, profile: high}}
auditor: {{model: cx-audit, profile: high}}
stagnation_rounds: 2
fingerprint_recurrence_halt: 2
max_files_changed: 3
max_changed_lines: 400
max_total_diff_bytes: 65536
max_tokens_per_turn: 12000
sandbox: workspace-write
network: disabled
credentials: absent
authority: local-checkpoint-only
```
"""


def test_validate_contract_refuses_unattested_credential_boundary(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/target.md").write_text("x")
    contract = parse_audit_section(_contract("docs/target.md"), repo_root=tmp_path)
    assert contract.max_rounds == 10
    assert any(
        "attenuation" in item for item in validate_audit_contract(contract, repo_root=tmp_path)
    )
    assert any(
        "attenuation" in item
        for item in validate_audit_contract(contract, repo_root=tmp_path, attenuation=True)  # type: ignore[arg-type]
    )
    assert not validate_audit_contract(contract, repo_root=tmp_path, attenuation=_evidence())


def test_scope_precheck_blocks_forbidden_path_before_dispatch(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/target.md").write_text("x")
    contract = parse_audit_section(_contract("docs/target.md"), repo_root=tmp_path)
    assert scope_precheck(contract, {".github/x.yml": (1, 0)}, diff_bytes=1)
