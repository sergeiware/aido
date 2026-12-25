from __future__ import annotations

import hashlib
import json
import stat
import subprocess
from pathlib import Path

import pytest

from aido.audit_run_manifest import (
    AuditRunManifestError,
    AuditRunManifestV1,
    AuditRunManifestV2,
    create_manifest,
    load_manifest,
    manifest_path,
    validate_manifest_bindings,
)
from aido.cx_attenuation import parse_cx_attenuation_attestation


def _evidence():
    return parse_cx_attenuation_attestation(
        'cx-aido-attestation:{"adapter":"bwrap","policy_version":'
        '"cx-aido-attenuation/1","result":"pass","route":"oauth"}\n',
        returncode=0,
    )


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


def _manifest(tmp_path: Path, run_id: str = "run-1") -> AuditRunManifestV2:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    (repo / "contract.md").write_text("contract", encoding="utf-8")
    (repo / "oracle.txt").write_text("pinned", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "--no-verify", "-qm", "initial")
    return AuditRunManifestV2.new(
        run_id=run_id,
        worktree=repo,
        contract_path="contract.md",
        base_sha=_git(repo, "rev-parse", "HEAD"),
        contract_hash=hashlib.sha256((repo / "contract.md").read_bytes()).hexdigest(),
        original_oracle_hashes={
            "oracle.txt": hashlib.sha256((repo / "oracle.txt").read_bytes()).hexdigest()
        },
        max_rounds=2,
        pause_ttl_seconds=30,
        checkpoint_authority={"token": "secret-value"},
        cx_attenuation_attestation=_evidence(),
    )


def test_create_readback_is_exclusive_owner_only_and_binding_valid(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    persisted = create_manifest(manifest)

    assert load_manifest(manifest.run_id) == persisted
    assert manifest_path(manifest.run_id).name != f"{manifest.run_id}.json"
    assert stat.S_IMODE(manifest_path(manifest.run_id).stat().st_mode) == 0o600
    assert stat.S_IMODE(manifest_path(manifest.run_id).parent.stat().st_mode) == 0o700
    assert validate_manifest_bindings(persisted).name == "contract.md"
    before = manifest_path(manifest.run_id).read_bytes()
    with pytest.raises(AuditRunManifestError, match="already exists"):
        create_manifest(manifest)
    assert manifest_path(manifest.run_id).read_bytes() == before


def test_load_rejects_run_id_path_injection_and_never_leaks_authority(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path, "safe")
    create_manifest(manifest)
    assert manifest_path("../../secret").parent == manifest_path("safe").parent
    assert ".." not in manifest_path("../../secret").name
    path = manifest_path("other")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.write_text('{"checkpoint_authority":"top-secret"}', encoding="utf-8")
    with pytest.raises(AuditRunManifestError) as excinfo:
        load_manifest("other")
    assert "top-secret" not in str(excinfo.value)


def test_binding_rejects_contract_or_oracle_drift(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    create_manifest(manifest)
    root = Path(manifest.worktree)
    (root / "contract.md").write_text("changed", encoding="utf-8")
    with pytest.raises(AuditRunManifestError, match="contract digest mismatch"):
        validate_manifest_bindings(manifest)
    (root / "contract.md").write_text("contract", encoding="utf-8")
    (root / "oracle.txt").write_text("changed", encoding="utf-8")
    with pytest.raises(AuditRunManifestError, match="oracle pin digest mismatch"):
        validate_manifest_bindings(manifest)


def test_load_refuses_legacy_manifest_without_synthesizing_evidence(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    legacy = AuditRunManifestV1.new(
        run_id="legacy",
        worktree=manifest.worktree,
        contract_path=manifest.contract_path,
        base_sha=manifest.base_sha,
        contract_hash=manifest.contract_hash,
        original_oracle_hashes=manifest.original_oracle_hashes,
        max_rounds=manifest.max_rounds,
        pause_ttl_seconds=manifest.pause_ttl_seconds,
        checkpoint_authority=manifest.checkpoint_authority,
    )
    path = manifest_path(legacy.run_id)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.write_text(json.dumps(legacy.__dict__), encoding="utf-8")

    with pytest.raises(AuditRunManifestError, match="evidence missing; start a new run"):
        load_manifest(legacy.run_id)
