from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import pytest

import aido.audit_runtime_factory as runtime_factory
from aido.audit_contract import parse_audit_section
from aido.audit_findings import Finding
from aido.audit_round_node import AuditorResult, CheckerResult, FixerResult
from aido.audit_run_manifest import AuditRunManifestV2
from aido.audit_runtime_factory import (
    AuditRuntimeFactoryError,
    FileWorktreeLeaseManager,
    create_initial_runtime,
    load_runtime_for_initial_run,
    load_runtime_for_resume,
    reconstruct_runtime_from_manifest,
)
from aido.checkpoint_request import (
    AuditorAttestation,
    CheckAttestation,
    CheckpointResult,
    LeaseProof,
    Usage,
    request_digest,
)
from aido.cx_attenuation import parse_cx_attenuation_attestation


def _evidence(route: str = "oauth"):
    return parse_cx_attenuation_attestation(
        f'cx-aido-attestation:{{"adapter":"bwrap","policy_version":'
        f'"cx-aido-attenuation/1","result":"pass","route":"{route}"}}\n',
        returncode=0,
    )


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


def _manifest(tmp_path: Path) -> AuditRunManifestV2:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    (repo / "target.md").write_text("target", encoding="utf-8")
    contract = repo / "contract.md"
    contract.write_text(
        """## Goal
When audit starts, it shall finish. Check: `true`
## Exit Criteria
- When audit starts, the system shall finish. Check: `true`
## Audit
```yaml
target: target.md
kind: doc
allowed_paths: [target.md]
forbidden_surfaces: []
required_checks: ["true"]
executor: {model: fixer-model, profile: fixer-profile}
auditor: {model: auditor-model, profile: auditor-profile}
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
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "--no-verify", "-qm", "initial")
    return AuditRunManifestV2.new(
        run_id="run-1",
        worktree=repo,
        contract_path="contract.md",
        base_sha=_git(repo, "rev-parse", "HEAD"),
        contract_hash=hashlib.sha256(contract.read_bytes()).hexdigest(),
        original_oracle_hashes={},
        max_rounds=2,
        pause_ttl_seconds=30,
        checkpoint_authority={"opaque": "authority"},
        cx_attenuation_attestation=_evidence(),
    )


class _DurableCheckpointer:
    is_durable = True


class _Transport:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str]] = []
        self.stopped = 0

    def fixer(self, *, model: str, profile: str, brief: str) -> FixerResult:
        self.calls.append(("fixer", model, profile))
        return FixerResult(True, Usage(0, 0, 0, 0), None)

    def checker(
        self, *, model: str, profile: str, required_checks: tuple[str, ...]
    ) -> CheckerResult:
        self.calls.append(("checker", model, profile))
        return CheckerResult((CheckAttestation("true", "a" * 64, 0, "b" * 64),), ())

    def auditor(
        self, *, model: str, profile: str, round_number: int, findings: tuple[Finding, ...]
    ) -> AuditorResult:
        self.calls.append(("auditor", model, profile))
        return AuditorResult(
            (), AuditorAttestation("target.md", "c" * 64, "d" * 64, True, True), Usage(0, 0, 0, 0)
        )

    def stop_children(self) -> None:
        self.stopped += 1


def _attested_runtime_kwargs() -> dict[str, object]:
    return {
        "attenuation": _evidence(),
        "authority_validator": lambda _authority, **_: {},
    }


def test_factory_restores_routes_acquires_and_releases_new_lease(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    transport = _Transport()
    manager = FileWorktreeLeaseManager(tmp_path / "leases")

    def spend(_authority: object, request, *, worktree: Path) -> CheckpointResult:
        return CheckpointResult(manifest.base_sha, request_digest(request))

    runtime = reconstruct_runtime_from_manifest(
        manifest,
        transport=transport,
        checkpointer=_DurableCheckpointer(),
        lease_manager=manager,
        checkpoint_spender=spend,
        **_attested_runtime_kwargs(),
    )

    result = runtime.node_fn({"run_id": manifest.run_id, "payload": {}})
    assert result["done"] is True
    # After TASK-0 (05f8999b), fixer is skipped on Round 1 when there are no prior open findings
    assert transport.calls == [
        ("checker", "fixer-model", "fixer-profile"),
        ("auditor", "auditor-model", "auditor-profile"),
    ]
    runtime.release()
    runtime.release()
    assert transport.stopped == 1
    assert not list((tmp_path / "leases").glob("*.lock"))


def test_initial_runtime_persists_manifest_before_node_construction(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    runtime = create_initial_runtime(
        manifest,
        transport=_Transport(),
        checkpointer=_DurableCheckpointer(),
        lease_manager=FileWorktreeLeaseManager(tmp_path / "leases"),
        **_attested_runtime_kwargs(),
    )
    runtime.release()


def test_initial_resolver_holds_lease_across_bootstrap_and_node_construction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _manifest(tmp_path)
    root = Path(manifest.worktree)
    contract_path = root / manifest.contract_path
    contract = parse_audit_section(contract_path.read_text(encoding="utf-8"), repo_root=root)
    contract.task.knobs["oracle_pins"] = {"target.md": "ignored-until-captured"}
    lease_directory = tmp_path / "leases"
    phases: list[str] = []

    def record_while_leased(phase: str) -> None:
        assert list(lease_directory.glob("*.lock")), f"lease not held during {phase}"
        phases.append(phase)

    class ObservedContractPath(type(Path())):
        def read_bytes(self) -> bytes:
            record_while_leased("contract")
            return super().read_bytes()

    original_git = runtime_factory._git
    original_oracle_hashes = runtime_factory._oracle_hashes
    original_create_manifest = runtime_factory.create_manifest
    original_make_node = runtime_factory.make_audit_round_node

    def observed_git(repo: Path, *args: str, binary: bool = False) -> str | bytes:
        if args == ("rev-parse", "HEAD^{commit}"):
            record_while_leased("base")
        return original_git(repo, *args, binary=binary)

    def observed_oracle_hashes(repo: Path, expected: dict[str, str]) -> dict[str, str]:
        record_while_leased("oracles")
        return original_oracle_hashes(repo, expected)

    def observed_create_manifest(value: AuditRunManifestV2) -> AuditRunManifestV2:
        record_while_leased("manifest")
        return original_create_manifest(value)

    def observed_make_node(*args: object, **kwargs: object):
        record_while_leased("node")
        return original_make_node(*args, **kwargs)

    monkeypatch.setenv("AIDO_HOME", str(tmp_path / "aido-home"))
    monkeypatch.setattr(runtime_factory, "_git", observed_git)
    monkeypatch.setattr(runtime_factory, "_oracle_hashes", observed_oracle_hashes)
    monkeypatch.setattr(runtime_factory, "create_manifest", observed_create_manifest)
    monkeypatch.setattr(runtime_factory, "make_audit_round_node", observed_make_node)
    monkeypatch.setattr(
        runtime_factory, "validate_checkpoint_authority", lambda _authority, **_: {}
    )
    # `create_initial_runtime`'s own `authority_validator` default parameter is bound to the
    # original `validate_checkpoint_authority` at function-definition time, so the module-level
    # patch above does not reach it (or the `reconstruct_runtime_from_manifest` call it forwards
    # to). Wrap the function itself so the fake validator is injected when the caller (this
    # factory's own `load_runtime_for_initial_run`) does not pass one explicitly.
    original_create_initial_runtime = runtime_factory.create_initial_runtime

    def patched_create_initial_runtime(*args: object, **kwargs: object):
        kwargs.setdefault("authority_validator", lambda _authority, **_: {})
        return original_create_initial_runtime(*args, **kwargs)

    monkeypatch.setattr(runtime_factory, "create_initial_runtime", patched_create_initial_runtime)

    runtime = load_runtime_for_initial_run(
        contract=contract,
        contract_file=ObservedContractPath(contract_path),
        worktree=root,
        run_id="lease-ordered-run",
        max_rounds=1,
        pause_ttl_seconds=1,
        authority={},
        transport=_Transport(),
        checkpointer=_DurableCheckpointer(),
        attenuation=_evidence(),
        lease_manager=FileWorktreeLeaseManager(lease_directory),
    )

    assert phases == ["contract", "base", "oracles", "manifest", "node"]
    assert list(lease_directory.glob("*.lock"))
    runtime.release()
    assert not list(lease_directory.glob("*.lock"))


def test_factory_refuses_ephemeral_checkpointer_before_lease(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)

    with pytest.raises(AuditRuntimeFactoryError, match="durable"):
        reconstruct_runtime_from_manifest(
            manifest,
            transport=_Transport(),
            checkpointer=type("Ephemeral", (), {"is_durable": False})(),
            lease_manager=FileWorktreeLeaseManager(tmp_path / "leases"),
            **_attested_runtime_kwargs(),
        )
    assert not (tmp_path / "leases").exists()


def test_pause_releases_lease_and_stops_children_exactly_once(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)

    class PausingTransport(_Transport):
        def checker(
            self, *, model: str, profile: str, required_checks: tuple[str, ...]
        ) -> CheckerResult:
            return CheckerResult((CheckAttestation("true", "a" * 64, 0, "b" * 64),), (), True)

    transport = PausingTransport()
    manager = FileWorktreeLeaseManager(tmp_path / "leases")
    runtime = reconstruct_runtime_from_manifest(
        manifest,
        transport=transport,
        checkpointer=_DurableCheckpointer(),
        lease_manager=manager,
        **_attested_runtime_kwargs(),
    )
    assert (
        runtime.node_fn({"run_id": manifest.run_id, "payload": {}})["payload"]["cursor"] == "PAUSED"
    )
    runtime.release()
    assert transport.stopped == 1
    assert not list((tmp_path / "leases").glob("*.lock"))


def test_factory_spends_the_persisted_authority_without_minting(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    seen: list[object] = []

    def spend(authority: object, request, *, worktree: Path) -> CheckpointResult:
        seen.append(authority)
        return CheckpointResult(manifest.base_sha, request_digest(request))

    runtime = reconstruct_runtime_from_manifest(
        manifest,
        transport=_Transport(),
        checkpointer=_DurableCheckpointer(),
        lease_manager=FileWorktreeLeaseManager(tmp_path / "leases"),
        checkpoint_spender=spend,
        **_attested_runtime_kwargs(),
    )
    result = runtime.node_fn({"run_id": manifest.run_id, "payload": {}})
    runtime.release()

    assert result["done"] is True
    assert seen == [manifest.checkpoint_authority]


def test_create_initial_runtime_releases_lease_on_manifest_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    manifest = _manifest(tmp_path)
    released: list[bool] = []

    class LeaseManager:
        def acquire(self, *, worktree: Path, run_id: str) -> LeaseProof:
            proof = LeaseProof("lease-2", 1234, 1.0)
            proof.bind_release(lambda: released.append(True))
            return proof

    monkeypatch.setattr(
        "aido.audit_runtime_factory.create_manifest",
        lambda _: (_ for _ in ()).throw(AuditRuntimeFactoryError("manifest failed")),
    )
    with pytest.raises(AuditRuntimeFactoryError, match="manifest failed"):
        create_initial_runtime(
            manifest,
            transport=_Transport(),
            checkpointer=_DurableCheckpointer(),
            lease_manager=LeaseManager(),
            **_attested_runtime_kwargs(),
        )

    assert released == [True]


def test_initial_resolver_refuses_ephemeral_checkpointer_or_missing_authority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _manifest(tmp_path)
    root = Path(manifest.worktree)
    contract = root / manifest.contract_path
    parsed = parse_audit_section(contract.read_text(encoding="utf-8"), repo_root=root)

    with pytest.raises(AuditRuntimeFactoryError, match="checkpoint authority"):
        load_runtime_for_initial_run(
            contract=parsed,
            contract_file=contract,
            worktree=root,
            run_id="new-run",
            max_rounds=1,
            pause_ttl_seconds=1,
            authority=None,
            transport=_Transport(),
            checkpointer=_DurableCheckpointer(),
            attenuation=_evidence(),
        )
    with pytest.raises(AuditRuntimeFactoryError, match="durable"):
        monkeypatch.setattr(
            "aido.audit_runtime_factory.validate_checkpoint_authority", lambda _authority, **_: {}
        )
        load_runtime_for_initial_run(
            contract=parsed,
            contract_file=contract,
            worktree=root,
            run_id="new-run",
            max_rounds=1,
            pause_ttl_seconds=1,
            authority={},
            transport=_Transport(),
            checkpointer=type("Ephemeral", (), {"is_durable": False})(),
            attenuation=_evidence(),
        )


def test_resume_resolver_refuses_invalid_frozen_binding(tmp_path: Path, monkeypatch) -> None:
    manifest = _manifest(tmp_path)
    Path(manifest.worktree, manifest.contract_path).write_text("changed", encoding="utf-8")
    acquired: list[bool] = []

    class LeaseManager:
        def acquire(self, **_: object) -> LeaseProof:
            acquired.append(True)
            raise AssertionError("invalid manifest must not acquire a lease")

    monkeypatch.setattr("aido.audit_runtime_factory.load_manifest", lambda _: manifest)
    with pytest.raises(AuditRuntimeFactoryError, match="cannot reconstruct"):
        load_runtime_for_resume(
            manifest.run_id,
            transport=_Transport(),
            checkpointer=type(
                "Checkpointer", (), {"is_durable": True, "get_tuple": lambda *_: None}
            )(),
            evidence_provider=lambda _: _evidence(),
            lease_manager=LeaseManager(),
        )
    assert acquired == []


def test_resume_resolver_revalidates_frozen_authority_before_reconstruction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _manifest(tmp_path)
    seen: list[dict[str, object]] = []
    monkeypatch.setattr("aido.audit_runtime_factory.load_manifest", lambda _: manifest)

    def validator(_authority: object, **kwargs: object) -> dict[str, object]:
        seen.append(kwargs)
        return {}

    runtime = load_runtime_for_resume(
        manifest.run_id,
        transport=_Transport(),
        checkpointer=type("Checkpointer", (), {"is_durable": True, "get_tuple": lambda *_: None})(),
        evidence_provider=lambda _: _evidence(),
        lease_manager=FileWorktreeLeaseManager(tmp_path / "leases"),
        authority_validator=validator,
    )
    runtime.release()

    assert seen == [
        {
            "run_id": manifest.run_id,
            "repository": str(Path(manifest.worktree).resolve()),
            "worktree": Path(manifest.worktree).resolve(),
            "contract_hash": manifest.contract_hash,
            "max_rounds": manifest.max_rounds,
            "expected_round": 1,
        }
    ]


def test_resume_rejects_stale_attenuation_before_lease(tmp_path: Path, monkeypatch) -> None:
    manifest = _manifest(tmp_path)
    acquired: list[bool] = []

    class LeaseManager:
        def acquire(self, **_: object) -> LeaseProof:
            acquired.append(True)
            raise AssertionError("stale evidence must not acquire a lease")

    monkeypatch.setattr("aido.audit_runtime_factory.load_manifest", lambda _: manifest)
    with pytest.raises(AuditRuntimeFactoryError, match="evidence is stale; start a new run"):
        load_runtime_for_resume(
            manifest.run_id,
            transport=_Transport(),
            checkpointer=type(
                "Checkpointer", (), {"is_durable": True, "get_tuple": lambda *_: None}
            )(),
            evidence_provider=lambda _: _evidence("azure"),
            lease_manager=LeaseManager(),
        )

    assert acquired == []


def test_resume_composition_root_constructs_transport_from_frozen_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.util

    if importlib.util.find_spec("aido.cx_audit_transport") is None:
        pytest.skip("aido.cx_audit_transport is not included in the public distribution")
    manifest = _manifest(tmp_path)
    constructed: list[dict[str, object]] = []
    transport = _Transport()
    monkeypatch.setattr("aido.audit_runtime_factory.load_manifest", lambda _: manifest)
    monkeypatch.setattr(
        "aido.cx_audit_transport.CxAuditTransport",
        lambda **kwargs: constructed.append(kwargs) or transport,
    )

    runtime = load_runtime_for_resume(
        manifest.run_id,
        checkpointer=type("Checkpointer", (), {"is_durable": True, "get_tuple": lambda *_: None})(),
        evidence_provider=lambda _: _evidence(),
        lease_manager=FileWorktreeLeaseManager(tmp_path / "leases"),
        authority_validator=lambda _authority, **_: {},
    )
    runtime.release()

    assert constructed == [
        {
            "worktree": Path(manifest.worktree),
            "audit_document": Path(manifest.worktree) / "target.md",
            "attenuation": manifest.cx_attenuation_attestation,
            "max_tokens_per_turn": 12,
        }
    ]


def test_resume_without_transport_or_default_module_raises_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import builtins

    manifest = _manifest(tmp_path)
    monkeypatch.setattr("aido.audit_runtime_factory.load_manifest", lambda _: manifest)
    real_import = builtins.__import__

    def _block_cx_transport(name, *args, **kwargs):
        if name == "aido.cx_audit_transport":
            raise ImportError("no module named aido.cx_audit_transport")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_cx_transport)
    with pytest.raises(AuditRuntimeFactoryError, match="No default audit transport is installed"):
        load_runtime_for_resume(
            manifest.run_id,
            checkpointer=type(
                "Checkpointer", (), {"is_durable": True, "get_tuple": lambda *_: None}
            )(),
            evidence_provider=lambda _: _evidence(),
            lease_manager=FileWorktreeLeaseManager(tmp_path / "leases"),
            authority_validator=lambda _authority, **_: {},
        )


def test_reconstruction_releases_lease_on_typed_binding_failure(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    released: list[bool] = []

    class LeaseManager:
        def acquire(self, *, worktree: Path, run_id: str) -> LeaseProof:
            proof = LeaseProof("lease-3", 1234, 1.0)
            proof.bind_release(lambda: released.append(True))
            return proof

    transport = _Transport()
    transport.fixer = object()  # type: ignore[method-assign]
    with pytest.raises(AuditRuntimeFactoryError, match="transport cannot be bound"):
        reconstruct_runtime_from_manifest(
            manifest,
            transport=transport,
            checkpointer=_DurableCheckpointer(),
            lease_manager=LeaseManager(),
            **_attested_runtime_kwargs(),
        )
    assert released == [True]
