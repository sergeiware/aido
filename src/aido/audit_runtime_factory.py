"""Reconstruct an audit node around immutable bootstrap state."""

from __future__ import annotations

import hashlib
import os
import subprocess
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from aido.audit_contract import AuditContract, parse_audit_section
from aido.audit_findings import Finding
from aido.audit_round_node import (
    AuditorResult,
    CheckerResult,
    FixerResult,
    make_audit_round_node,
)
from aido.audit_run_manifest import (
    AuditRunManifestError,
    AuditRunManifestV2,
    create_manifest,
    load_manifest,
    validate_manifest_bindings,
)
from aido.checkpoint_authority import (
    CheckpointAuthorityError,
    canonical_repository,
    validate_checkpoint_authority,
)
from aido.checkpoint_request import (
    CheckpointRequest,
    CheckpointRequestError,
    CheckpointResult,
    LeaseProof,
    spend_checkpoint_request,
)
from aido.cx_attenuation import (
    CxAttenuationAttestation,
    CxAttenuationError,
    get_cx_attenuation_evidence,
)


class AuditRuntimeFactoryError(RuntimeError):
    """Runtime construction was refused before a model can be dispatched."""


class BoundedAuditTransport(Protocol):
    """Evidence-producing transport used by the factory and focused tests."""

    def fixer(self, *, model: str, profile: str, brief: str) -> FixerResult: ...

    def checker(
        self, *, model: str, profile: str, required_checks: tuple[str, ...]
    ) -> CheckerResult: ...

    def auditor(
        self, *, model: str, profile: str, round_number: int, findings: tuple[Finding, ...]
    ) -> AuditorResult: ...

    def stop_children(self) -> None: ...


class WorktreeLeaseManager(Protocol):
    def acquire(self, *, worktree: Path, run_id: str) -> LeaseProof: ...


class FileWorktreeLeaseManager:
    """Exclusive owner-private leases, with the release bound into ``LeaseProof``."""

    def __init__(self, directory: str | Path | None = None) -> None:
        home = Path(os.environ.get("AIDO_HOME") or (Path.home() / ".aido"))
        self.directory = Path(directory) if directory is not None else home / "audit-leases"

    def acquire(self, *, worktree: Path, run_id: str) -> LeaseProof:
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self.directory, 0o700)
        name = hashlib.sha256(str(worktree.resolve()).encode()).hexdigest()
        path = self.directory / f"{name}.lock"
        lease_id = uuid.uuid4().hex
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError as exc:
            raise AuditRuntimeFactoryError(
                f"worktree already has an active audit lease: {worktree}"
            ) from exc
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(lease_id)
            stream.flush()
            os.fsync(stream.fileno())
        proof = LeaseProof(lease_id, os.getpid(), time.time())

        def release() -> None:
            try:
                if path.read_text(encoding="utf-8") == lease_id:
                    path.unlink(missing_ok=True)
            except OSError as exc:
                raise AuditRuntimeFactoryError("could not release audit worktree lease") from exc

        proof.bind_release(release)
        return proof


def require_durable_checkpointer(checkpointer: Any) -> Any:
    """Reject the explicit ephemeral LangGraph fallback before graph construction."""
    if checkpointer is None or type(checkpointer).__name__ == "MemorySaver":
        raise AuditRuntimeFactoryError("audit runtime requires a durable Postgres checkpointer")
    if getattr(checkpointer, "is_durable", True) is False:
        raise AuditRuntimeFactoryError("audit runtime requires a durable checkpointer")
    return checkpointer


def _git(root: Path, *args: str, binary: bool = False) -> str | bytes:
    result = subprocess.run(
        ["git", *args], cwd=root, capture_output=True, check=False, text=not binary
    )
    if result.returncode:
        raise AuditRuntimeFactoryError(f"git {' '.join(args)} failed for {root}")
    return result.stdout


def _changed(root: Path, base_sha: str) -> tuple[dict[str, tuple[int, int]], int]:
    raw = _git(root, "diff", "--numstat", "--no-renames", base_sha, binary=True)
    changed: dict[str, tuple[int, int]] = {}
    for line in bytes(raw).splitlines():
        added, deleted, path = line.split(b"\t", 2)
        if added == b"-" or deleted == b"-":
            raise AuditRuntimeFactoryError("git diff returned a binary change without line counts")
        changed[path.decode("utf-8")] = (int(added), int(deleted))
    untracked = bytes(_git(root, "ls-files", "--others", "--exclude-standard", "-z", binary=True))
    for encoded in untracked.split(b"\0"):
        if not encoded:
            continue
        relative = encoded.decode("utf-8")
        content = (root / relative).read_bytes()
        changed[relative] = (content.count(b"\n") + bool(content), 0)
    diff = bytes(_git(root, "diff", "--binary", base_sha, binary=True))
    return changed, len(diff) + sum(
        (root / path).stat().st_size
        for path in changed
        if (root / path).is_file()
        and path
        not in {line.decode("utf-8").split("\t", 2)[-1] for line in bytes(raw).splitlines()}
    )


def _oracle_hashes(root: Path, expected: dict[str, str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for relative in expected:
        artifact = root / relative
        try:
            result[relative] = hashlib.sha256(artifact.read_bytes()).hexdigest()
        except OSError as exc:
            raise AuditRuntimeFactoryError(f"cannot hash original oracle pin: {relative}") from exc
    return result


@dataclass
class AuditRuntime:
    node_fn: Callable[[dict[str, Any]], dict[str, Any]]
    checkpointer: Any
    lease: LeaseProof
    _stop_children: Callable[[], None]
    _released: bool = False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        try:
            self.lease.release()
        except CheckpointRequestError:
            # The node releases this proof itself before a durable pause.
            pass
        finally:
            self._stop_children()


def reconstruct_runtime(
    run_id: str,
    *,
    transport: BoundedAuditTransport | None = None,
    checkpointer: Any,
    lease_manager: WorktreeLeaseManager | None = None,
    checkpoint_spender: Callable[..., CheckpointResult] = spend_checkpoint_request,
    evidence_provider: Callable[[str | Path], CxAttenuationAttestation] | None = None,
    expected_round: int = 1,
    authority_validator: Callable[..., dict[str, Any]] = validate_checkpoint_authority,
) -> AuditRuntime:
    """Load/verify a manifest, then acquire one new lease and construct its node."""
    try:
        manifest = load_manifest(run_id)
        contract_path = validate_manifest_bindings(manifest)
        attenuation = (evidence_provider or get_cx_attenuation_evidence)(manifest.worktree)
        _require_matching_attenuation(manifest, attenuation)
    except CxAttenuationError as exc:
        raise AuditRuntimeFactoryError(
            "credential-attenuation evidence absent; start a new run"
        ) from exc
    except AuditRunManifestError as exc:
        raise AuditRuntimeFactoryError(str(exc)) from exc
    return reconstruct_runtime_from_manifest(
        manifest,
        contract_path=contract_path,
        transport=transport,
        checkpointer=checkpointer,
        lease_manager=lease_manager,
        checkpoint_spender=checkpoint_spender,
        attenuation=attenuation,
        expected_round=expected_round,
        authority_validator=authority_validator,
    )


def _require_matching_attenuation(
    manifest: AuditRunManifestV2, attenuation: CxAttenuationAttestation
) -> None:
    if not isinstance(attenuation, CxAttenuationAttestation):
        raise AuditRuntimeFactoryError("credential-attenuation evidence is absent")
    if attenuation.canonical_json() != manifest.cx_attenuation_attestation.canonical_json():
        raise AuditRuntimeFactoryError("credential-attenuation evidence is stale; start a new run")


def reconstruct_runtime_from_manifest(
    manifest: AuditRunManifestV2,
    *,
    contract_path: Path | None = None,
    transport: BoundedAuditTransport | None = None,
    checkpointer: Any,
    lease_manager: WorktreeLeaseManager | None = None,
    checkpoint_spender: Callable[..., CheckpointResult] = spend_checkpoint_request,
    attenuation: CxAttenuationAttestation,
    expected_round: int = 1,
    existing_lease: LeaseProof | None = None,
    authority_validator: Callable[..., dict[str, Any]] = validate_checkpoint_authority,
) -> AuditRuntime:
    """Construct from already-loaded bootstrap state (the initial-run factory seam)."""
    _require_matching_attenuation(manifest, attenuation)
    checkpointer = require_durable_checkpointer(checkpointer)
    try:
        contract_file = contract_path or validate_manifest_bindings(manifest)
        root = Path(manifest.worktree).resolve()
        contract = parse_audit_section(contract_file.read_text(encoding="utf-8"), repo_root=root)
        repository = canonical_repository(root)
        authority_validator(
            manifest.checkpoint_authority,
            run_id=manifest.run_id,
            repository=repository,
            worktree=root,
            contract_hash=manifest.contract_hash,
            max_rounds=manifest.max_rounds,
            expected_round=expected_round,
        )
    except (AuditRunManifestError, CheckpointAuthorityError, OSError, ValueError) as exc:
        raise AuditRuntimeFactoryError(
            "cannot reconstruct audit contract from its manifest binding"
        ) from exc
    contract.task.knobs["oracle_pins"] = dict(manifest.original_oracle_hashes)
    if transport is None:
        try:
            from aido.cx_audit_transport import CxAuditTransport
        except ImportError as exc:
            raise AuditRuntimeFactoryError(
                "No default audit transport is installed; pass an explicit transport "
                "or configure a supported audit transport."
            ) from exc

        transport = CxAuditTransport(
            worktree=root,
            audit_document=root / contract.target,
            attenuation=attenuation,
            max_tokens_per_turn=contract.max_tokens_per_turn,
        )
    manager = lease_manager or FileWorktreeLeaseManager()
    lease = existing_lease or manager.acquire(worktree=root, run_id=manifest.run_id)
    children_stopped = False

    def stop_children_once() -> None:
        nonlocal children_stopped
        if not children_stopped:
            children_stopped = True
            transport.stop_children()

    try:
        if not all(
            callable(getattr(transport, name, None))
            for name in ("fixer", "checker", "auditor", "stop_children")
        ):
            raise AuditRuntimeFactoryError("transport cannot be bound to the audit runtime")

        def fixer(brief: str) -> FixerResult:
            value = transport.fixer(
                model=contract.executor["model"], profile=contract.executor["profile"], brief=brief
            )
            if not isinstance(value, FixerResult):
                raise AuditRuntimeFactoryError("transport fixer returned incomplete evidence")
            return value

        def checker() -> CheckerResult:
            value = transport.checker(
                model=contract.executor["model"],
                profile=contract.executor["profile"],
                required_checks=contract.required_checks,
            )
            if not isinstance(value, CheckerResult):
                raise AuditRuntimeFactoryError("transport checker returned incomplete evidence")
            return value

        def auditor(round_number: int, findings: tuple[Finding, ...]) -> AuditorResult:
            value = transport.auditor(
                model=contract.auditor["model"],
                profile=contract.auditor["profile"],
                round_number=round_number,
                findings=findings,
            )
            if not isinstance(value, AuditorResult):
                raise AuditRuntimeFactoryError("transport auditor returned incomplete evidence")
            return value

        def checkpoint(request: CheckpointRequest) -> CheckpointResult:
            return checkpoint_spender(manifest.checkpoint_authority, request, worktree=root)

        def changed() -> tuple[dict[str, tuple[int, int]], int]:
            return _changed(root, manifest.base_sha)

        def oracle_ok() -> dict[str, str]:
            return _oracle_hashes(root, manifest.original_oracle_hashes)

        node = make_audit_round_node(
            contract,
            base_sha=manifest.base_sha,
            contract_hash=manifest.contract_hash,
            worktree=root,
            lease=lease,
            fixer=fixer,
            checker=checker,
            auditor=auditor,
            checkpoint=checkpoint,
            changed=changed,
            oracle_ok=oracle_ok,
            pause_ttl_seconds=manifest.pause_ttl_seconds,
            stop_children=stop_children_once,
        )
    except Exception:
        try:
            lease.release()
        finally:
            stop_children_once()
        raise
    return AuditRuntime(node, checkpointer, lease, stop_children_once)


def create_initial_runtime(
    manifest: AuditRunManifestV2,
    *,
    transport: BoundedAuditTransport | None = None,
    checkpointer: Any,
    lease_manager: WorktreeLeaseManager | None = None,
    checkpoint_spender: Callable[..., CheckpointResult] = spend_checkpoint_request,
    lease: LeaseProof | None = None,
    attenuation: CxAttenuationAttestation,
    authority_validator: Callable[..., dict[str, Any]] = validate_checkpoint_authority,
) -> AuditRuntime:
    """Persist bootstrap state before constructing the first executable audit node."""
    _require_matching_attenuation(manifest, attenuation)
    release_on_failure = lease is None
    if lease is None:
        lease = (lease_manager or FileWorktreeLeaseManager()).acquire(
            worktree=Path(manifest.worktree), run_id=manifest.run_id
        )
    try:
        persisted = create_manifest(manifest)
        return reconstruct_runtime_from_manifest(
            persisted,
            transport=transport,
            checkpointer=checkpointer,
            lease_manager=lease_manager,
            checkpoint_spender=checkpoint_spender,
            attenuation=attenuation,
            existing_lease=lease,
            authority_validator=authority_validator,
        )
    except Exception:
        # The bootstrap facts below must be captured while this lease is held.  D-12
        # remains pending because the design has not authorized a new ordering decision.
        if release_on_failure:
            lease.release()
        raise


def load_metadata_runtime(
    run_id: str, *, checkpointer: Any | None = None
) -> tuple[Callable[[dict[str, Any]], dict[str, Any]], Any]:
    """Load only manifest/checkpoint state for metadata-only human disposition import."""
    try:
        load_manifest(run_id)
    except AuditRunManifestError as exc:
        raise AuditRuntimeFactoryError(str(exc)) from exc
    if checkpointer is None:
        from aido.graphs import _get_checkpointer

        checkpointer = _get_checkpointer()
    require_durable_checkpointer(checkpointer)

    def metadata_node(_: dict[str, Any]) -> dict[str, Any]:
        raise AuditRuntimeFactoryError("metadata-only audit runtime cannot execute a round")

    return metadata_node, checkpointer


def _next_uncheckpointed_round(checkpointer: Any, run_id: str) -> int:
    """Derive the next round solely from the durable LangGraph checkpoint cursor."""
    try:
        record = checkpointer.get_tuple({"configurable": {"thread_id": run_id}})
    except (AttributeError, OSError, ValueError) as exc:
        raise AuditRuntimeFactoryError("cannot read durable audit checkpoint cursor") from exc
    if record is None:
        return 1
    checkpoint = getattr(record, "checkpoint", None)
    channels = checkpoint.get("channel_values") if isinstance(checkpoint, dict) else None
    payload = channels.get("payload") if isinstance(channels, dict) else None
    rounds = payload.get("rounds") if isinstance(payload, dict) else None
    if not isinstance(rounds, list):
        raise AuditRuntimeFactoryError("durable audit checkpoint cursor is invalid")
    for number, item in enumerate(rounds, start=1):
        recorded_round = (
            item.get("round") if isinstance(item, dict) else getattr(item, "round", None)
        )
        if recorded_round != number:
            raise AuditRuntimeFactoryError("durable audit checkpoint cursor is invalid")
    return len(rounds) + 1


def load_runtime_for_resume(
    run_id: str,
    *,
    transport: BoundedAuditTransport | None = None,
    checkpointer: Any | None = None,
    evidence_provider: Callable[[str | Path], CxAttenuationAttestation] | None = None,
    lease_manager: WorktreeLeaseManager | None = None,
    checkpoint_spender: Callable[..., CheckpointResult] = spend_checkpoint_request,
    authority_validator: Callable[..., dict[str, Any]] = validate_checkpoint_authority,
) -> AuditRuntime:
    """Reconstruct a fresh process from immutable manifest and durable cursor state."""
    if checkpointer is None:
        from aido.graphs import _get_checkpointer

        checkpointer = _get_checkpointer()
    require_durable_checkpointer(checkpointer)
    try:
        manifest = load_manifest(run_id)
        contract_path = validate_manifest_bindings(manifest)
        attenuation = (evidence_provider or get_cx_attenuation_evidence)(manifest.worktree)
        _require_matching_attenuation(manifest, attenuation)
        expected_round = _next_uncheckpointed_round(checkpointer, run_id)
    except CxAttenuationError as exc:
        raise AuditRuntimeFactoryError(
            "credential-attenuation evidence absent; start a new run"
        ) from exc
    except (AuditRunManifestError, OSError, ValueError) as exc:
        raise AuditRuntimeFactoryError("cannot reconstruct audit runtime for resume") from exc
    if expected_round > manifest.max_rounds:
        raise AuditRuntimeFactoryError(
            "durable audit checkpoint cursor exceeds frozen maximum rounds"
        )
    return reconstruct_runtime_from_manifest(
        manifest,
        contract_path=contract_path,
        transport=transport,
        checkpointer=checkpointer,
        lease_manager=lease_manager,
        checkpoint_spender=checkpoint_spender,
        attenuation=attenuation,
        expected_round=expected_round,
        authority_validator=authority_validator,
    )


def load_runtime_for_initial_run(
    *,
    contract: AuditContract,
    contract_file: Path,
    worktree: Path,
    run_id: str,
    max_rounds: int,
    pause_ttl_seconds: float,
    authority: object,
    transport: BoundedAuditTransport | None = None,
    checkpointer: Any | None = None,
    attenuation: CxAttenuationAttestation | None = None,
    lease_manager: WorktreeLeaseManager | None = None,
) -> AuditRuntime:
    """Acquire the worktree lease, then capture and bind initial bootstrap facts."""
    root = worktree.resolve()
    lease: LeaseProof | None = None

    def release_lease_after_failure() -> None:
        if lease is None:
            return
        try:
            lease.release()
        except CheckpointRequestError:
            # Node construction owns failure cleanup after the lease is handed off.
            pass

    try:
        if contract_file.resolve() != contract_file or not contract_file.is_relative_to(root):
            raise AuditRuntimeFactoryError("contract path is not canonical and worktree-relative")
        if not isinstance(max_rounds, int) or max_rounds < 1 or max_rounds > contract.max_rounds:
            raise AuditRuntimeFactoryError("max rounds is invalid")
        if not isinstance(pause_ttl_seconds, int | float) or pause_ttl_seconds <= 0:
            raise AuditRuntimeFactoryError("pause TTL is invalid")
        if authority is None:
            raise AuditRuntimeFactoryError("checkpoint authority is required")
        if not isinstance(attenuation, CxAttenuationAttestation):
            raise AuditRuntimeFactoryError("cx credential attenuation is not verified")
        if checkpointer is None:
            from aido.graphs import _get_checkpointer

            checkpointer = _get_checkpointer()
        require_durable_checkpointer(checkpointer)
        lease = (lease_manager or FileWorktreeLeaseManager()).acquire(worktree=root, run_id=run_id)
        contract_hash = hashlib.sha256(contract_file.read_bytes()).hexdigest()
        repository = canonical_repository(root)
        validate_checkpoint_authority(
            authority,
            run_id=run_id,
            repository=repository,
            worktree=root,
            contract_hash=contract_hash,
            max_rounds=max_rounds,
            expected_round=1,
        )
        base_sha = str(_git(root, "rev-parse", "HEAD^{commit}")).strip()
        oracle_hashes = _oracle_hashes(root, contract.task.knobs.get("oracle_pins", {}))
        manifest = AuditRunManifestV2.new(
            run_id=run_id,
            worktree=root,
            contract_path=contract_file.relative_to(root),
            base_sha=base_sha,
            contract_hash=contract_hash,
            original_oracle_hashes=oracle_hashes,
            max_rounds=max_rounds,
            pause_ttl_seconds=float(pause_ttl_seconds),
            checkpoint_authority=authority,
            cx_attenuation_attestation=attenuation,
        )
        return create_initial_runtime(
            manifest,
            transport=transport,
            checkpointer=checkpointer,
            lease_manager=lease_manager,
            lease=lease,
            attenuation=attenuation,
        )
    except (CheckpointAuthorityError, AuditRunManifestError, OSError, ValueError) as exc:
        release_lease_after_failure()
        raise AuditRuntimeFactoryError("cannot construct initial audit runtime") from exc
    except Exception:
        release_lease_after_failure()
        raise
