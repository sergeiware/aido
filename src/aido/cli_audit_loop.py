"""``aido audit-loop`` CLI registration and fail-closed planning surface."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any

from aido.aido_config import AidoConfigError, load_platform_settings
from aido.audit_contract import AuditContractError, parse_audit_section, validate_audit_contract
from aido.audit_receipt_adapter import (
    AuditReceiptAdapterError,
    build_receipt,
    receipt_path,
    write_receipt,
)
from aido.checkpoint_authority import CheckpointAuthorityError, read_checkpoint_authority_file
from aido.cx_attenuation import CxAttenuationError, get_cx_attenuation_evidence
from aido.loop_contract import validate_contract

_VALIDATION_PROTOCOL = "aido-contract-validation/2"


def _validation_protocol(value: str) -> str:
    if value != _VALIDATION_PROTOCOL:
        raise argparse.ArgumentTypeError(
            "unsupported contract-validation protocol; "
            f"supported protocol is {_VALIDATION_PROTOCOL}; run /install-harness on this machine"
        )
    return value


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validator_root(value: str, package: str) -> Path:
    root = Path(value).absolute()
    package_root = root.joinpath("src", *package.split("."))
    if (
        not root.is_dir()
        or not package_root.is_dir()
        or any(path.is_symlink() for path in (package_root, *package_root.parents))
    ):
        raise AuditContractError(f"validator runtime closure root is invalid: {root}")
    return root.resolve(strict=True)


def _require_loaded_package_at(root: Path, name: str, *, optional: bool = False) -> None:
    """The package this interpreter loads must be the one under ``root``.

    An optional package the interpreter does not have is accepted: nothing outside the
    recorded root can be loaded as it. If it is importable it must resolve to ``root``,
    and any other import failure refuses.
    """
    try:
        loaded_file = getattr(importlib.import_module(name), "__file__", None)
    except ModuleNotFoundError as exc:
        if optional and exc.name and (exc.name == name or name.startswith(f"{exc.name}.")):
            return
        raise AuditContractError(
            f"validator runtime closure root {root}: loaded package path unavailable: {exc}"
        ) from exc
    except ImportError as exc:
        raise AuditContractError(
            f"validator runtime closure root {root}: loaded package path unavailable: {exc}"
        ) from exc
    loaded_root = Path(loaded_file).resolve().parent if loaded_file else None
    if loaded_root != root:
        raise AuditContractError(
            f"validator runtime closure root {root}: loaded package path is {loaded_root}"
        )


def _validator_closure_digest(
    aido_root: Path, platform_root: Path | None, platform_module: str | None
) -> str:
    """Derive the complete first-party closure digest recorded by the installer."""
    executable = Path(sys.argv[0])
    if executable.is_symlink():
        raise AuditContractError("validator executable must be a regular file")
    executable = executable.resolve(strict=True)
    packages = [("aido", aido_root / "src" / "aido", False)]
    files = [executable, aido_root / "pyproject.toml"]
    if platform_root is not None and platform_module is not None:
        packages.append(
            (platform_module, platform_root.joinpath("src", *platform_module.split(".")), True)
        )
        files.append(platform_root / "pyproject.toml")
    for name, root, optional in packages:
        if root.is_symlink() or not root.is_dir():
            raise AuditContractError(f"validator runtime closure root is missing: {root}")
        _require_loaded_package_at(root, name, optional=optional)
        for path in sorted(root.rglob("*")):
            if path.is_symlink():
                raise AuditContractError("validator runtime closure contains a symlink")
            if path.is_file() and "__pycache__" not in path.parts:
                files.append(path)
    if any(path.is_symlink() or not path.is_file() for path in files):
        raise AuditContractError("validator runtime closure is invalid")
    closure = {
        "schema_version": 1,
        "files": [{"path": str(path.resolve()), "sha256": _file_digest(path)} for path in files],
    }
    return hashlib.sha256(
        json.dumps(closure, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def cmd_audit_loop_validate_contract(args: Any) -> int:
    """Validate frozen audit-contract bytes without creating any runtime state."""
    try:
        _validation_protocol(args.protocol)
    except argparse.ArgumentTypeError as exc:
        raise SystemExit(f"aido audit-loop validate-contract: {exc}") from exc
    try:
        root = Path(args.worktree).resolve()
        if not root.is_dir():
            raise AuditContractError("worktree must be an existing directory")
        contract = parse_audit_section(sys.stdin.buffer.read().decode("utf-8"), repo_root=root)
        problems = list(validate_contract(contract.task, repo_root=root).problems)
        if (
            contract.network != "disabled"
            or contract.credentials != "absent"
            or contract.authority != "local-checkpoint-only"
        ):
            problems.append(
                "direct audit loop requires network=disabled, credentials=absent, authority=local-checkpoint-only"
            )
        if problems:
            raise AuditContractError("contract validation refused: " + "; ".join(problems))
        aido_root = _validator_root(args.aido_root, "aido")
        settings = load_platform_settings()
        root_env = f"{settings.env_prefix}_ROOT"
        requested_root = args.platform_root or os.environ.get(root_env)
        platform_root = None
        if settings.module:
            if not requested_root:
                raise AuditContractError(
                    f"set --platform-root or {root_env} for the configured platform"
                )
            platform_root = _validator_root(requested_root, settings.module)
        elif requested_root:
            raise AuditContractError(
                "set platform.module in .aido/config.yaml to use a platform root"
            )
        result = {
            "schema_version": _VALIDATION_PROTOCOL,
            "accepted": True,
            "max_rounds": contract.max_rounds,
            "validator_version": _VALIDATION_PROTOCOL,
            "closure_digest": _validator_closure_digest(aido_root, platform_root, settings.module),
            "aido_root": str(aido_root),
            "platform_root": str(platform_root) if platform_root is not None else None,
        }
    except (OSError, UnicodeDecodeError, AuditContractError, AidoConfigError) as exc:
        raise SystemExit(f"aido audit-loop validate-contract: {exc}") from exc
    print(json.dumps(result, sort_keys=True))  # noqa: T201 -- machine-readable protocol response.
    return 0


def _positive_seconds(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("pause TTL must be a positive number") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("pause TTL must be positive")
    return parsed


def _authority_file(value: str) -> str:
    if not value or value.isspace():
        raise argparse.ArgumentTypeError("checkpoint authority file must be a path")
    return value


def cmd_audit_loop_run(args: Any) -> int:
    root = Path(args.worktree).resolve()
    try:
        from aido.audit_ledger import LedgerError, validate_run_ledger

        contract_file = Path(args.contract).resolve(strict=True)
        if not contract_file.is_relative_to(root):
            raise AuditContractError("contract must be inside the selected worktree")
        contract = parse_audit_section(contract_file.read_text(encoding="utf-8"), repo_root=root)
        ledger_path = root / contract.target
        validate_run_ledger(ledger_path)
        authority = read_checkpoint_authority_file(args.checkpoint_authority_file)
        attenuation = get_cx_attenuation_evidence(root)
        problems = validate_audit_contract(contract, repo_root=root, attenuation=attenuation)
    except (
        OSError,
        AuditContractError,
        CheckpointAuthorityError,
        CxAttenuationError,
        LedgerError,
    ) as exc:
        raise SystemExit(f"aido audit-loop run: {exc}") from exc
    print(  # noqa: T201 -- CLI run-plan echo is the required pre-dispatch operator output.
        {
            "target": contract.target,
            "max_rounds": args.max_rounds or contract.max_rounds,
            "executor": contract.executor,
            "auditor": contract.auditor,
            "max_tokens_per_turn": contract.max_tokens_per_turn,
        }
    )
    if problems:
        raise SystemExit(
            "aido audit-loop run refused before dispatch:\n  - " + "\n  - ".join(problems)
        )
    from aido.audit_runtime_factory import AuditRuntimeFactoryError, load_runtime_for_initial_run
    from aido.loop_graph import run_loop

    run_id = args.run_id or uuid.uuid4().hex
    max_rounds = args.max_rounds or contract.max_rounds
    try:
        runtime = load_runtime_for_initial_run(
            contract=contract,
            contract_file=contract_file,
            worktree=root,
            run_id=run_id,
            max_rounds=max_rounds,
            pause_ttl_seconds=args.pause_ttl_seconds,
            authority=authority,
            attenuation=attenuation,
        )
        try:
            final = run_loop(
                runtime.node_fn,
                run_id=run_id,
                max_iterations=max_rounds,
                checkpointer=runtime.checkpointer,
            )
            from aido.audit_ledger import project_run_ledger

            project_run_ledger(
                ledger_path,
                final.get("payload") or {},
                revision=int(final.get("iteration", 0)),
            )
        finally:
            runtime.release()
        events = build_receipt(
            audit_document=contract_file,
            repo_root=root,
            contract=contract,
            rounds=(final.get("payload") or {}).get("rounds") or (),
            stage=args.receipt_stage,
            alignment_file=args.receipt_alignment_file,
        )
        emitted = write_receipt(receipt_path(contract_file), events)
        print({"receipt": str(emitted)})  # noqa: T201 -- durable promotion-state location.
    except (AuditRuntimeFactoryError, AuditReceiptAdapterError) as exc:
        raise SystemExit(f"aido audit-loop run: {exc}") from exc
    return 0


def add_audit_loop_subparser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("audit-loop", help="Run the durable autonomous audit adapter")
    commands = parser.add_subparsers(dest="audit_loop_command", required=True)
    validate_contract_parser = commands.add_parser(
        "validate-contract", help="Validate frozen audit-contract bytes without side effects"
    )
    validate_contract_parser.add_argument("--protocol", required=True, type=_validation_protocol)
    validate_contract_parser.add_argument("--worktree", required=True)
    validate_contract_parser.add_argument("--aido-root", required=True)
    validate_contract_parser.add_argument(
        "--platform-root",
        help="Source checkout for the configured platform package. Defaults to AIDO_PLATFORM_ROOT "
        "with the default platform.env_prefix.",
    )
    validate_contract_parser.set_defaults(func=cmd_audit_loop_validate_contract)
    run = commands.add_parser("run", help="Validate and run a bounded audit loop")
    run.add_argument("--contract", required=True)
    run.add_argument("--worktree", default=".")
    run.add_argument("--run-id")
    run.add_argument("--max-rounds", type=int)
    run.add_argument("--checkpoint-authority-file", required=True, type=_authority_file)
    run.add_argument("--pause-ttl-seconds", type=_positive_seconds, default=86_400)
    run.add_argument("--receipt-stage", choices=("doc-audit", "impl-audit"), required=True)
    run.add_argument(
        "--receipt-alignment-file",
        required=True,
        help="independent alignment payload bound to the post-audit target",
    )
    run.set_defaults(func=cmd_audit_loop_run)
