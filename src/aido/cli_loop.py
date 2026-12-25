"""``aido loop`` CLI — headless durable loop runs + RunTrace inspection (TASK-0 T-1.2/T-1.3).

Two subcommands:

* ``aido loop run "<task>"`` — build the Agent SDK executor (the refuse-to-start
  auth guard fires here) and drive the durable loop spine headless to completion.
  ``--resume <run_id>`` re-enters the same checkpoint thread after a kill.
* ``aido loop trace <run_id>`` — print a run's header, distilled summary, and the
  ordered observation stream from the RunTrace.

Both wire the RunTrace to aido's shared engine (``db_engine.get_engine()`` —
Postgres when ``AIDO_DB_DSN`` is set, per the loop-owned-on-Postgres sequencing).
The command bodies are factored into injectable core functions
(:func:`run_loop_command`, :func:`trace_command`) so they are unit-testable with a
fake runner + in-memory engine, without a live Agent SDK or DB.
"""

from __future__ import annotations

import argparse
import json
import threading
from typing import Any

import structlog

log = structlog.get_logger("aido.cli_loop")
_AUDIT_IMPORT_LOCK = threading.Lock()


def _trace_for(engine: Any | None = None):
    """Build a RunTrace on the shared aido engine (schema ensured)."""
    supplied_engine = engine is not None
    from aido.db_engine import get_engine
    from aido.run_trace import RunTrace, ensure_schema

    engine = engine or get_engine()
    ensure_schema(engine)
    if supplied_engine:
        return RunTrace(engine)
    from aido.analyzer.trigger import enqueue_analyzer_pass

    return RunTrace(engine, terminal_outcome_hook=enqueue_analyzer_pass)


# ---------------------------------------------------------------------------
# `aido loop run`
# ---------------------------------------------------------------------------


def run_loop_command(
    task: str,
    *,
    model: str,
    max_iterations: int,
    run_id: str | None = None,
    engine: Any | None = None,
    checkpointer: Any | None = None,
    runner: Any | None = None,
    health: Any | None = None,
) -> dict[str, Any]:
    """Run (or resume) a durable loop and return its final state.

    Injectable core of ``aido loop run``: ``engine`` / ``checkpointer`` / ``runner``
    default to the live substrate + Agent SDK, or are supplied by tests.

    :raises aido.loop_retention.WriteRefusedError: the substrate write-refusal flag
        is set (disk pressure) — refuse to start before any node runs.
    :raises aido.auth.AuthError: the refuse-to-start auth guard
        (metered-key hazard or missing route) — surfaced before any loop runs.
    """
    from aido.loop_executor import make_agent_sdk_executor
    from aido.loop_graph import run_loop
    from aido.loop_retention import check_write_refusal
    from aido.run_trace import new_run_id

    check_write_refusal(health)  # refuse to start under substrate disk pressure
    trace = _trace_for(engine)
    resuming = run_id is not None
    run_id = run_id or new_run_id()

    # Build the executor first — the auth guard raises here (refuse to start).
    executor = make_agent_sdk_executor(
        model=model,
        trace=trace,
        runner=runner,
    )

    if resuming:
        if trace.get_run(run_id) is None:
            raise ValueError(f"No loop run '{run_id}' to resume.")
        log.info("cli", msg=f"Resuming loop run {run_id} from its last checkpoint…")
    else:
        trace.start_run(
            run_id,
            "loop.run",
            config={"model": model, "max_iterations": max_iterations, "task": task[:500]},
        )
        log.info("cli", msg=f"Loop run {run_id} started (model={model}, max={max_iterations}).")

    final = run_loop(
        executor,
        run_id=run_id,
        max_iterations=max_iterations,
        checkpointer=checkpointer,
        trace=trace,
        initial_payload={"task": task, "prompt": task},
    )

    from aido.devflow_terminals import derive_terminal_lifecycle

    if not final.get("done"):
        final.setdefault("payload", {})["halt_reason"] = "max_iterations"
    status, terminal = derive_terminal_lifecycle(final)
    # distill() writes the event-derived counts (outcome=None); merge the outcome
    # in and let finish_run's summary upsert run last so it is not clobbered.
    summary = trace.distill(run_id)
    summary["outcome"] = terminal.value
    trace.finish_run(run_id, status, summary=summary)
    log.info(
        "cli",
        msg=f"Loop run {run_id} {terminal.value} after {final.get('iteration', 0)} iteration(s).",
    )
    return final


def run_contract_command(
    contract_path: str,
    *,
    cli_overrides: dict[str, Any] | None = None,
    config_defaults: dict[str, Any] | None = None,
    engine: Any | None = None,
    checkpointer: Any | None = None,
    executor: Any | None = None,
    verifier: Any | None = None,
    task_override: str | None = None,
    health: Any | None = None,
    project_root: Any | None = None,
) -> dict[str, Any]:
    """Validate a task contract and run the composed contract loop (T-2.1/T-2.3).

    The contract is validated **before** any node runs — an underspecified contract
    raises :class:`~aido.loop_contract.ContractValidationError`. Knobs resolve with
    the three-layer precedence config-default < contract < CLI override.
    """
    import os
    from pathlib import Path

    from aido.devflow_terminals import TerminalRecorder
    from aido.loop_config import resolve_loop_definition
    from aido.loop_contract import (
        ContractValidationError,
        contract_to_knobs,
        parse_contract,
        validate_contract,
    )
    from aido.loop_retention import check_write_refusal
    from aido.loop_runner import MissingModelRateError, resolve_max_budget_usd, run_contract_loop
    from aido.run_trace import new_run_id

    check_write_refusal(health)  # refuse to start under substrate disk pressure
    contract = parse_contract(Path(contract_path).read_text())
    root = Path(project_root or os.environ.get("AIDO_PROJECT_ROOT") or Path.cwd()).resolve()
    validation = validate_contract(contract, repo_root=root)
    if not validation.ok:
        raise ContractValidationError(validation)  # refuse before executing any node

    definition = resolve_loop_definition(
        task_override or contract.goal,
        config_defaults=config_defaults,
        contract=contract_to_knobs(contract),
        cli_overrides=cli_overrides,
    )
    try:
        resolve_max_budget_usd(definition)
    except MissingModelRateError as error:
        from aido.loop_contract import ContractValidation

        raise ContractValidationError(
            ContractValidation(ok=False, problems=[str(error)])
        ) from error

    trace = _trace_for(engine)
    run_id = new_run_id()
    trace.start_run(
        run_id,
        "loop.contract",
        config={
            "model": definition.model,
            "max_iterations": definition.max_iterations,
            "token_budget": definition.token_budget,
            "gate_policy": definition.gate_policy,
            "verifier_kind": definition.verifier_kind,
            "loop_mode": definition.loop_mode,
            "contract": contract_path,
        },
    )
    log.info(
        "cli",
        msg=f"Contract loop {run_id} started (model={definition.model}, "
        f"verifier={definition.verifier_kind}, gate={definition.gate_policy}).",
    )
    final = run_contract_loop(
        definition,
        run_id=run_id,
        trace=trace,
        checkpointer=checkpointer,
        executor=executor,
        verifier=verifier,
        terminal_recorder=TerminalRecorder(run_id),
        workspace_root=root,
    )
    from aido.devflow_terminals import derive_terminal_lifecycle

    verdict = (final.get("payload") or {}).get("verifier", {}).get("verdict")
    if not final.get("done") and verdict in {None, "gated"}:
        final.setdefault("payload", {})["halt_reason"] = "max_iterations"
    status, terminal = derive_terminal_lifecycle(final)
    summary = trace.distill(run_id)
    summary["outcome"] = terminal.value
    trace.finish_run(run_id, status, summary=summary)
    log.info(
        "cli",
        msg=f"Contract loop {run_id} {terminal.value} (verdict={verdict}) after "
        f"{final.get('iteration', 0)} iteration(s).",
    )
    return final


def cmd_loop_run(args: argparse.Namespace) -> None:
    from aido.auth import AuthError
    from aido.loop_contract import ContractValidationError

    cli_overrides = {
        "model": getattr(args, "model", None),
        "max_iterations": getattr(args, "max_iterations", None),
        "token_budget": getattr(args, "token_budget", None),
        "gate_policy": getattr(args, "gate_policy", None),
    }
    try:
        if getattr(args, "contract", None):
            final = run_contract_command(
                args.contract,
                cli_overrides=cli_overrides,
                task_override=args.task,
            )
        else:
            if not args.task:
                raise SystemExit("aido loop run: a task (or --contract) is required.")
            final = run_loop_command(
                args.task,
                model=args.model or "sonnet",
                max_iterations=args.max_iterations or 10,
                run_id=args.resume,
            )
    except ContractValidationError as exc:
        log.error("cli_error", msg=f"\n[Contract failed the ambiguity gate] {exc}")
        raise SystemExit(1) from None
    except AuthError as exc:
        log.error("cli_error", msg=f"\n[Loop executor refused to start] {exc}")
        raise SystemExit(1) from None

    log.info("cli", msg=f"  run_id: {final.get('run_id')}")
    output = (final.get("payload") or {}).get("last_output")
    if output:
        preview = output if len(output) <= 2000 else output[:2000] + " …[truncated]"
        log.info("cli", msg=f"  last output:\n{preview}")


# ---------------------------------------------------------------------------
# `aido loop trace`
# ---------------------------------------------------------------------------


def trace_command(run_id: str, *, engine: Any | None = None) -> dict[str, Any]:
    """Return a run's header + summary + ordered events (injectable core)."""
    trace = _trace_for(engine)
    run = trace.get_run(run_id)
    if run is None:
        raise ValueError(f"No loop run '{run_id}' found.")
    return {
        "run": run,
        "summary": trace.get_summary(run_id),
        "events": [
            {
                "order": e.dotted_order,
                "obs_type": e.obs_type,
                "name": e.name,
                "attributes": e.attributes,
            }
            for e in trace.get_events(run_id)
        ],
    }


def cmd_loop_trace(args: argparse.Namespace) -> None:
    import json as _json

    data = trace_command(args.run_id)
    if args.json:
        log.info("cli", msg=_json.dumps(data, indent=2, default=str))
        return

    run = data["run"]
    summary = data["summary"] or {}
    log.info("cli", msg=f"Loop run {run.get('run_id')} [{run.get('status')}]")
    log.info("cli", msg=f"  contract: {run.get('contract_name')}")
    log.info("cli", msg=f"  started:  {run.get('started_at')}")
    log.info("cli", msg=f"  finished: {run.get('finished_at')}")
    if summary:
        log.info(
            "cli",
            msg=(
                f"  summary:  outcome={summary.get('outcome')} "
                f"verifier={summary.get('verifier_pass_count', 0)}✓/"
                f"{summary.get('verifier_fail_count', 0)}✗ "
                f"escalations={summary.get('escalation_count', 0)}"
            ),
        )
    log.info("cli", msg=f"  events ({len(data['events'])}):")
    for e in data["events"]:
        log.info("cli", msg=f"    {e['order']}  {e['obs_type']:<18} {e['name']}")


# ---------------------------------------------------------------------------
# `aido audit resume` + `aido audit import-human-disposition`
# ---------------------------------------------------------------------------


def _checkpoint_sha(snapshot: Any) -> str:
    configurable = getattr(snapshot, "config", {}).get("configurable", {})
    checkpoint_id = configurable.get("checkpoint_id")
    if not isinstance(checkpoint_id, str) or not checkpoint_id:
        raise ValueError("audit checkpoint has no checkpoint SHA")
    return checkpoint_id


def import_human_disposition_command(
    run_id: str,
    *,
    disposition: dict[str, Any],
    checkpoint_sha: str,
    node_fn: Any,
    checkpointer: Any,
) -> None:
    """Atomically attach a validated human disposition to the named paused checkpoint."""
    if not isinstance(disposition, dict) or not disposition:
        raise ValueError("human disposition must be a non-empty JSON object")
    if not isinstance(checkpoint_sha, str) or not checkpoint_sha:
        raise ValueError("checkpoint SHA is required")
    from aido.loop_graph import build_loop_graph

    app = build_loop_graph(node_fn, checkpointer=checkpointer)
    config = {"configurable": {"thread_id": run_id}}
    with _AUDIT_IMPORT_LOCK:
        snapshot = app.get_state(config)
        values = getattr(snapshot, "values", None) or {}
        if values.get("run_id") != run_id:
            raise ValueError(f"No compatible audit checkpoint for {run_id!r}")
        if values.get("done"):
            raise ValueError(f"Audit run {run_id!r} is already terminal")
        payload = values.get("payload") or {}
        if payload.get("cursor") != "PAUSED":
            raise ValueError(f"Audit run {run_id!r} is not paused")
        if _checkpoint_sha(snapshot) != checkpoint_sha:
            raise ValueError("checkpoint SHA no longer matches; reload before importing")
        app.update_state(
            snapshot.config,
            {
                "payload": {
                    **payload,
                    "cursor": "RESUMING",
                    "human_disposition": dict(disposition),
                }
            },
            as_node="body",
        )


def resume_audit_command(
    run_id: str, *, node_fn: Any, checkpointer: Any, trace: Any | None = None
) -> dict[str, Any]:
    """Resume a paused audit checkpoint through the durable ``None``-input seam."""
    from aido.loop_graph import resume_loop

    return resume_loop(node_fn, run_id=run_id, checkpointer=checkpointer, trace=trace)


def cmd_audit_resume(args: argparse.Namespace) -> None:
    from aido.audit_runtime_factory import AuditRuntimeFactoryError, load_runtime_for_resume

    try:
        runtime = load_runtime_for_resume(args.run_id)
        try:
            resume_audit_command(
                args.run_id, node_fn=runtime.node_fn, checkpointer=runtime.checkpointer
            )
        finally:
            runtime.release()
    except AuditRuntimeFactoryError as exc:
        raise SystemExit(f"aido audit resume: {exc}") from exc


def cmd_audit_import_human_disposition(args: argparse.Namespace) -> None:
    try:
        disposition = json.loads(args.disposition)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"aido audit import-human-disposition: invalid JSON: {exc}") from exc
    if not isinstance(disposition, dict) or not disposition:
        raise SystemExit("aido audit import-human-disposition: disposition must be a JSON object")
    from aido.audit_runtime_factory import AuditRuntimeFactoryError, load_metadata_runtime

    try:
        node_fn, checkpointer = load_metadata_runtime(args.run_id)
        import_human_disposition_command(
            args.run_id,
            disposition=disposition,
            checkpoint_sha=args.checkpoint_sha,
            node_fn=node_fn,
            checkpointer=checkpointer,
        )
    except (AuditRuntimeFactoryError, ValueError) as exc:
        raise SystemExit(f"aido audit import-human-disposition: {exc}") from exc


# ---------------------------------------------------------------------------
# Subparser registration (called from cli.main())
# ---------------------------------------------------------------------------


def add_loop_subparser(subparsers: Any) -> None:
    """Register the ``loop`` command group on the top-level subparsers."""
    p_loop = subparsers.add_parser("loop", help="Run + inspect durable agentic loops")
    loop_sub = p_loop.add_subparsers(dest="loop_command", required=True)

    p_run = loop_sub.add_parser("run", help="Run a durable loop headless to completion")
    p_run.add_argument(
        "task",
        nargs="?",
        default=None,
        help="The task/prompt the loop executor works on (optional when --contract is given)",
    )
    p_run.add_argument(
        "--contract",
        default=None,
        metavar="PATH",
        help="Run a task-contract file (validated by the ambiguity gate before any node runs)",
    )
    p_run.add_argument(
        "--model",
        default=None,
        help="Model alias/id for the executor (resolved via the registry; default: sonnet)",
    )
    p_run.add_argument(
        "--max-iterations",
        type=int,
        default=None,
        dest="max_iterations",
        help="Maximum loop iterations before stopping (default: 10)",
    )
    p_run.add_argument(
        "--token-budget",
        type=int,
        default=None,
        dest="token_budget",
        help="Hard-stop total output-token budget (halts with partial state when reached)",
    )
    p_run.add_argument(
        "--gate-policy",
        default=None,
        dest="gate_policy",
        choices=["auto", "human-gated"],
        help="Requested gate policy (a weak verifier still forces human-gated)",
    )
    p_run.add_argument(
        "--resume",
        default=None,
        metavar="RUN_ID",
        help="Resume an existing run from its last checkpoint instead of starting fresh",
    )
    p_run.set_defaults(func=cmd_loop_run)

    p_trace = loop_sub.add_parser("trace", help="Print a loop run's trace (header + events)")
    p_trace.add_argument("run_id", help="The run_id to inspect")
    p_trace.add_argument("--json", action="store_true", default=False, help="Emit JSON")
    p_trace.set_defaults(func=cmd_loop_trace)

    p_audit = subparsers.add_parser("audit", help="Resume paused audit checkpoints")
    audit_sub = p_audit.add_subparsers(dest="audit_command", required=True)
    p_audit_resume = audit_sub.add_parser("resume", help="Resume a paused audit run")
    p_audit_resume.add_argument("--run-id", required=True)
    p_audit_resume.set_defaults(func=cmd_audit_resume)
    p_import = audit_sub.add_parser(
        "import-human-disposition", help="Attach a reviewed disposition to a paused audit run"
    )
    p_import.add_argument("--run-id", required=True)
    p_import.add_argument("--checkpoint-sha", required=True)
    p_import.add_argument("--disposition", required=True, help="Validated JSON object")
    p_import.set_defaults(func=cmd_audit_import_human_disposition)
