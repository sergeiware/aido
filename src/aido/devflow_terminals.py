"""Closed terminal taxonomy and durable summary seam for Phase 1 devflow runs."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, ClassVar


class TerminalOutcome(str, Enum):
    SUCCEEDED = "succeeded"
    NEEDS_HUMAN = "needs_human"
    FAILED_VERIFIER = "failed_verifier"
    FAILED_REVIEWER = "failed_reviewer"
    HALTED_BUDGET = "halted_budget"
    HALTED_TIMEOUT = "halted_timeout"
    HALTED_STAGNATION = "halted_stagnation"
    HALTED_SCOPE = "halted_scope"
    CANCELLED = "cancelled"
    CONVERGED = "converged"
    HALTED_FINGERPRINT = "halted_fingerprint"
    HALTED_INFRASTRUCTURE = "halted_infrastructure"
    NEEDS_HUMAN_DECISION = "needs_human_decision"


@dataclass(frozen=True)
class RunSummary:
    """The durable evidence package emitted for exactly one terminal outcome."""

    run_id: str
    outcome: TerminalOutcome
    resolved_models: dict[str, str | None] = field(default_factory=dict)
    config_hash: str | None = None
    stages: list[dict[str, Any]] = field(default_factory=list)
    actors: list[dict[str, Any]] = field(default_factory=list)
    decisions: list[dict[str, Any]] = field(default_factory=list)
    findings: list[dict[str, Any]] = field(default_factory=list)
    side_effects: list[dict[str, Any]] = field(default_factory=list)
    budgets: dict[str, Any] = field(default_factory=dict)
    partial_evidence: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "outcome": self.outcome.value}


class TerminalAlreadyRecordedError(RuntimeError):
    """A run has one terminal; a second terminal is a programming error."""


def derive_terminal_lifecycle(final: Mapping[str, Any]) -> tuple[str, TerminalOutcome]:
    """Map a stopped loop state to its durable status and single terminal outcome.

    Only recorded evidence decides the outcome. ``succeeded`` needs a passing verifier
    verdict, so a ``done`` flag with no verdict (an agent's own completion claim) is
    ``needs_human``, and so is a ``gated`` verdict. ``halted_budget`` needs a recorded
    cap, so a stop with no verdict, no halt reason and no ``done`` flag is
    ``halted_infrastructure``: the engine stopped without saying why.
    """
    payload = final.get("payload") or {}
    explicit = payload.get("terminal_outcome")
    if explicit is not None:
        outcome = TerminalOutcome(explicit)
    else:
        halt_reason = payload.get("halt_reason")
        verdict = (payload.get("verifier") or {}).get("verdict")
        if halt_reason in {"token_budget", "sdk_budget", "cost_budget", "max_iterations"}:
            outcome = TerminalOutcome.HALTED_BUDGET
        elif halt_reason in {"wall_clock", "stage_timeout"}:
            outcome = TerminalOutcome.HALTED_TIMEOUT
        elif verdict in {"fail", "error"}:
            outcome = TerminalOutcome.FAILED_VERIFIER
        elif verdict == "pass":
            outcome = TerminalOutcome.SUCCEEDED
        elif verdict == "gated" or final.get("done"):
            outcome = TerminalOutcome.NEEDS_HUMAN
        else:
            outcome = TerminalOutcome.HALTED_INFRASTRUCTURE
    if outcome in {TerminalOutcome.SUCCEEDED, TerminalOutcome.CONVERGED}:
        return "completed", outcome
    if outcome in {TerminalOutcome.FAILED_VERIFIER, TerminalOutcome.FAILED_REVIEWER}:
        return "failed", outcome
    return "halted", outcome


def render_run_summary(summary: RunSummary) -> str:
    """Render a stable, complete summary artifact payload."""
    return json.dumps(summary.as_dict(), indent=2, sort_keys=True) + "\n"


class TerminalRecorder:
    """The sole Phase-1 recording seam; it allows one outcome per run."""

    _lock = threading.Lock()
    _recorded: ClassVar[dict[str, TerminalOutcome]] = {}

    def __init__(
        self,
        run_id: str,
        artifact_path: str | Path | None = None,
        *,
        store_dir: str | Path | None = None,
    ) -> None:
        if not run_id:
            raise ValueError("TerminalRecorder requires a non-empty run_id")
        self._run_id = run_id
        self._summary: RunSummary | None = None
        self._artifact_path = Path(artifact_path) if artifact_path is not None else None
        if store_dir is not None:
            self._store_dir = Path(store_dir)
        elif self._artifact_path is not None:
            self._store_dir = self._artifact_path.parent / ".terminal-store"
        else:
            data_dir = Path(os.environ.get("AIDO_DATA_DIR", Path.home() / ".aido"))
            self._store_dir = data_dir / "devflow-terminals"

    @property
    def _claim_path(self) -> Path:
        digest = hashlib.sha256(self._run_id.encode()).hexdigest()
        return self._store_dir / f"{digest}.json"

    @property
    def summary(self) -> RunSummary | None:
        return self._summary

    def record(
        self,
        outcome: TerminalOutcome,
        *,
        stages: Iterable[Mapping[str, Any]] = (),
        actors: Iterable[Mapping[str, Any]] = (),
        decisions: Iterable[Mapping[str, Any]] = (),
        findings: Iterable[Mapping[str, Any]] = (),
        side_effects: Iterable[Mapping[str, Any]] = (),
        budgets: Mapping[str, Any] | None = None,
        partial_evidence: Mapping[str, Any] | None = None,
        resolved_models: Mapping[str, str | None] | None = None,
        config_hash: str | None = None,
    ) -> RunSummary:
        with self._lock:
            prior = self._recorded.get(self._run_id)
            if prior is not None:
                raise TerminalAlreadyRecordedError(
                    f"devflow run {self._run_id!r} already recorded {prior.value!r}"
                )
            summary = RunSummary(
                run_id=self._run_id,
                outcome=outcome,
                resolved_models=dict(resolved_models or {}),
                config_hash=config_hash,
                stages=[dict(item) for item in stages],
                actors=[dict(item) for item in actors],
                decisions=[dict(item) for item in decisions],
                findings=[dict(item) for item in findings],
                side_effects=[dict(item) for item in side_effects],
                budgets=dict(budgets or {}),
                partial_evidence=dict(partial_evidence or {}),
            )
            self._store_dir.mkdir(parents=True, exist_ok=True)
            claim_path = self._claim_path
            temporary_claim: Path | None = None
            try:
                with NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=self._store_dir,
                    prefix=".terminal-",
                    delete=False,
                ) as claim:
                    temporary_claim = Path(claim.name)
                    claim.write(render_run_summary(summary))
                    claim.flush()
                    os.fsync(claim.fileno())
                # link(2) is the filesystem compare-and-set: it atomically
                # publishes the complete record only if run_id is unclaimed.
                os.link(temporary_claim, claim_path)
            except FileExistsError as error:
                raise TerminalAlreadyRecordedError(
                    f"devflow run {self._run_id!r} already has a durable terminal"
                ) from error
            finally:
                if temporary_claim is not None:
                    temporary_claim.unlink(missing_ok=True)
            if self._artifact_path is not None:
                self._artifact_path.parent.mkdir(parents=True, exist_ok=True)
                temporary = self._artifact_path.with_suffix(self._artifact_path.suffix + ".tmp")
                temporary.write_text(render_run_summary(summary))
                temporary.replace(self._artifact_path)
            self._recorded[self._run_id] = outcome
            self._summary = summary
        return summary


def terminal_for_cap(cap: str) -> TerminalOutcome:
    """Map the cap categories defined by D-10 to their terminal outcomes."""
    if cap in {"round", "token", "cost", "budget"}:
        return TerminalOutcome.HALTED_BUDGET
    if cap in {"wall_time", "timeout", "stage_timeout"}:
        return TerminalOutcome.HALTED_TIMEOUT
    raise ValueError(f"unknown cap {cap!r}")


def record_reviewer_output(
    outputs: Iterable[str], recorder: TerminalRecorder, *, max_infrastructure_retries: int
) -> TerminalOutcome | None:
    """Fail closed after bounded malformed reviewer responses; never infer approval."""
    if max_infrastructure_retries < 0:
        raise ValueError("max_infrastructure_retries must be >= 0")
    attempts = 0
    for output in outputs:
        if attempts > max_infrastructure_retries:
            break
        attempts += 1
        try:
            parsed = json.loads(output)
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(parsed, dict) or parsed.get("verdict") not in {"approved", "rework"}:
            continue
        # A valid reviewer opinion routes work in Phase 2. It is deliberately
        # not a terminal (and in particular is never an inferred success).
        return None
    recorder.record(
        TerminalOutcome.FAILED_REVIEWER,
        partial_evidence={"reviewer_attempts": attempts, "reason": "invalid structured output"},
    )
    return TerminalOutcome.FAILED_REVIEWER
