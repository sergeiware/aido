"""Verifier-tier node + autonomy binding (TASK-0 T-2.2, D-4).

Autonomy is bound to the *strength of the oracle* that verifies exit-criteria — the
empirically-confirmed weak-oracle rule:

* **Tier 1 — deterministic** (a command whose exit code is ground truth: tests,
  lint, typecheck, a verifier script) ⇒ the loop may progress **autonomously** to
  the merge boundary.
* **Tier 2 — agent-authored tests** and **Tier 3 — LLM-judge** are *weak* oracles
  (the agent can write a test that passes trivially; a same-family judge rubber-
  stamps its own work) ⇒ the loop is **forced to human-gated**, regardless of the
  contract's requested autonomy. For Tier-3, a *cross-family* judge is
  preferred over a same-family one.

Tier-1 also carries an **oracle-integrity** guard: the pinned oracle inputs (test
files, lint/type configs, the verifier script) are hashed and compared to the
contract-recorded hashes at verification time. A mismatch means the agent mutated
its own oracle — the check fails, records the pin diff as evidence, and routes to
the human gate rather than trusting a Tier-1 pass against a moved goalpost.

Every verifier check records a typed ``verifier`` observation (tier + verdict) and
the resulting ``autonomy_decision`` into the RunTrace.
"""

from __future__ import annotations

import hashlib
import os
import shlex
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from aido.auth import CallTarget, Operation
from aido.backends.turn import TurnRequest
from aido.dispatch import AuthorizedInvoke
from aido.families import Family, resolve_family

# verifier_kind → tier number.
TIER_BY_KIND: dict[str, int] = {
    "deterministic": 1,
    "agent_tests": 2,
    "llm_judge": 3,
    "none": 0,
}


@dataclass
class VerifierResult:
    """The outcome of a verifier check on a loop iteration."""

    tier: int
    verdict: str  # "pass" | "fail" | "gated"
    gate_policy: str  # resolved policy after the autonomy binding
    reason: str
    evidence: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Autonomy binding (D-4) — pure
# ---------------------------------------------------------------------------


def decide_autonomy(verifier_kind: str, requested_policy: str) -> tuple[str, str]:
    """Bind autonomy to the verifier's oracle strength. Returns (policy, reason).

    Deterministic Tier-1 honours the requested policy (auto allowed); every weaker
    oracle is forced to ``human-gated`` no matter what the contract asked for.
    """
    if verifier_kind == "deterministic":
        return requested_policy, "Tier-1 deterministic verifier permits autonomous progression"
    return (
        "human-gated",
        f"weak oracle ({verifier_kind or 'none'}) forces the human gate (D-4)",
    )


def prefer_cross_family_judge(configured_judges: list[str], executor_family: Family) -> str | None:
    """Pick a Tier-3 judge model, preferring a family different from the executor's.

    TASK-0: a same-family judge tends to rubber-stamp same-family output, so a
    cross-family judge is preferred when one is configured. Falls back to the first
    configured judge (with a note recorded by the caller) when all share the
    executor's family. Returns None when no judge is configured.
    """
    if not configured_judges:
        return None
    cross = [judge for judge in configured_judges if resolve_family(judge) is not executor_family]
    return cross[0] if cross else configured_judges[0]


# ---------------------------------------------------------------------------
# Oracle-pin integrity (Tier-1) — pure-ish (reads files)
# ---------------------------------------------------------------------------


def hash_file(path: str) -> str | None:
    """Return the SHA-256 of a file's bytes, or None if it cannot be read."""
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def check_oracle_pins(pins: dict[str, str], *, root: str | None = None) -> tuple[bool, list[dict]]:
    """Compare recorded oracle-input hashes to the current on-disk hashes.

    :param pins: mapping of file path → contract-recorded SHA-256.
    :param root: optional base dir to resolve relative pin paths against.
    :returns: ``(ok, mismatches)`` — ``ok`` is True only when every pinned file's
        current hash matches its recorded hash. Each mismatch is
        ``{"path", "expected", "actual"}`` (``actual=None`` = missing/unreadable).
    """
    mismatches: list[dict] = []
    for path, expected in pins.items():
        resolved = os.path.join(root, path) if root else path
        actual = hash_file(resolved)
        if actual != expected:
            mismatches.append({"path": path, "expected": expected, "actual": actual})
    return (not mismatches), mismatches


# ---------------------------------------------------------------------------
# Deterministic verifier execution
# ---------------------------------------------------------------------------

#: Runs a deterministic verifier command → (exit_code, stdout, stderr).
CommandRunner = Callable[[str], "tuple[int, str, str]"]


def _subprocess_runner(command: str) -> tuple[int, str, str]:
    """Default CommandRunner: run the command (no shell) and capture output."""
    cwd = os.environ.get("AIDO_PROJECT_ROOT") or None
    proc = subprocess.run(
        shlex.split(command),
        capture_output=True,
        text=True,
        cwd=cwd,
        timeout=int(os.environ.get("AIDO_VERIFIER_TIMEOUT_S", "600")),
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr


def run_deterministic_verifier(
    command: str, *, runner: CommandRunner | None = None
) -> tuple[bool, dict]:
    """Run a Tier-1 deterministic verifier command. Returns (passed, evidence)."""
    runner = runner or _subprocess_runner
    exit_code, stdout, stderr = runner(command)
    evidence = {
        "command": command,
        "exit_code": exit_code,
        "stdout_tail": (stdout or "")[-1000:],
        "stderr_tail": (stderr or "")[-1000:],
    }
    return exit_code == 0, evidence


def run_deterministic_verifiers(
    commands: list[str], *, runner: CommandRunner | None = None
) -> tuple[bool, dict]:
    """Run all per-criterion bindings, retaining evidence through the first failure."""
    checks: list[dict] = []
    for command in commands:
        passed, evidence = run_deterministic_verifier(command, runner=runner)
        checks.append(evidence)
        if not passed:
            return False, {"checks": checks}
    return True, {"checks": checks}


# ---------------------------------------------------------------------------
# The verifier node
# ---------------------------------------------------------------------------


def make_verifier_node(
    definition: Any,
    *,
    trace: Any | None = None,
    oracle_pins: dict[str, str] | None = None,
    oracle_root: str | None = None,
    command_runner: CommandRunner | None = None,
    invoke: AuthorizedInvoke | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Build a verifier node bound to a :class:`~aido.loop_config.LoopDefinition`.

    The returned node runs the tier-appropriate check, records the ``verifier`` +
    ``autonomy_decision`` observations, and returns ``{"verifier": VerifierResult-as-dict}``
    for the loop to route on. Tier-1 enforces oracle-pin integrity before trusting
    a pass; weaker tiers are recorded but always routed to the human gate.
    """
    kind = definition.verifier_kind
    tier = TIER_BY_KIND.get(kind, 0)
    oracle_pins = oracle_pins or getattr(definition, "oracle_pins", None)
    oracle_root = oracle_root or getattr(definition, "oracle_root", None)

    if kind == "llm_judge" and invoke is None:
        from aido.dispatch import build_authorized_invoke, build_dispatcher

        invoke = build_authorized_invoke(build_dispatcher())

    def _verifier(state: dict[str, Any]) -> dict[str, Any]:
        run_id = state.get("run_id")
        policy, reason = decide_autonomy(kind, definition.gate_policy)

        # Tier-1 oracle-integrity gate: a mutated oracle can never pass as Tier-1.
        if tier == 1 and oracle_pins:
            ok, mismatches = check_oracle_pins(oracle_pins, root=oracle_root)
            if not ok:
                result = VerifierResult(
                    tier=1,
                    verdict="fail",
                    gate_policy="human-gated",
                    reason="oracle-pin mismatch: verifier inputs changed since the contract pinned them",
                    evidence={"oracle_pin_mismatches": mismatches},
                )
                _record(
                    trace, run_id, result, autonomy_reason="oracle-integrity failure → human gate"
                )
                return {"verifier": _asdict(result)}

        if tier == 1:
            commands = getattr(definition, "verifier_commands", None) or [
                definition.verifier_command or ""
            ]
            passed, evidence = run_deterministic_verifiers(commands, runner=command_runner)
            result = VerifierResult(
                tier=1,
                verdict="pass" if passed else "fail",
                gate_policy=policy,
                reason=reason,
                evidence=evidence,
            )
        elif kind == "llm_judge":
            assert invoke is not None
            family, model = _verifier_target(definition)
            try:
                response = invoke(
                    CallTarget(family, Operation.GENERAL, model, "messages"),
                    TurnRequest(
                        "Judge whether the loop output satisfies its task. "
                        "Return exactly PASS or FAIL.\n\n"
                        f"Task: {definition.task}\n"
                        f"Output: {(state.get('payload') or {}).get('last_output', '')}",
                        model,
                    ),
                )
            except Exception as error:  # noqa: BLE001 -- authorization failures are verifier failures
                result = _verifier_family_failure(tier, policy, family, str(error))
            else:
                if not response.success:
                    result = _verifier_family_failure(
                        tier, policy, family, response.error or "unknown verifier error"
                    )
                else:
                    verdict = "pass" if response.content.strip().lower() == "pass" else "fail"
                    result = VerifierResult(
                        tier=tier,
                        verdict=verdict,
                        gate_policy=policy,
                        reason=reason,
                        evidence={"verifier_family": family.value, "verifier_model": model},
                    )
        else:
            # Weak oracle (agent tests / none): recorded, always gated.
            result = VerifierResult(
                tier=tier,
                verdict="gated",
                gate_policy="human-gated",
                reason=reason,
                evidence={"verifier_kind": kind},
            )

        _record(trace, run_id, result, autonomy_reason=reason)
        return {"verifier": _asdict(result)}

    return _verifier


def _verifier_target(definition: Any) -> tuple[Family, str]:
    named_family = getattr(definition, "verifier_family", None)
    configured_model = getattr(definition, "verifier_model", None)
    family = (
        Family(named_family)
        if named_family
        else resolve_family(configured_model or definition.model)
    )
    defaults = {Family.CLAUDE: "sonnet", Family.GEMINI: "flash", Family.CODEX: "codex:review"}
    return family, configured_model or defaults[family]


def _verifier_family_failure(tier: int, policy: str, family: Family, error: str) -> VerifierResult:
    return VerifierResult(
        tier=tier,
        verdict="error",
        gate_policy=policy,
        reason=f"verifier-family failure ({family.value}): {error}",
        evidence={"verifier_family": family.value, "error": error},
    )


def _asdict(result: VerifierResult) -> dict[str, Any]:
    return {
        "tier": result.tier,
        "verdict": result.verdict,
        "gate_policy": result.gate_policy,
        "reason": result.reason,
        "evidence": result.evidence,
    }


def _record(
    trace: Any, run_id: str | None, result: VerifierResult, *, autonomy_reason: str
) -> None:
    if trace is None or not run_id:
        return
    trace.append(
        run_id,
        "verifier",
        f"tier-{result.tier}:{result.verdict}",
        attributes={"tier": result.tier, "verdict": result.verdict, **result.evidence},
    )
    trace.append(
        run_id,
        "autonomy_decision",
        result.gate_policy,
        attributes={"gate_policy": result.gate_policy, "reason": autonomy_reason},
    )
