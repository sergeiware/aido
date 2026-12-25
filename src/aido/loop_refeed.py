"""Re-feed (Ralph) loop mode with verifier-decided typed exits (TASK-0 T-2.5).

A contract selects this mode with ``loop_mode: refeed``. Each iteration re-feeds one prompt
to a fresh executor turn, then runs the contract's verifier through the shared
:func:`aido.loop_runner.make_iteration_node`, which also owns the token, cost and
wall-clock caps. The state file, not the transcript, carries plan and progress between
turns.

The loop ends only in a typed terminal, recorded as ``payload["terminal_outcome"]``:

* ``succeeded``: the verifier passed for that iteration. A completion promise in the output
  is a hint recorded as ``promise_seen``; it never ends the loop.
* ``needs_human``: the agent reported ``BLOCKED: <reason>``, the agent changed a pinned
  state-file field, or the verifier forced the human gate (a weak oracle or a mutated
  oracle).
* ``failed_verifier``: the verifier itself errored.
* ``halted_stagnation``: the working tree did not change for ``stagnation_iterations``
  consecutive iterations, or the same verifier error fingerprint repeated that many times.
* ``halted_budget`` / ``halted_timeout``: the iteration, token or cost cap, or a deadline.

Every iteration appends an ``iteration`` RunTrace event and one ``transition`` event per
move through :data:`REFEED_TRANSITIONS`; a move outside that table raises.

The state file may pin fields the agent must not edit (``state_file_pins``). A pin is the
digest of every occurrence of that key anywhere in the JSON document, taken when the
contract loads and checked after every turn.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

from aido.loop_config import LoopDefinition

NodeFn = Callable[[dict[str, Any]], dict[str, Any]]

REFEED_TRANSITIONS: dict[str, frozenset[str]] = {
    "iterating": frozenset({"verifying", "needs_human", "halted_budget", "halted_timeout"}),
    "verifying": frozenset(
        {
            "iterating",
            "succeeded",
            "needs_human",
            "failed_verifier",
            "halted_stagnation",
            "halted_budget",
            "halted_timeout",
        }
    ),
}

_BLOCKED_RE = re.compile(r"^[ \t]*BLOCKED:[ \t]*(\S[^\n]*?)[ \t]*$", re.MULTILINE)
_DURATION_RE = re.compile(r"\b\d+(?:\.\d+)?m?s\b")
_ADDRESS_RE = re.compile(r"\b0x[0-9a-f]+\b")
_REDIRECTING_GIT_VARS = frozenset(
    {
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_COMMON_DIR",
        "GIT_PREFIX",
    }
)


class StateFileError(ValueError):
    """The state file cannot be read as JSON, so its pinned fields cannot be checked."""


def _occurrences(node: Any, name: str, path: str = "") -> Iterator[list[Any]]:
    if isinstance(node, dict):
        for key, value in node.items():
            child = f"{path}/{key}"
            if key == name:
                yield [child, value]
            yield from _occurrences(value, name, child)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _occurrences(value, name, f"{path}/{index}")


def pinned_field_digests(path: str | Path, fields: Iterable[str]) -> dict[str, str | None]:
    """Digest every occurrence of each named key in a JSON state file.

    A field with no occurrence maps to ``None``.

    :raises StateFileError: the file is missing or is not valid JSON.
    """
    try:
        document = json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        raise StateFileError(f"state_file is not readable JSON: {path}: {error}") from error
    digests: dict[str, str | None] = {}
    for name in fields:
        found = list(_occurrences(document, name))
        digests[name] = (
            hashlib.sha256(
                json.dumps(found, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            if found
            else None
        )
    return digests


def blocked_reason(output: str) -> str | None:
    """Return the reason of the first ``BLOCKED: <reason>`` line, or ``None``."""
    match = _BLOCKED_RE.search(output or "")
    return match.group(1) if match else None


def build_refeed_prompt(definition: LoopDefinition) -> str:
    """The prompt every re-feed turn receives: the task plus the loop's protocol."""
    lines = [
        definition.task,
        "",
        "Loop protocol (aido re-feed mode):",
        (
            "- Each turn starts with a fresh context. After your turn a verifier runs, and"
            " only its verdict ends the loop as done."
        ),
    ]
    if definition.state_file:
        lines.append(
            f"- Your plan and progress ledger is {definition.state_file}. Read it first and"
            " update it before you end your turn."
        )
        if definition.state_file_pins:
            lines.append(
                "- Never change these fields in the ledger: "
                + ", ".join(definition.state_file_pins)
                + "."
            )
    lines.append(
        "- If you cannot continue without a human (a missing credential, an approval or a"
        " decision), reply with one line `BLOCKED: <reason>` and stop."
    )
    if definition.completion_promise:
        lines.append(
            f"- When you believe the task is complete, include {definition.completion_promise}"
            " in your reply. It is a hint; the verifier decides."
        )
    return "\n".join(lines)


def _git(root: Path, *args: str) -> bytes | None:
    env = {k: v for k, v in os.environ.items() if k not in _REDIRECTING_GIT_VARS}
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            env=env,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return proc.stdout if proc.returncode == 0 else None


def _content_digest(path: Path) -> bytes:
    try:
        return hashlib.sha256(path.read_bytes()).digest()
    except OSError:
        return b"absent"


def workspace_fingerprint(root: str | Path | None, *, extra: Iterable[str] = ()) -> str | None:
    """Digest the working tree at ``root``: HEAD, status, and changed files' contents.

    ``extra`` paths (the state file, which may be git-ignored) are hashed too. Returns
    ``None`` when ``root`` is not a readable git work tree, so no-progress is unknown
    rather than assumed.
    """
    if root is None:
        return None
    root = Path(root)
    status = _git(root, "status", "--porcelain=v1", "-z", "--untracked-files=all")
    if status is None:
        return None
    head = _git(root, "rev-parse", "--verify", "-q", "HEAD") or b""
    changed = _git(root, "ls-files", "-z", "--modified", "--others", "--exclude-standard")
    digest = hashlib.sha256(head + b"\0" + status)
    for rel in sorted({item for item in (changed or b"").split(b"\0") if item}):
        digest.update(rel + b"\0" + _content_digest(root / os.fsdecode(rel)))
    for path in extra:
        digest.update(str(path).encode() + b"\0" + _content_digest(Path(path)))
    return digest.hexdigest()


def _normalize(text: Any) -> str:
    lowered = str(text or "").lower()
    return " ".join(_ADDRESS_RE.sub("0x#", _DURATION_RE.sub("#s", lowered)).split())


def error_fingerprint(result: dict[str, Any]) -> str | None:
    """Fingerprint a failing verifier result; ``None`` for any other verdict.

    Durations and memory addresses are normalized so the same failure in two runs
    matches; every other difference in the output is kept.
    """
    if result.get("verdict") != "fail":
        return None
    evidence = result.get("evidence") or {}
    checks = evidence.get("checks") or [evidence]
    parts = [_normalize(result.get("reason"))]
    for check in checks:
        parts.extend(
            [
                str(check.get("command", "")),
                str(check.get("exit_code", "")),
                _normalize(check.get("stdout_tail")),
                _normalize(check.get("stderr_tail")),
            ]
        )
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()[:16]


def _pin_mismatches(definition: LoopDefinition) -> list[str]:
    pins = definition.state_file_pins or {}
    try:
        current = pinned_field_digests(definition.state_file or "", pins)
    except StateFileError:
        return sorted(pins)
    return sorted(name for name, digest in pins.items() if current.get(name) != digest)


def _verdict_exit(result: dict[str, Any]) -> tuple[str, str, str] | None:
    """Map a non-failing or untrustworthy verdict to (terminal, guard, reason)."""
    verdict = result.get("verdict")
    if verdict == "pass":
        return "succeeded", "verdict_pass", "the verifier passed this iteration"
    if (result.get("evidence") or {}).get("oracle_pin_mismatches"):
        return "needs_human", "oracle_pin_mismatch", str(result.get("reason") or "")
    if verdict == "gated":
        return "needs_human", "verdict_gated", str(result.get("reason") or "")
    if verdict == "error":
        return "failed_verifier", "verifier_error", str(result.get("reason") or "")
    return None


_CORE_EXIT_GUARDS = {
    "token_budget": ("halted_budget", "token_budget"),
    "sdk_budget": ("halted_budget", "sdk_budget"),
    "wall_clock": ("halted_timeout", "wall_clock"),
    "stage_timeout": ("halted_timeout", "stage_timeout"),
}


def make_refeed_iteration_node(
    definition: LoopDefinition,
    *,
    trace: Any | None = None,
    executor: NodeFn | None = None,
    verifier: NodeFn | None = None,
    invoke: Any | None = None,
    release_claim: Callable[[str], None] | None = None,
    clock: Callable[[], float] = time.time,
    workspace_root: str | Path | None = None,
) -> NodeFn:
    """Build the re-feed iteration node: one turn, one verdict, one typed decision."""
    from aido.loop_runner import make_iteration_node, resolve_iteration_seams

    executor, verifier = resolve_iteration_seams(
        definition, trace=trace, executor=executor, verifier=verifier, invoke=invoke
    )
    promise = definition.completion_promise
    extra = [definition.state_file] if definition.state_file else []
    seen: dict[str, Any] = {}

    def _turn(state: dict[str, Any]) -> dict[str, Any]:
        update = executor(state)
        payload = dict(update.get("payload") or {})
        output = payload.get("last_output") or ""
        payload["promise_seen"] = seen["promise_seen"] = bool(promise and promise in output)
        if payload.get("terminal_outcome") is None:
            reason = blocked_reason(output)
            mismatches = _pin_mismatches(definition) if definition.state_file_pins else []
            if reason:
                payload.update(terminal_outcome="needs_human", blocked_reason=reason)
                seen["exit"] = ("blocked", reason)
            elif mismatches:
                payload.update(terminal_outcome="needs_human", state_file_pin_mismatches=mismatches)
                seen["exit"] = (
                    "state_file_pin_mismatch",
                    "pinned state_file fields changed: " + ", ".join(mismatches),
                )
        return {**update, "payload": payload}

    def _verify(state: dict[str, Any]) -> dict[str, Any]:
        update = verifier(state)
        seen["verifier"] = update.get("verifier") or {}
        return update

    core = make_iteration_node(
        definition,
        trace=trace,
        executor=_turn,
        verifier=_verify,
        invoke=invoke,
        release_claim=release_claim,
        clock=clock,
    )

    def _append(run_id: str | None, obs_type: str, name: str, attributes: dict) -> None:
        if trace is not None and run_id:
            trace.append(run_id, obs_type, name, attributes=attributes)

    def _move(run_id, index, source, target, guard, reason) -> None:
        if target not in REFEED_TRANSITIONS.get(source, frozenset()):
            raise ValueError(f"illegal re-feed transition {source!r} -> {target!r}")
        _append(
            run_id,
            "transition",
            f"{source}->{target}",
            {
                "iteration": index,
                "from_state": source,
                "to_state": target,
                "guard": guard,
                "reason": reason,
            },
        )

    def _node(state: dict[str, Any]) -> dict[str, Any]:
        seen.clear()
        run_id = state.get("run_id")
        index = int(state.get("iteration", 0)) + 1
        cap = int(state.get("max_iterations", definition.max_iterations))
        update = core(state)
        payload = dict(update.get("payload") or {})
        refeed = dict(payload.get("refeed") or {})
        payload["promise_seen"] = seen.get("promise_seen", False)
        verified = "verifier" in seen
        result = seen.get("verifier") or {}
        terminal = payload.get("terminal_outcome")
        guard, reason = seen.get("exit", (None, None))
        if terminal is not None and guard is None:
            terminal, guard = _CORE_EXIT_GUARDS.get(
                payload.get("halt_reason"), (terminal, "executor_terminal")
            )
        elif terminal is None and payload.get("halt_reason") in _CORE_EXIT_GUARDS:
            terminal, guard = _CORE_EXIT_GUARDS[payload["halt_reason"]]
        reason = reason or payload.get("halt_reason")

        changed = fingerprint = None
        if verified:
            current = workspace_fingerprint(workspace_root, extra=extra)
            previous = refeed.get("workspace")
            changed = None if current is None or previous is None else current != previous
            refeed["workspace"] = current
            refeed["no_progress"] = refeed.get("no_progress", 0) + 1 if changed is False else 0
            fingerprint = error_fingerprint(result)
            repeated = fingerprint is not None and fingerprint == refeed.get("error_fingerprint")
            refeed["error_streak"] = (
                refeed.get("error_streak", 0) + 1 if repeated else int(fingerprint is not None)
            )
            refeed["error_fingerprint"] = fingerprint

        if terminal is None:
            verdict_exit = _verdict_exit(result)
            limit = definition.stagnation_iterations
            if verdict_exit is not None:
                terminal, guard, reason = verdict_exit
            elif refeed["no_progress"] >= limit:
                terminal, guard = "halted_stagnation", "no_progress"
                reason = f"working tree unchanged for {refeed['no_progress']} iterations"
                payload["stagnation"] = "no_progress"
            elif refeed["error_streak"] >= limit:
                terminal, guard = "halted_stagnation", "repeated_error"
                reason = f"error fingerprint {fingerprint} repeated {refeed['error_streak']} times"
                payload["stagnation"] = "repeated_error"
            elif index >= cap:
                terminal, guard = "halted_budget", "iteration_cap"
                reason = f"max_iterations {cap} reached without a passing verdict"
                payload["halt_reason"] = "max_iterations"

        if verified:
            _move(run_id, index, "iterating", "verifying", "executor_turn_ended", None)
            _move(
                run_id, index, "verifying", terminal or "iterating", guard or "verdict_fail", reason
            )
        else:
            _move(run_id, index, "iterating", terminal, guard, reason)
        _append(
            run_id,
            "iteration",
            f"iteration-{index}",
            {
                "index": index,
                "verdict": result.get("verdict") if verified else None,
                "promise_seen": bool(payload.get("promise_seen")),
                "blocked": guard == "blocked",
                "workspace_changed": changed,
                "error_fingerprint": fingerprint,
                "outcome": terminal,
            },
        )
        if terminal == "needs_human":
            _append(run_id, "escalation", "needs-human", {"guard": guard, "reason": reason})
        elif terminal == "halted_stagnation":
            _append(run_id, "escalation", "stagnation", {"guard": guard, "reason": reason})

        payload["refeed"] = refeed
        if terminal is None:
            return {"done": False, "payload": payload}
        payload["terminal_outcome"] = terminal
        return {"done": True, "payload": payload}

    return _node


def run_refeed_loop(
    definition: LoopDefinition,
    *,
    run_id: str,
    trace: Any | None = None,
    checkpointer: Any | None = None,
    executor: NodeFn | None = None,
    verifier: NodeFn | None = None,
    invoke: Any | None = None,
    release_claim: Callable[[str], None] | None = None,
    workspace_root: str | Path | None = None,
) -> dict[str, Any]:
    """Run a re-feed loop to one typed terminal on the durable spine."""
    from aido.loop_graph import run_loop

    node = make_refeed_iteration_node(
        definition,
        trace=trace,
        executor=executor,
        verifier=verifier,
        invoke=invoke,
        release_claim=release_claim,
        workspace_root=workspace_root,
    )
    extra = [definition.state_file] if definition.state_file else []
    return run_loop(
        node,
        run_id=run_id,
        max_iterations=definition.max_iterations,
        checkpointer=checkpointer,
        trace=trace,
        initial_payload={
            "task": definition.task,
            "prompt": build_refeed_prompt(definition),
            "tokens_used": 0,
            "loop_mode": "refeed",
            "refeed": {"workspace": workspace_fingerprint(workspace_root, extra=extra)},
        },
    )
