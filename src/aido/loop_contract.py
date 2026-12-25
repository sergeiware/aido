"""Task contract + ambiguity-gate validator (TASK-0 T-2.1).

A **task contract** is a Spec-Kit-isomorphic authored surface: a clear goal plus a
set of machine-checkable exit-criteria (each an EARS / Given-When-Then statement
that names a *trigger*, an *observable outcome*, and a *checking mechanism* — a
command / test / assertion), a scope, budgets, and a gate policy. The loop refuses
to run an underspecified contract (Spec Kit's ``[NEEDS CLARIFICATION]`` discipline)
so it never spends tokens chasing an ambiguous target with no way to know it is done.

This module provides the parsed representation (:class:`TaskContract`,
:class:`ExitCriterion`), a lightweight markdown parser (:func:`parse_contract`), and
the pre-run validator (:func:`validate_contract`) whose result gates execution.
"""

from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from aido.devflow_config import parse_devflow_sections, validate_devflow_document

# Spec-Kit clarification marker — an explicit "unknown, resolve before running".
_NEEDS_CLARIFICATION_RE = re.compile(r"\[NEEDS CLARIFICATION[^\]]*\]", re.IGNORECASE)

# Placeholder / vagueness tokens that make a goal non-actionable.
_VAGUE_GOAL_RE = re.compile(r"\b(tbd|todo|\?\?\?|somehow|figure out|etc\.?)\b", re.IGNORECASE)

# EARS trigger keywords (the "when/if/while/given" clause).
_TRIGGER_RE = re.compile(r"\b(when|while|if|given)\b", re.IGNORECASE)

# Observable-outcome markers (EARS "shall" / Given-When-Then "then").
_OUTCOME_RE = re.compile(r"\b(shall|then|must)\b", re.IGNORECASE)

# A checking mechanism: an explicit "Check:/Verify:/Verifier:" label, or an inline
# backticked command/assertion.
_CHECK_LABEL_RE = re.compile(
    r"\b(check|verify|verifier|verified\s+by)\s*[:=]\s*(.+)$", re.IGNORECASE
)
_BACKTICK_RE = re.compile(r"`([^`]+)`")
_STAGES_HEADING_RE = re.compile(r"^##\s+stages\s*$", re.IGNORECASE | re.MULTILINE)
_LIST_KNOB_RE = re.compile(
    r"^\**\s*(oracle[_ ]pins|state[_ ]file[_ ]pins)\**\s*[:=]\s*(.*)$", re.IGNORECASE
)


@dataclass
class ExitCriterion:
    """One machine-checkable exit-criterion parsed from a contract."""

    text: str
    trigger: str | None = None
    outcome: str | None = None
    check: str | None = None  # the command/test/assertion — the machine verifier

    @property
    def is_machine_checkable(self) -> bool:
        return bool(self.trigger and self.outcome and self.check)


@dataclass
class TaskContract:
    """A parsed task contract."""

    goal: str
    exit_criteria: list[ExitCriterion] = field(default_factory=list)
    scope: str = ""
    gate_policy: str = "auto"
    verifier_kind: str = "none"
    knobs: dict = field(default_factory=dict)  # contract-specific loop config
    devflow: dict = field(default_factory=dict)  # parsed ## Stages / ## Bounds surface
    devflow_parse_problems: list[str] = field(default_factory=list)
    raw: str = ""  # the full source text (for the clarification-marker scan)


@dataclass
class ContractValidation:
    """The result of the pre-run ambiguity gate."""

    ok: bool
    problems: list[str] = field(default_factory=list)


def _parse_criterion(text: str) -> ExitCriterion:
    """Parse a single exit-criterion line into its EARS parts."""
    trigger = None
    m = _TRIGGER_RE.search(text)
    if m:
        # Capture from the trigger keyword up to the outcome marker (or end).
        out = _OUTCOME_RE.search(text, m.end())
        trigger = text[m.start() : (out.start() if out else len(text))].strip(" ,.")

    outcome = None
    om = _OUTCOME_RE.search(text)
    if om:
        outcome = text[om.start() :].strip(" ,.")

    check = None
    lm = _CHECK_LABEL_RE.search(text)
    if lm:
        check = lm.group(2).strip().strip("`").strip()
    else:
        bt = _BACKTICK_RE.search(text)
        if bt:
            check = bt.group(1).strip()

    return ExitCriterion(text=text.strip(), trigger=trigger, outcome=outcome, check=check)


def parse_contract(text: str) -> TaskContract:
    """Parse a markdown task-contract into a :class:`TaskContract`.

    Recognised sections (case-insensitive ``##`` headings): ``Goal``, ``Scope``,
    ``Exit Criteria`` (bullet list, one criterion per ``-``/``*`` item), and
    optional ``Gate Policy`` / ``Verifier`` metadata lines (``key: value``).
    """
    goal_lines: list[str] = []
    scope_lines: list[str] = []
    criteria: list[ExitCriterion] = []
    gate_policy = "auto"
    verifier_kind = "none"
    knobs: dict = {}
    collecting_list: str | None = None

    # Budget/policy metadata lines, optionally as a `- key: value` bullet.
    kv_re = re.compile(
        r"^\**\s*(?:[-*]\s*)?"
        r"(gate[_ ]policy|verifier[_ ]kind|verifier[_ ]family|verifier[_ ]model|token[_ ]budget|max[_ ]iterations|model|"
        r"wall[_ ]clock[_ ]s|cost[_ ]budget|stage[_ ]timeout[_ ]s|"
        r"artifact[_ ]dir|uat[_ ]verifier|uat[_ ]target[_ ]url|"
        r"loop[_ ]mode|completion[_ ]promise|state[_ ]file|stagnation[_ ]iterations)"
        r"\**\s*[:=]\s*(.+)$",
        re.IGNORECASE,
    )

    section = None
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        heading = re.match(r"^#{1,6}\s+(.*)$", line)
        if heading:
            section = heading.group(1).strip().lower()
            collecting_list = None
            continue
        stripped = line.strip()
        if not stripped:
            continue

        if collecting_list and stripped[:1] in ("-", "*"):
            knobs.setdefault(collecting_list, []).append(stripped[1:].strip().strip("`\"'"))
            continue
        collecting_list = None

        list_knob = (
            _LIST_KNOB_RE.match(stripped) if section not in {"stages", "terminals"} else None
        )
        if list_knob:
            key = list_knob.group(1).lower().replace(" ", "_")
            authored = list_knob.group(2).strip()
            if authored:
                try:
                    parsed = ast.literal_eval(authored)
                except (SyntaxError, ValueError):
                    parsed = [item.strip() for item in authored.strip("[]").split(",")]
                if isinstance(parsed, str):
                    parsed = [parsed]
                knobs[key] = [str(item).strip("`\"'") for item in parsed if str(item)]
            else:
                knobs[key] = []
                collecting_list = key
            continue

        kv = kv_re.match(stripped)
        if kv:
            key = kv.group(1).lower().replace(" ", "_")
            val = kv.group(2).strip().strip("`")
            if key == "gate_policy":
                gate_policy = val.lower()
            elif key == "verifier_kind":
                verifier_kind = val.lower()
            elif key in ("token_budget", "max_iterations", "stagnation_iterations"):
                try:
                    knobs[key] = int(val)
                except ValueError:
                    pass
            elif key in ("wall_clock_s", "cost_budget", "stage_timeout_s"):
                try:
                    knobs[key] = float(val)
                except ValueError:
                    pass
            elif key in (
                "model",
                "artifact_dir",
                "verifier_family",
                "verifier_model",
                "completion_promise",
                "state_file",
            ):
                knobs[key] = val
            elif key in ("loop_mode", "uat_verifier"):
                knobs[key] = val.lower()
            elif key == "uat_target_url":
                knobs[key] = val
            continue

        if section == "goal":
            goal_lines.append(stripped)
        elif section == "scope":
            scope_lines.append(stripped)
        elif section and section.startswith("exit") and stripped[:1] in ("-", "*"):
            criteria.append(_parse_criterion(stripped[1:].strip()))

    devflow, devflow_parse_problems = parse_devflow_sections(text)
    return TaskContract(
        goal=" ".join(goal_lines).strip(),
        exit_criteria=criteria,
        scope=" ".join(scope_lines).strip(),
        gate_policy=gate_policy,
        verifier_kind=verifier_kind,
        knobs=knobs,
        devflow=devflow,
        devflow_parse_problems=[str(problem) for problem in devflow_parse_problems],
        raw=text,
    )


def validate_contract(
    contract: TaskContract, *, repo_root: str | Path | None = None
) -> ContractValidation:
    """Run the pre-run ambiguity gate. Returns ok + the list of offending problems.

    Refuses (``ok=False``) when: an unresolved ``[NEEDS CLARIFICATION]`` marker is
    present, the goal is missing/ambiguous, there are no exit-criteria, or any
    exit-criterion lacks a trigger, an observable outcome, or a machine verifier.
    """
    problems: list[str] = []

    for marker in _NEEDS_CLARIFICATION_RE.findall(contract.raw or ""):
        problems.append(f"unresolved clarification marker: {marker}")

    goal = (contract.goal or "").strip()
    if not goal:
        problems.append("goal is empty")
    elif _VAGUE_GOAL_RE.search(goal):
        problems.append(f"goal is ambiguous/placeholder: {goal!r}")

    if not contract.exit_criteria:
        problems.append("no exit-criteria: nothing to verify completion against")

    if (
        is_devflow_contract(contract)
        and contract.knobs.get("wall_clock_s") is None
        and "bounds" not in contract.devflow
    ):
        # Bounds own the devflow requirements. Keep this historical wording for
        # pre-Phase-1 contracts that used the old metadata spelling.
        problems.append("devflow contract missing wall_clock_s")

    if is_devflow_contract(contract):
        problems.extend(contract.devflow_parse_problems)
        problems.extend(str(problem) for problem in validate_devflow_document(contract.devflow))

    authored_pins = contract.knobs.get("oracle_pins")
    if isinstance(authored_pins, list):
        if repo_root is None:
            problems.append("oracle_pins require the run repository root at contract load time")
        else:
            root = Path(repo_root).resolve()
            captured: dict[str, str] = {}
            for authored_path in authored_pins:
                path = Path(authored_path)
                resolved = (root / path).resolve()
                if path.is_absolute() or not resolved.is_relative_to(root):
                    problems.append(f"oracle_pins path escapes repository root: {authored_path!r}")
                elif not resolved.is_file():
                    problems.append(f"oracle_pins path does not exist: {authored_path!r}")
                else:
                    captured[authored_path] = hashlib.sha256(resolved.read_bytes()).hexdigest()
            if not problems:
                contract.knobs["oracle_pins"] = captured
                contract.knobs["oracle_root"] = str(root)

    problems.extend(_validate_refeed_knobs(contract.knobs, repo_root))

    for i, crit in enumerate(contract.exit_criteria, start=1):
        missing = []
        if not crit.trigger:
            missing.append("trigger (When/If/While/Given)")
        if not crit.outcome:
            missing.append("observable outcome (shall/then)")
        if not crit.check:
            missing.append("machine verifier (Check:/`command`)")
        if missing:
            problems.append(f"exit-criterion {i} missing {', '.join(missing)}: {crit.text!r}")

    return ContractValidation(ok=not problems, problems=problems)


def _validate_refeed_knobs(knobs: dict, repo_root: str | Path | None) -> list[str]:
    """Check the re-feed knobs and, when valid, pin the state file's protected fields.

    On success ``knobs["state_file"]`` becomes the resolved path and
    ``knobs["state_file_pins"]`` maps each pinned field name to its load-time digest.
    """
    from aido.loop_config import LOOP_MODES
    from aido.loop_refeed import StateFileError, pinned_field_digests

    problems: list[str] = []
    loop_mode = knobs.get("loop_mode", "standard")
    if loop_mode not in LOOP_MODES:
        problems.append(f"unknown loop_mode {loop_mode!r}; expected one of {sorted(LOOP_MODES)}")
    state_file = knobs.get("state_file")
    pins = knobs.get("state_file_pins")
    if pins is not None and not state_file:
        problems.append("state_file_pins require a state_file")
    if not state_file:
        return problems
    if loop_mode != "refeed":
        problems.append("state_file requires loop_mode: refeed")
    if repo_root is None:
        problems.append("state_file requires the run repository root at contract load time")
        return problems
    root = Path(repo_root).resolve()
    path = Path(state_file)
    resolved = (root / path).resolve()
    if path.is_absolute() or not resolved.is_relative_to(root):
        problems.append(f"state_file path escapes repository root: {state_file!r}")
        return problems
    digests: dict[str, str] = {}
    if pins:
        if not resolved.is_file():
            problems.append(f"state_file does not exist but pins fields: {state_file!r}")
            return problems
        try:
            found = pinned_field_digests(resolved, pins)
        except StateFileError as error:
            problems.append(str(error))
            return problems
        for name, digest in found.items():
            if digest is None:
                problems.append(f"state_file_pins field not found in {state_file!r}: {name!r}")
            else:
                digests[name] = digest
    if not problems:
        knobs["state_file"] = str(resolved)
        knobs["state_file_pins"] = digests or None
    return problems


def is_devflow_contract(contract: TaskContract) -> bool:
    """Return whether the contract declares the Phase-0A ``## Stages`` discriminator."""
    return bool(_STAGES_HEADING_RE.search(contract.raw or ""))


def contract_to_knobs(contract: TaskContract) -> dict:
    """Map a parsed contract to the :class:`~aido.loop_config.LoopDefinition` knobs.

    Feeds the ``contract`` layer of the three-layer resolution. Infers a
    ``deterministic`` verifier when the contract declares none but its criteria
    carry checks. Every criterion's command is retained as an ordered binding;
    ``verifier_command`` remains populated for existing single-command callers.
    """
    knobs: dict = dict(contract.knobs)  # token_budget / max_iterations / model
    if contract.gate_policy:
        knobs["gate_policy"] = contract.gate_policy

    checks = [c.check for c in contract.exit_criteria if c.check]
    verifier_kind = contract.verifier_kind
    if verifier_kind in (None, "none") and checks:
        verifier_kind = "deterministic"
    knobs["verifier_kind"] = verifier_kind
    if checks:
        knobs["verifier_commands"] = checks
        knobs["verifier_command"] = checks[0]
    return knobs


class ContractValidationError(ValueError):
    """Raised when a contract fails the pre-run ambiguity gate."""

    def __init__(self, validation: ContractValidation):
        self.validation = validation
        detail = "\n  - ".join(validation.problems)
        super().__init__(f"task contract failed the ambiguity gate:\n  - {detail}")
