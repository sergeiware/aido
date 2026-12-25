"""Phase-1 declarative config for the ``devflow`` contract.

This module deliberately has no routing or graph code.  It validates and
composes the authored surface that a later graph consumes.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import yaml

from aido.families import Family, UnknownModelFamilyError, resolve_family

DEVFLOW_SCHEMA_VERSION = "1.0"
CONFIG_LAYERS = (
    "defaults",
    "preset",
    "profile",
    "repository_policy",
    "task_contract",
    "cli_override",
)
ACTOR_ROLES = frozenset(
    {
        "architect",
        "researcher",
        "auditor",
        "implementer",
        "reviewer",
        "verifier",
        "decision-maker",
        "coordinator",
    }
)
EXECUTORS = frozenset(
    {"claude-code", "fable-coordinator", "codex-cli", "gemini", "aido-backend", "auto"}
)
EFFORTS = frozenset({"minimal", "low", "medium", "high", "xhigh", "auto"})
CAPABILITIES = frozenset(
    {"web", "fs-write", "shell", "sandbox", "worktree", "subagents", "structured-output"}
)
SELECTIONS = frozenset({"pinned", "auto"})
INDEPENDENCE_POLICIES = frozenset(
    {"none", "different-family-preferred", "different-family-required"}
)
HUMAN_GATES = frozenset({"pre_approval", "merge", "uat", "review", "publish"})
VERIFIER_KINDS = frozenset({"deterministic", "llm_judge", "agent_tests"})


@dataclass(frozen=True)
class ConfigProblem:
    """A schema refusal with a JSON-style path suitable for user display."""

    path: str
    message: str

    def __str__(self) -> str:
        return f"{self.path}: {self.message}"


class DevflowConfigError(ValueError):
    """Raised before any run side effect when the contract/config is invalid."""

    def __init__(self, problems: list[ConfigProblem]):
        self.problems = problems
        super().__init__(
            "devflow configuration is invalid:\n  - " + "\n  - ".join(map(str, problems))
        )


@dataclass(frozen=True)
class ActorSpec:
    role: str = "coordinator"
    executor: str = "auto"
    provider_family: Family | None = None
    model: str = "auto"
    effort: str = "auto"
    capabilities: tuple[str, ...] = ()
    selection: str = "auto"
    independence: str = "none"
    fallbacks: tuple[ActorSpec, ...] = ()


@dataclass(frozen=True)
class StageSpec:
    name: str
    timeout: float | None = None
    verifier: Any = None
    actor: ActorSpec | None = None
    max_attempts: int | None = None
    human_gates: tuple[str, ...] = ()


@dataclass(frozen=True)
class ResolvedConfig:
    """Snapshot written before starting execution (D-17)."""

    values: dict[str, Any]
    sources: dict[str, str]
    preset_name: str | None
    preset_version: str | None
    resolved_models: dict[str, str | None]
    model_aliases: dict[str, str]
    capability_registry_version: str
    config_hash: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


_DEVFLOW_SECTION_RE = re.compile(
    r"^##\s+(Stages|Bounds|Terminals)\s*$\n(?P<body>.*?)(?=^##\s+|\Z)",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)
_YAML_FENCE_RE = re.compile(r"```(?:yaml|yml)?\s*\n(?P<body>.*?)```", re.IGNORECASE | re.DOTALL)


def parse_devflow_sections(markdown: str) -> tuple[dict[str, Any], list[ConfigProblem]]:
    """Parse the namespaced YAML in ``## Stages`` / ``## Bounds`` sections."""
    document: dict[str, Any] = {"schema_version": DEVFLOW_SCHEMA_VERSION}
    problems: list[ConfigProblem] = []
    for match in _DEVFLOW_SECTION_RE.finditer(markdown):
        section = match.group(1).lower()
        body = match.group("body")
        fenced = _YAML_FENCE_RE.search(body)
        payload = fenced.group("body") if fenced else body
        try:
            parsed = yaml.safe_load(payload) or {}
        except yaml.YAMLError as error:
            problems.append(ConfigProblem(section, f"invalid YAML: {error}"))
            continue
        expected_type = list if section == "terminals" else dict
        if not isinstance(parsed, expected_type):
            problems.append(
                ConfigProblem(
                    section,
                    "must contain a YAML list"
                    if section == "terminals"
                    else "must contain a YAML object",
                )
            )
            continue
        # Section contents are intentionally bare: ``## Bounds`` holds budget
        # keys and ``## Stages`` holds named stage keys.
        document[section] = parsed if isinstance(parsed, list) else parsed.get(section, parsed)
    return document, problems


def _path(path: tuple[str, ...]) -> str:
    return ".".join(path) if path else "$"


def _problem(problems: list[ConfigProblem], path: tuple[str, ...], message: str) -> None:
    problems.append(ConfigProblem(_path(path), message))


def _as_mapping(
    value: Any, path: tuple[str, ...], problems: list[ConfigProblem]
) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    _problem(problems, path, "must be an object")
    return {}


def _validate_actor(
    raw: Any,
    path: tuple[str, ...],
    problems: list[ConfigProblem],
    *,
    required_capabilities: frozenset[str] = frozenset(),
    independence: str = "none",
    independent_from: Family | None = None,
) -> None:
    actor = _as_mapping(raw, path, problems)
    allowed = {
        "role",
        "executor",
        "provider_family",
        "model",
        "effort",
        "capabilities",
        "selection",
        "independence",
        "fallbacks",
    }
    for key in actor.keys() - allowed:
        _problem(problems, (*path, str(key)), "unknown configuration path")
    enum_fields = {
        "role": (ACTOR_ROLES | {"auto"}, "auto"),
        "executor": (EXECUTORS, "auto"),
        "effort": (EFFORTS, "auto"),
        "selection": (SELECTIONS, "auto"),
        "independence": (INDEPENDENCE_POLICIES, "none"),
    }
    for name, (values, default) in enum_fields.items():
        value = actor.get(name, default)
        if value not in values:
            _problem(problems, (*path, name), f"invalid enum value {value!r}")
    family = actor.get("provider_family", "auto")
    if family != "auto":
        try:
            Family(str(family))
        except ValueError:
            _problem(problems, (*path, "provider_family"), f"unregistered family {family!r}")
    model = actor.get("model", "auto")
    if not isinstance(model, str):
        _problem(problems, (*path, "model"), "must be a stable model alias or 'auto'")
    elif model != "auto":
        try:
            model_family = resolve_family(model)
        except UnknownModelFamilyError as error:
            _problem(problems, (*path, "model"), str(error))
        else:
            if any(character.isdigit() for character in model):
                _problem(
                    problems,
                    (*path, "model"),
                    "must be a stable tier alias, not a pinned model version",
                )
            if family != "auto" and model_family is not Family(str(family)):
                _problem(problems, (*path, "provider_family"), "does not match model family")
            # The existing Gemini adapter explicitly documents this unsupported
            # provider/model effort pairing. A generic capability registry and
            # dynamic routing remain Phase 6 work.
            if model.strip().lower() == "pro" and actor.get("effort") == "minimal":
                _problem(problems, (*path, "effort"), "unsupported for model 'pro'")
    capabilities = actor.get("capabilities", [])
    if not isinstance(capabilities, list):
        _problem(problems, (*path, "capabilities"), "must be a list")
    else:
        for index, capability in enumerate(capabilities):
            if capability not in CAPABILITIES:
                _problem(
                    problems,
                    (*path, "capabilities", str(index)),
                    f"unknown capability {capability!r}",
                )
        missing = required_capabilities - frozenset(capabilities)
        if missing:
            _problem(
                problems,
                (*path, "capabilities"),
                f"fallback drops required capabilities {sorted(missing)!r}",
            )
    effective_independence = str(actor.get("independence", independence))
    if (
        independence == "different-family-required"
        and effective_independence != "different-family-required"
    ):
        _problem(
            problems,
            (*path, "independence"),
            "fallback cannot weaken different-family-required",
        )
    actor_family = None
    if isinstance(model, str) and model != "auto":
        try:
            actor_family = resolve_family(model)
        except UnknownModelFamilyError:
            pass
    elif family != "auto":
        try:
            actor_family = Family(str(family))
        except ValueError:
            pass
    if (
        effective_independence == "different-family-required"
        and independent_from is not None
        and actor_family is None
    ):
        _problem(
            problems,
            (*path, "provider_family"),
            "must resolve to a concrete family for different-family-required",
        )
    elif (
        effective_independence == "different-family-required"
        and independent_from is not None
        and actor_family is independent_from
    ):
        _problem(
            problems,
            (*path, "provider_family"),
            f"different-family-required forbids family {actor_family.value!r}",
        )
    fallbacks = actor.get("fallbacks", [])
    if not isinstance(fallbacks, list):
        _problem(problems, (*path, "fallbacks"), "must be a list")
    else:
        inherited_capabilities = frozenset(capabilities) | required_capabilities
        comparison_family = independent_from or actor_family
        for index, fallback in enumerate(fallbacks):
            _validate_actor(
                fallback,
                (*path, "fallbacks", str(index)),
                problems,
                required_capabilities=inherited_capabilities,
                independence=effective_independence,
                independent_from=comparison_family,
            )


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_positive_finite_number(value: Any) -> bool:
    return _is_number(value) and math.isfinite(value) and value > 0


def _is_positive_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _validate_verifier(value: Any, path: tuple[str, ...], problems: list[ConfigProblem]) -> None:
    if isinstance(value, str):
        if not value.strip() or value == "none":
            _problem(problems, path, "must be a non-empty verifier binding")
        return
    if not isinstance(value, Mapping):
        _problem(problems, path, "must be a command string or verifier object")
        return
    allowed = {"kind", "command", "family", "model"}
    for key in value.keys() - allowed:
        _problem(problems, (*path, str(key)), "unknown configuration path")
    kind = value.get("kind")
    if kind not in VERIFIER_KINDS:
        _problem(problems, (*path, "kind"), f"invalid enum value {kind!r}")
    if kind == "deterministic" and (
        not isinstance(value.get("command"), str) or not value["command"].strip()
    ):
        _problem(problems, (*path, "command"), "is required for deterministic verifier")


def validate_devflow_document(document: Mapping[str, Any]) -> list[ConfigProblem]:
    """Return every schema/config failure, each with its full config path."""
    problems: list[ConfigProblem] = []
    allowed = {"schema_version", "bounds", "stages", "merge", "terminals"}
    for key in document.keys() - allowed:
        _problem(problems, (str(key),), "unknown configuration path")
    if document.get("schema_version", DEVFLOW_SCHEMA_VERSION) != DEVFLOW_SCHEMA_VERSION:
        _problem(problems, ("schema_version",), f"must equal {DEVFLOW_SCHEMA_VERSION!r}")
    bounds = _as_mapping(document.get("bounds", {}), ("bounds",), problems)
    for key in bounds.keys() - {"token_budget", "wall_clock_s", "cost_budget", "rework_budget"}:
        _problem(problems, ("bounds", str(key)), "unknown configuration path")
    if "token_budget" not in bounds:
        _problem(problems, ("bounds", "token_budget"), "is required")
    elif not _is_positive_integer(bounds["token_budget"]):
        _problem(problems, ("bounds", "token_budget"), "must be a positive integer")
    if "wall_clock_s" not in bounds:
        _problem(problems, ("bounds", "wall_clock_s"), "is required")
    elif not _is_positive_finite_number(bounds["wall_clock_s"]):
        _problem(problems, ("bounds", "wall_clock_s"), "must be a positive finite number")
    if "cost_budget" in bounds and not _is_positive_finite_number(bounds["cost_budget"]):
        _problem(problems, ("bounds", "cost_budget"), "must be a positive finite number")
    if "rework_budget" in bounds and not _is_positive_integer(bounds["rework_budget"]):
        _problem(problems, ("bounds", "rework_budget"), "must be a positive integer")
    stages = _as_mapping(document.get("stages", {}), ("stages",), problems)
    if not stages:
        _problem(problems, ("stages",), "must declare at least one stage")
    wall_clock = bounds.get("wall_clock_s")
    for stage_name, raw_stage in stages.items():
        path = ("stages", str(stage_name))
        stage = _as_mapping(raw_stage, path, problems)
        allowed_stage = {
            "timeout",
            "verifier",
            "actor",
            "max_attempts",
            "human_gates",
            "enabled",
            "budget",
            "oracle_pins",
            "independence",
        }
        for key in stage.keys() - allowed_stage:
            _problem(problems, (*path, str(key)), "unknown configuration path")
        if "verifier" not in stage:
            _problem(problems, (*path, "verifier"), "is required")
        else:
            _validate_verifier(stage["verifier"], (*path, "verifier"), problems)
        timeout = stage.get("timeout", wall_clock)
        if not _is_positive_finite_number(timeout):
            _problem(problems, (*path, "timeout"), "must be a positive finite number")
        elif _is_number(wall_clock) and timeout > wall_clock:
            _problem(problems, (*path, "timeout"), "exceeds bounds.wall_clock_s")
        if "budget" in stage and not _is_positive_finite_number(stage["budget"]):
            _problem(problems, (*path, "budget"), "must be a positive finite number")
        if "max_attempts" in stage and (
            not isinstance(stage["max_attempts"], int)
            or isinstance(stage["max_attempts"], bool)
            or stage["max_attempts"] < 1
        ):
            _problem(problems, (*path, "max_attempts"), "must be a positive integer")
        if "enabled" in stage and not isinstance(stage["enabled"], bool):
            _problem(problems, (*path, "enabled"), "must be a boolean")
        gates = stage.get("human_gates", [])
        if not isinstance(gates, list):
            _problem(problems, (*path, "human_gates"), "must be a list")
        else:
            for index, gate in enumerate(gates):
                if gate not in HUMAN_GATES:
                    _problem(
                        problems,
                        (*path, "human_gates", str(index)),
                        f"unknown human gate {gate!r}",
                    )
        pins = stage.get("oracle_pins", [])
        if not isinstance(pins, list) or any(not isinstance(pin, str) or not pin for pin in pins):
            _problem(problems, (*path, "oracle_pins"), "must be a list of non-empty paths")
        independence = stage.get("independence", "none")
        if independence not in INDEPENDENCE_POLICIES:
            _problem(problems, (*path, "independence"), f"invalid enum value {independence!r}")
        if "actor" in stage:
            _validate_actor(
                stage["actor"],
                (*path, "actor"),
                problems,
                independence=str(independence),
            )
    merge = _as_mapping(document.get("merge", {}), ("merge",), problems)
    for key in merge.keys() - {"protected_branch"}:
        _problem(problems, ("merge", str(key)), "unknown configuration path")
    if merge.get("protected_branch", "human_gate") != "human_gate":
        _problem(problems, ("merge", "protected_branch"), "must be 'human_gate'")
    terminals = document.get("terminals", [])
    if not isinstance(terminals, list):
        _problem(problems, ("terminals",), "must be a list")
    elif any(item not in {"blocked", "no_change_needed"} for item in terminals):
        for index, item in enumerate(terminals):
            if item not in {"blocked", "no_change_needed"}:
                _problem(problems, ("terminals", str(index)), f"unknown terminal {item!r}")
    return problems


def _actor_from_mapping(raw: Mapping[str, Any]) -> ActorSpec:
    model = str(raw.get("model", "auto"))
    provider = raw.get("provider_family", "auto")
    if model != "auto":
        # The one authoritative family resolver; model wins only for this axis.
        family = resolve_family(model)
    elif provider == "auto":
        family = None
    else:
        family = Family(str(provider))
    return ActorSpec(
        role=str(raw.get("role", "coordinator")),
        executor=str(raw.get("executor", "auto")),
        provider_family=family,
        model=model,
        effort=str(raw.get("effort", "auto")),
        capabilities=tuple(raw.get("capabilities", [])),
        selection=str(raw.get("selection", "auto")),
        independence=str(raw.get("independence", "none")),
        fallbacks=tuple(_actor_from_mapping(item) for item in raw.get("fallbacks", [])),
    )


def resolve_actor_spec(raw: Mapping[str, Any]) -> ActorSpec:
    """Validate and resolve one actor without coupling executor to model family."""
    problems: list[ConfigProblem] = []
    _validate_actor(raw, ("actor",), problems)
    if problems:
        raise DevflowConfigError(problems)
    return _actor_from_mapping(raw)


def _deep_merge(
    base: dict[str, Any],
    incoming: Mapping[str, Any],
    sources: dict[str, str],
    layer: str,
    path: tuple[str, ...] = (),
) -> None:
    for key, value in incoming.items():
        child = (*path, str(key))
        if isinstance(value, Mapping):
            target = base.get(key)
            if not isinstance(target, dict):
                target = {}
                base[key] = target
            _deep_merge(target, value, sources, layer, child)
        else:
            base[key] = copy.deepcopy(value)
            sources[_path(child)] = layer


def _assert_merge_invariant(layers: Mapping[str, Mapping[str, Any]]) -> None:
    problems: list[ConfigProblem] = []
    for layer, values in layers.items():
        merge = values.get("merge") if isinstance(values, Mapping) else None
        if (
            isinstance(merge, Mapping)
            and merge.get("protected_branch", "human_gate") != "human_gate"
        ):
            _problem(problems, (layer, "merge", "protected_branch"), "must be 'human_gate'")
    if problems:
        raise DevflowConfigError(problems)


def resolve_devflow_config(
    *,
    defaults: Mapping[str, Any] | None = None,
    preset: Mapping[str, Any] | None = None,
    profile: Mapping[str, Any] | None = None,
    repository_policy: Mapping[str, Any] | None = None,
    task_contract: Mapping[str, Any] | None = None,
    cli_override: Mapping[str, Any] | None = None,
    preset_name: str | None = None,
    preset_version: str | None = None,
    capability_registry_version: str = "phase-1",
) -> ResolvedConfig:
    """Compose the six D-17 layers and return a reproducible resolved snapshot."""
    layers: dict[str, Mapping[str, Any]] = {
        "defaults": defaults or {},
        "preset": preset or {},
        "profile": profile or {},
        "repository_policy": repository_policy or {},
        "task_contract": task_contract or {},
        "cli_override": cli_override or {},
    }
    _assert_merge_invariant(layers)
    values: dict[str, Any] = {}
    sources: dict[str, str] = {}
    for layer in CONFIG_LAYERS:
        _deep_merge(values, layers[layer], sources, layer)
    problems = validate_devflow_document(values)
    if problems:
        raise DevflowConfigError(problems)
    from aido.loop_executor import resolve_executor_model

    resolved_models: dict[str, str | None] = {}
    model_aliases: dict[str, str] = {}
    for name, stage in values["stages"].items():
        actor = stage.get("actor")
        if isinstance(actor, Mapping) and actor.get("model", "auto") != "auto":
            alias = str(actor["model"])
            model_aliases[str(name)] = alias
            resolved_models[str(name)] = resolve_executor_model(alias)
            _actor_from_mapping(actor)  # resolve through the single family resolver now
    canonical = json.dumps(
        {"values": values, "resolved_models": resolved_models},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return ResolvedConfig(
        values=values,
        sources=sources,
        preset_name=preset_name,
        preset_version=preset_version,
        resolved_models=resolved_models,
        model_aliases=model_aliases,
        capability_registry_version=capability_registry_version,
        config_hash=hashlib.sha256(canonical.encode()).hexdigest(),
    )


def start_resolved_run(
    trace: Any,
    run_id: str,
    contract_name: str,
    resolved: ResolvedConfig,
    *,
    budget: Mapping[str, Any] | None = None,
    first_side_effect: Any | None = None,
) -> Any:
    """Persist the snapshot before calling the first side-effect seam."""
    trace.start_run(run_id, contract_name, config=resolved.as_dict(), budget=dict(budget or {}))
    if first_side_effect is not None:
        return first_side_effect()
    return None
