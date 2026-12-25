"""Loop definition + three-layer knob resolution (TASK-0 T-2.3, D-7).

A :class:`LoopDefinition` is the fully-resolved set of knobs a loop runs under —
model, effort, iteration cap, token budget, gate policy, and the verifier binding
that drives autonomy (D-4). Knobs come from three layers, resolved with a strict
precedence (D-7):

    config-default  <  contract  <  CLI override

i.e. a CLI flag beats a value in the task-contract doc, which beats the aido
config default. :func:`resolve_loop_definition` implements that precedence per-knob
(the highest layer that *specifies* a knob wins; unspecified layers are skipped),
so partial overrides compose instead of clobbering.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

# Gate policies (D-4). "auto" = autonomous to the merge boundary; "human-gated" =
# stop at the gate for human sign-off. The verifier tier can *force* human-gated
# (weak-oracle rule, T-2.2) regardless of the requested policy.
GATE_POLICIES = frozenset({"auto", "human-gated"})

# Verifier kinds — bound to autonomy by D-4 (see loop_contract / nodes.verifier).
VERIFIER_KINDS = frozenset({"deterministic", "llm_judge", "agent_tests", "none"})

LOOP_MODES = frozenset({"standard", "refeed"})

# Optional UAT verifiers.  They are deliberately separate from exit-criterion
# verifiers: a contract opts into UI verification only when it has a UI target.
UAT_VERIFIER_KINDS = frozenset({"none", "playwright_cli"})


@dataclass
class LoopDefinition:
    """The resolved knobs for one loop run.

    ``task`` is required; everything else has a config-default. The verifier fields
    describe how exit-criteria are checked, which determines the autonomy binding.
    """

    task: str
    model: str = "sonnet"
    effort: str | None = None
    max_iterations: int = 10
    token_budget: int | None = None  # hard-stop on total output tokens (None = uncapped)
    cost_budget: float | None = None  # optional SDK-side USD cap
    wall_clock_s: float | None = None  # run-level boundary deadline
    stage_timeout_s: float | None = None  # per executor-call watchdog
    gate_policy: str = "auto"
    verifier_kind: str = "none"
    verifier_command: str | None = None  # the Tier-1 deterministic command, if any
    verifier_commands: list[str] | None = None  # ordered binding per criterion
    oracle_pins: dict[str, str] | None = None  # repo-relative path -> load-time SHA-256
    oracle_root: str | None = None
    verifier_family: str | None = None  # optional independent family for an LLM judge
    verifier_model: str | None = None  # optional model/role for an LLM judge
    artifact_dir: str | None = None  # filesystem-as-bus root for multi-phase contracts
    uat_verifier: str = "none"  # optional UI verifier (currently playwright_cli)
    uat_target_url: str | None = None  # URL opened by the optional UI verifier
    loop_mode: str = "standard"
    completion_promise: str | None = None  # re-feed hint only; the verifier decides (T-2.5)
    state_file: str | None = None
    state_file_pins: dict[str, str] | None = None
    stagnation_iterations: int = 3

    def __post_init__(self) -> None:
        if not self.task:
            raise ValueError("LoopDefinition requires a non-empty task.")
        if self.gate_policy not in GATE_POLICIES:
            raise ValueError(
                f"invalid gate_policy {self.gate_policy!r}; expected one of {sorted(GATE_POLICIES)}"
            )
        if self.verifier_kind not in VERIFIER_KINDS:
            raise ValueError(
                f"invalid verifier_kind {self.verifier_kind!r}; expected one of "
                f"{sorted(VERIFIER_KINDS)}"
            )
        if self.verifier_commands is not None and any(
            not command.strip() for command in self.verifier_commands
        ):
            raise ValueError("verifier_commands cannot contain empty bindings")
        if self.verifier_family is not None:
            from aido.families import Family

            try:
                Family(self.verifier_family)
            except ValueError as error:
                raise ValueError(
                    f"unregistered verifier_family {self.verifier_family!r}"
                ) from error
        if self.uat_verifier not in UAT_VERIFIER_KINDS:
            raise ValueError(
                f"invalid uat_verifier {self.uat_verifier!r}; expected one of "
                f"{sorted(UAT_VERIFIER_KINDS)}"
            )
        if self.uat_verifier != "none" and not self.uat_target_url:
            raise ValueError("uat_target_url is required when a UAT verifier is configured")
        if self.loop_mode not in LOOP_MODES:
            raise ValueError(
                f"invalid loop_mode {self.loop_mode!r}; expected one of {sorted(LOOP_MODES)}"
            )
        if self.state_file_pins and not self.state_file:
            raise ValueError("state_file_pins require a state_file")
        if self.stagnation_iterations < 2:
            raise ValueError("stagnation_iterations must be >= 2")
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be >= 1")
        if self.token_budget is not None and self.token_budget < 1:
            raise ValueError("token_budget must be >= 1 when set")
        if self.cost_budget is not None and self.cost_budget <= 0:
            raise ValueError("cost_budget must be > 0 when set")
        if self.wall_clock_s is not None and self.wall_clock_s <= 0:
            raise ValueError("wall_clock_s must be > 0 when set")
        if self.stage_timeout_s is not None and self.stage_timeout_s <= 0:
            raise ValueError("stage_timeout_s must be > 0 when set")


#: The knobs that resolve across the three layers. ``task`` is not a knob — it is
#: the loop's subject and always comes from the contract/CLI directly.
_KNOBS: tuple[str, ...] = tuple(f.name for f in fields(LoopDefinition) if f.name != "task")


def resolve_loop_definition(
    task: str,
    *,
    config_defaults: dict[str, Any] | None = None,
    contract: dict[str, Any] | None = None,
    cli_overrides: dict[str, Any] | None = None,
) -> LoopDefinition:
    """Resolve a :class:`LoopDefinition` from the three layers (D-7 precedence).

    For each knob, the highest layer that provides a non-``None`` value wins:
    ``config_defaults`` (lowest) < ``contract`` < ``cli_overrides`` (highest). A
    layer that omits a knob (or sets it to ``None``) does not override a lower
    layer — so a CLI flag for one knob does not wipe a contract value for another.
    """
    layers = (config_defaults or {}, contract or {}, cli_overrides or {})
    resolved: dict[str, Any] = {}
    for knob in _KNOBS:
        for layer in layers:  # low → high; later assignment wins
            if knob in layer and layer[knob] is not None:
                resolved[knob] = layer[knob]
    return LoopDefinition(task=task, **resolved)
