"""Go graph configuration — complexity routing, gates, state contracts, unified GoConfig.

Defines:
- ComplexityLevel: simple/medium/complex task classification
- GateConfig: YAML-driven gate behavior per run mode
- GoConfig: unified configuration for the entire go graph pipeline
- State contracts: typed Input/Output dataclasses for each flow node boundary
"""

from __future__ import annotations

import enum
import os
from dataclasses import asdict, dataclass, field

import yaml

# Default config path — resolved relative to this package (same pattern as research_config.py)
_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
_ORCHESTRATOR_DIR = os.path.dirname(os.path.dirname(_PACKAGE_DIR))
DEFAULT_GO_CONFIG_PATH = os.path.join(_ORCHESTRATOR_DIR, "configs", "go_default.yaml")


class ComplexityLevel(str, enum.Enum):
    """Task complexity — determines pipeline depth and gate behavior."""

    SIMPLE = "simple"  # 1-2 files, <100 LOC, single AC
    MEDIUM = "medium"  # 3-5 files, 100-500 LOC, 2-3 ACs
    COMPLEX = "complex"  # 5+ files, 500+ LOC, 4+ ACs, cross-module


# --- Complexity classification ---

_COMPLEX_KEYWORDS = frozenset(
    {
        "refactor",
        "migrate",
        "migration",
        "multi-module",
        "cross-module",
        "architecture",
        "redesign",
        "rewrite",
        "overhaul",
    }
)

_SIMPLE_KEYWORDS = frozenset(
    {
        "typo",
        "rename",
        "bump",
        "version",
        "readme",
        "comment",
        "single file",
        "one file",
        "minor",
    }
)


def classify_complexity(
    description: str,
    ac_count: int = 0,
    file_hint: int = 0,
) -> ComplexityLevel:
    """Classify task complexity from description and metadata.

    Heuristic pre-screening — no LLM cost. Defaults to MEDIUM if ambiguous.

    Args:
        description: Task description or Jira summary.
        ac_count: Number of acceptance criteria (0 if unknown).
        file_hint: Estimated number of files to touch (0 if unknown).
    """
    lower = description.lower()

    # Keyword signals
    if any(kw in lower for kw in _COMPLEX_KEYWORDS):
        return ComplexityLevel.COMPLEX
    if any(kw in lower for kw in _SIMPLE_KEYWORDS):
        return ComplexityLevel.SIMPLE

    # AC count
    if ac_count >= 4:
        return ComplexityLevel.COMPLEX
    if ac_count >= 2:
        return ComplexityLevel.MEDIUM

    # File hint
    if file_hint >= 5:
        return ComplexityLevel.COMPLEX
    if file_hint <= 1 and file_hint > 0:
        return ComplexityLevel.SIMPLE

    # Default
    return ComplexityLevel.MEDIUM


# --- Gate configuration ---


@dataclass
class GateSettings:
    """Settings for a single gate."""

    enabled: bool = True
    skip_for: list[str] = field(default_factory=list)  # complexity levels that skip this gate
    skip_in: list[str] = field(default_factory=list)  # run modes that skip this gate


@dataclass
class GateConfig:
    """Loaded from YAML, controls which gates are active."""

    gates: dict[str, GateSettings] = field(default_factory=dict)
    run_mode: str = "interactive"

    def should_interrupt(self, gate_name: str, complexity: str = "") -> bool:
        """Returns True if this gate should pause for human input."""
        gate = self.gates.get(gate_name)
        if gate is None:
            return True  # unknown gate → default to interrupting

        if not gate.enabled:
            return False
        if self.run_mode in gate.skip_in:
            return False
        return not (complexity and complexity in gate.skip_for)

    @classmethod
    def from_yaml(cls, path: str, run_mode: str = "interactive") -> GateConfig:
        """Load gate config from YAML, applying mode-specific overrides."""
        if not os.path.exists(path):
            return cls(run_mode=run_mode)

        with open(path) as f:
            raw = yaml.safe_load(f) or {}

        # Parse gate definitions
        gates: dict[str, GateSettings] = {}
        for gate_name, gate_raw in raw.get("gates", {}).items():
            gates[gate_name] = GateSettings(
                enabled=gate_raw.get("enabled", True),
                skip_for=gate_raw.get("skip_for", []),
                skip_in=gate_raw.get("skip_in", []),
            )

        # Apply mode-specific overrides
        mode_overrides = raw.get("modes", {}).get(run_mode, {}).get("gates", {})
        for gate_name, overrides in mode_overrides.items():
            if gate_name not in gates:
                gates[gate_name] = GateSettings()
            if "enabled" in overrides:
                gates[gate_name].enabled = overrides["enabled"]

        return cls(gates=gates, run_mode=run_mode)


# --- Unified GoConfig ---


@dataclass
class ContextPaths:
    """Well-known paths to project context docs the graph reads at init."""

    brief: str = "docs/brief.md"
    architecture: str = "docs/designs/architecture.md"
    roadmap: str = "docs/roadmap/archive/master-roadmap.DO-NOT-EDIT.md"


@dataclass
class GoModelConfig:
    """Per-phase model fallback chains."""

    research: list[str] = field(default_factory=lambda: ["opus", "sonnet"])
    plan: list[str] = field(default_factory=lambda: ["opus", "sonnet"])
    implement: list[str] = field(default_factory=lambda: ["opus", "sonnet"])
    review: list[str] = field(default_factory=lambda: ["sonnet", "haiku"])
    triage: list[str] = field(default_factory=lambda: ["haiku", "sonnet"])


@dataclass
class GoTimeoutConfig:
    """Per-phase and total wall-clock timeouts (seconds)."""

    research_s: int = 300
    plan_s: int = 180
    implement_s: int = 600
    review_s: int = 180
    total_s: int = 3600


@dataclass
class VerificationConfig:
    """Controls which verification steps run."""

    inner_tools: bool = True
    outer_build: bool = True
    outer_tests: bool = True


@dataclass
class GoRetryConfig:
    """Implement-review retry loop settings.

    ``max_implement_review_cycles`` is one budget for every automatic route back to
    implement: a verify failure and a review rejection each spend from the same
    ``retry_count``, and a human UAT rejection adds to it too. Once it is spent, the
    next failure escalates to the UAT gate whatever its cause.
    """

    max_implement_review_cycles: int = 3
    implement_max_turns: int = 15  # Max turns for Claude in implement_flow
    rollback_strategy: str = "git_checkpoint"


@dataclass
class GoReflectionConfig:
    """Reflection caps for the go graph."""

    l3_max_per_run: int = 8
    l4_max_per_run: int = 4
    max_llm_reflections: int = 8
    l3_model: str = "haiku"
    l4_model: str = "sonnet"


@dataclass
class PhaseTriageConfig:
    """Phase-boundary triage (semantic quality checks between phases)."""

    enabled: bool = True
    score_threshold: int = 4
    skip_in: list[str] = field(default_factory=list)


@dataclass
class WatchdogConfig:
    """Per-mode wall-clock limits (seconds)."""

    interactive_s: int = 3600
    ci_s: int = 1800
    smoke_s: int = 600
    yolo_s: int = 3600


class GoConfigValidationError(ValueError):
    """Raised when a go config has contradictory or invalid settings."""


@dataclass
class GoConfig:
    """Unified configuration for the go graph pipeline.

    Consolidates gates, models, timeouts, verification, retry, reflection,
    phase triage, watchdog, and project context paths into a single object.
    """

    base_branch: str = "main"  # Target branch for PRs / direct commits (default: main)
    stack_override: str = ""  # Override auto-detected stack (rust/node/python/auto)
    pr_mode: str = "direct"  # "direct" = commit to base branch, "pr" = per-task branch + PR
    research_config_path: str = "configs/research_normal.yaml"
    context: ContextPaths = field(default_factory=ContextPaths)
    gates: GateConfig = field(default_factory=GateConfig)
    models: GoModelConfig = field(default_factory=GoModelConfig)
    timeouts: GoTimeoutConfig = field(default_factory=GoTimeoutConfig)
    verification: VerificationConfig = field(default_factory=VerificationConfig)
    retry: GoRetryConfig = field(default_factory=GoRetryConfig)
    reflection: GoReflectionConfig = field(default_factory=GoReflectionConfig)
    phase_triage: PhaseTriageConfig = field(default_factory=PhaseTriageConfig)
    watchdog: WatchdogConfig = field(default_factory=WatchdogConfig)

    def to_dict(self) -> dict:
        """Serialize to dict for state storage."""
        d = asdict(self)
        # GateConfig has special structure — serialize manually
        d["gates"] = {
            "gates": {name: asdict(gs) for name, gs in self.gates.gates.items()},
            "run_mode": self.gates.run_mode,
        }
        return d

    @staticmethod
    def from_dict(d: dict) -> GoConfig:
        """Deserialize from dict (e.g., from state)."""
        gates_raw = d.get("gates", {})
        gate_settings = {}
        for name, gs in gates_raw.get("gates", {}).items():
            gate_settings[name] = GateSettings(**gs)

        return GoConfig(
            base_branch=d.get("base_branch", "main"),
            stack_override=d.get("stack_override", ""),
            pr_mode=d.get("pr_mode", "direct"),
            research_config_path=d.get("research_config_path", "configs/research_normal.yaml"),
            context=ContextPaths(**d.get("context", {})),
            gates=GateConfig(
                gates=gate_settings,
                run_mode=gates_raw.get("run_mode", "interactive"),
            ),
            models=GoModelConfig(**d.get("models", {})),
            timeouts=GoTimeoutConfig(**d.get("timeouts", {})),
            verification=VerificationConfig(**d.get("verification", {})),
            retry=GoRetryConfig(**d.get("retry", {})),
            reflection=GoReflectionConfig(**d.get("reflection", {})),
            phase_triage=PhaseTriageConfig(**d.get("phase_triage", {})),
            watchdog=WatchdogConfig(**d.get("watchdog", {})),
        )


def _validate_go_config(cfg: GoConfig, source: str) -> None:
    """Validate go config consistency. Raises GoConfigValidationError on problems."""
    errors: list[str] = []

    if cfg.retry.max_implement_review_cycles < 0:
        errors.append("retry.max_implement_review_cycles must be >= 0")

    # Check for empty model lists in any phase
    for phase in ("research", "plan", "implement", "review", "triage"):
        models = getattr(cfg.models, phase)
        if isinstance(models, list) and len(models) == 0:
            errors.append(f"models.{phase} is empty — at least one model required")

    if errors:
        header = f"Invalid go config ({source}):"
        raise GoConfigValidationError(f"{header}\n  - " + "\n  - ".join(errors))


def load_go_config(
    path: str | None = None,
    *,
    run_mode: str = "interactive",
) -> GoConfig:
    """Load go config from YAML. Falls back to defaults for missing fields.

    Args:
        path: Path to YAML config file. None returns defaults.
        run_mode: Run mode for gate behavior (interactive/ci/smoke/yolo).
    """
    if path is None:
        if os.path.exists(DEFAULT_GO_CONFIG_PATH):
            return load_go_config(DEFAULT_GO_CONFIG_PATH, run_mode=run_mode)
        return GoConfig()

    if not os.path.exists(path):
        raise FileNotFoundError(f"Go config not found: {path}")

    with open(path) as f:
        raw = yaml.safe_load(f) or {}

    # Parse gates with mode overrides (reuse GateConfig.from_yaml logic inline)
    gate_settings: dict[str, GateSettings] = {}
    for gate_name, gate_raw in raw.get("gates", {}).items():
        gate_settings[gate_name] = GateSettings(
            enabled=gate_raw.get("enabled", True),
            skip_for=gate_raw.get("skip_for", []),
            skip_in=gate_raw.get("skip_in", []),
        )
    mode_overrides = raw.get("modes", {}).get(run_mode, {}).get("gates", {})
    for gate_name, overrides in mode_overrides.items():
        if gate_name not in gate_settings:
            gate_settings[gate_name] = GateSettings()
        if "enabled" in overrides:
            gate_settings[gate_name].enabled = overrides["enabled"]

    cfg = GoConfig(
        base_branch=raw.get("base_branch", "main"),
        stack_override=raw.get("stack_override", ""),
        pr_mode=raw.get("pr_mode", "direct"),
        research_config_path=raw.get("research_config_path", "configs/research_normal.yaml"),
        context=ContextPaths(**raw.get("context", {})),
        gates=GateConfig(gates=gate_settings, run_mode=run_mode),
        models=GoModelConfig(**raw.get("models", {})),
        timeouts=GoTimeoutConfig(**raw.get("timeouts", {})),
        verification=VerificationConfig(**raw.get("verification", {})),
        retry=GoRetryConfig(**raw.get("retry", {})),
        reflection=GoReflectionConfig(**raw.get("reflection", {})),
        phase_triage=PhaseTriageConfig(**raw.get("phase_triage", {})),
        watchdog=WatchdogConfig(**raw.get("watchdog", {})),
    )
    _validate_go_config(cfg, path)
    return cfg


# --- State contracts ---


@dataclass
class ResearchInput:
    """What the research flow node receives."""

    query: str
    jira_description: str = ""
    depth: str = "normal"


@dataclass
class ResearchOutput:
    """What the research flow node produces."""

    findings: str = ""
    relevant_files: list[str] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)


@dataclass
class PlanInput:
    """What the plan flow node receives."""

    research: ResearchOutput = field(default_factory=ResearchOutput)
    jira_spec: str = ""
    past_friction: str = ""
    repo_skeleton: str = ""


@dataclass
class PlanOutput:
    """What the plan flow node produces."""

    targets: list[dict] = field(default_factory=list)  # [{file, symbol, intent, constraints}]
    test_specs: list[str] = field(default_factory=list)
    intent_summary: str = ""
    negative_knowledge: str = ""


@dataclass
class ImplementInput:
    """What the implement flow node receives."""

    plan: PlanOutput = field(default_factory=PlanOutput)
    jira_context: str = ""
    repo_skeleton: str = ""
    review_feedback: str = ""  # empty on first attempt, populated on retry


@dataclass
class ImplementOutput:
    """What the implement flow node produces."""

    changed_files: list[str] = field(default_factory=list)
    git_diff: str = ""
    inner_tool_results: dict = field(default_factory=dict)
    test_pass: bool = False


@dataclass
class VerifyInput:
    """What the outer verification node receives."""

    changed_files: list[str] = field(default_factory=list)
    compilation_targets: list[str] = field(default_factory=list)


@dataclass
class VerifyOutput:
    """What the outer verification node produces."""

    build_pass: bool = False
    test_pass: bool = False
    errors: list[dict] = field(default_factory=list)  # [{file, line, message, severity}]


@dataclass
class ReviewInput:
    """What the review flow node receives."""

    git_diff: str = ""
    changed_files: list[str] = field(default_factory=list)
    verify: VerifyOutput = field(default_factory=VerifyOutput)
    plan_intent: str = ""
    test_specs: list[str] = field(default_factory=list)


@dataclass
class ReviewOutput:
    """What the review flow node produces."""

    approved: bool = False
    findings: list[dict] = field(
        default_factory=list
    )  # [{file, line, issue, severity, suggestion}]
    summary: str = ""


# --- Project stack detection ---


@dataclass
class ProjectStack:
    """Build/test commands for a detected project type.

    Provides the commands the go graph pipeline needs to build, check,
    lint, and test a project — regardless of language.
    """

    name: str  # rust, node, python, unknown
    check_cmd: list[str] = field(default_factory=list)  # quick syntax/type check
    build_cmd: list[str] = field(default_factory=list)  # full build
    test_cmd: list[str] = field(default_factory=list)  # run tests
    lint_cmd: list[str] = field(default_factory=list)  # linter
    file_ext: str = ""  # example extension for prompts (e.g., ".rs", ".ts")

    @property
    def check_description(self) -> str:
        return " ".join(self.check_cmd) if self.check_cmd else "(no check command)"

    @property
    def build_description(self) -> str:
        return " ".join(self.build_cmd) if self.build_cmd else "(no build command)"

    @property
    def test_description(self) -> str:
        return " ".join(self.test_cmd) if self.test_cmd else "(no test command)"

    @property
    def lint_description(self) -> str:
        return " ".join(self.lint_cmd) if self.lint_cmd else "(no lint command)"

    def implement_instructions(self) -> str:
        """Generate language-appropriate instructions for the implement prompt."""
        lines = []
        step = 1
        lines.append(f"{step}. Implement the changes described in the targets")
        if self.check_cmd:
            step += 1
            lines.append(
                f"{step}. Use `{self.check_description}` after each file change to verify correctness"
            )
        if self.lint_cmd:
            step += 1
            lines.append(f"{step}. Use `{self.lint_description}` to check for lint issues")
        if self.test_cmd:
            step += 1
            lines.append(f"{step}. Run `{self.test_description}` to verify tests pass")
        step += 1
        lines.append(
            f"{step}. Stop when all test specifications are addressed"
            + (f" and {self.check_description} passes" if self.check_cmd else "")
        )
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "check_cmd": self.check_cmd,
            "build_cmd": self.build_cmd,
            "test_cmd": self.test_cmd,
            "lint_cmd": self.lint_cmd,
            "file_ext": self.file_ext,
        }

    @classmethod
    def from_dict(cls, d: dict) -> ProjectStack:
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# Pre-defined stacks
STACK_RUST = ProjectStack(
    name="rust",
    check_cmd=["cargo", "check", "--message-format=json"],
    build_cmd=["cargo", "build", "--workspace", "--message-format=json"],
    test_cmd=["cargo", "test", "--workspace"],
    lint_cmd=["cargo", "clippy", "--message-format=json"],
    file_ext=".rs",
)

STACK_NODE = ProjectStack(
    name="node",
    check_cmd=["npx", "tsc", "--noEmit"],
    build_cmd=["npm", "run", "build"],
    test_cmd=["npm", "test"],
    lint_cmd=["npx", "eslint", "."],
    file_ext=".ts",
)

STACK_PYTHON = ProjectStack(
    name="python",
    check_cmd=["ruff", "check", "src/", "tests/"],
    build_cmd=[],  # Python doesn't compile
    test_cmd=["pytest"],
    lint_cmd=["ruff", "check", "src/", "tests/"],
    file_ext=".py",
)

STACK_UNKNOWN = ProjectStack(
    name="unknown",
    check_cmd=[],
    build_cmd=[],
    test_cmd=[],
    lint_cmd=[],
    file_ext="",
)


def _detect_node_stack(project_root: str) -> ProjectStack:
    """Build a Node stack tailored to the project's actual package.json scripts.

    Only includes commands for scripts that actually exist (build, test, lint).
    Also checks for tsconfig.json to decide whether tsc check is appropriate.
    """
    import json

    pkg_path = os.path.join(project_root, "package.json")
    try:
        with open(pkg_path) as f:
            pkg = json.load(f)
    except (OSError, json.JSONDecodeError):
        return STACK_NODE  # fallback to defaults

    scripts = pkg.get("scripts", {})
    has_ts = os.path.exists(os.path.join(project_root, "tsconfig.json"))

    return ProjectStack(
        name="node",
        check_cmd=["npx", "tsc", "--noEmit"] if has_ts else [],
        build_cmd=["npm", "run", "build"] if "build" in scripts else [],
        test_cmd=["npm", "test"] if "test" in scripts else [],
        lint_cmd=["npx", "eslint", "."] if "lint" in scripts else [],
        file_ext=".ts" if has_ts else ".js",
    )


def _detect_python_stack(project_root: str) -> ProjectStack:
    """Build a Python stack checking for actual tool availability."""
    has_tests_dir = os.path.exists(os.path.join(project_root, "tests"))
    has_src_dir = os.path.exists(os.path.join(project_root, "src"))
    check_paths = []
    if has_src_dir:
        check_paths.append("src/")
    if has_tests_dir:
        check_paths.append("tests/")

    return ProjectStack(
        name="python",
        check_cmd=["ruff", "check"] + check_paths if check_paths else [],
        build_cmd=[],
        test_cmd=["pytest"] if has_tests_dir else [],
        lint_cmd=["ruff", "check"] + check_paths if check_paths else [],
        file_ext=".py",
    )


def detect_project_stack(project_root: str) -> ProjectStack:
    """Detect the project's build stack from config files in project_root.

    Checks for Cargo.toml, package.json, pyproject.toml in that order.
    Returns a stack tailored to the project's actual scripts/tools.
    """
    if not project_root:
        return STACK_UNKNOWN

    if os.path.exists(os.path.join(project_root, "Cargo.toml")):
        return STACK_RUST  # Rust tooling is consistent, no probing needed
    if os.path.exists(os.path.join(project_root, "package.json")):
        return _detect_node_stack(project_root)
    if os.path.exists(os.path.join(project_root, "pyproject.toml")):
        return _detect_python_stack(project_root)
    return STACK_UNKNOWN
