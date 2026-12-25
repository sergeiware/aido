"""Research configuration — YAML-driven, with model fallback chains.

Every model field is a list: first entry is primary, rest are fallbacks.
invoke_with_fallback() tries each model in sequence until one succeeds.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path

import structlog
import yaml

from aido.cli_backends import (
    CTX_HISTORY,
    CTX_MAX_HISTORY,
    CTX_PRIMARY,
    CTX_SECONDARY,
    CLIResponse,
)
from aido.depth import MODE_DUAL, MODE_SOLO
from aido.families import Family, UnknownModelFamilyError, resolve_family

log = structlog.get_logger("aido.research_config")


def resolve_spec_family(spec: Mapping[str, object]) -> Family:
    """Resolve a graph-node family explicitly, or from its model alias when omitted."""
    named = spec.get("family")
    if named is not None:
        try:
            return named if isinstance(named, Family) else Family(str(named).lower())
        except ValueError as error:
            raise UnknownModelFamilyError(
                f"No adapter is registered for family {named!r}"
            ) from error
    model = spec.get("model")
    if isinstance(model, list):
        model = model[0] if model else None
    if not isinstance(model, str) or not model:
        raise UnknownModelFamilyError(
            "Graph node spec has no model alias from which to resolve a family"
        )
    return resolve_family(model)


@dataclass
class ClaudeResearcherConfig:
    search_prompt_model: list[str] = field(default_factory=lambda: ["opus", "sonnet"])
    initial_queries: int = 4
    search_model: list[str] = field(
        default_factory=lambda: [
            "gemini-3-flash-low",
            "gemini-3-flash-medium",
        ]
    )
    search_sources_per_round: int = 10
    max_search_iterations: int = 10
    analysis_model: list[str] = field(default_factory=lambda: ["opus", "sonnet"])
    compile_model: list[str] = field(default_factory=lambda: ["opus", "sonnet"])


@dataclass
class GeminiResearcherConfig:
    model: list[str] = field(
        default_factory=lambda: [
            "deep-think",
            "gemini-3.1-pro-low",
            "gemini-3-flash-low",
            "gemini-3-flash-medium",
        ]
    )
    internal_search_queries: int = 4
    internal_gap_queries: int = 3
    target_sources: int = 10
    max_external_iterations: int = 3


@dataclass
class SynthesisConfig:
    model: list[str] = field(default_factory=lambda: ["opus", "sonnet"])
    input_cap: int = 0  # Max chars of report_content fed to synthesis (0 = no cap)
    summarize_model: list[str] = field(
        default_factory=lambda: ["haiku", "sonnet"]
    )  # Model for cap summarization
    summarize_history_model: list[str] = field(
        default_factory=lambda: ["haiku", "sonnet"]
    )  # Model for loop history summarization
    convergence_threshold: float = 0.05  # Stop looping if report grew less than this ratio
    size_regression_threshold: float = (
        0.5  # Reject synthesis if output < this fraction of prior report
    )
    gap_analysis_input_cap: int = 30000  # Max chars of synthesis fed to gap analysis prompt


@dataclass
class PromptStyleConfig:
    """Controls prompt complexity and research depth/breadth.

    ``search_breadth`` is a prompt-text-only hint — it affects the wording of
    search instructions but does not control any numeric parameter.
    """

    craft_prompt: str = "standard"  # "none" | "brief" | "standard" | "thorough"
    craft_prompt_model: list[str] = field(
        default_factory=lambda: ["haiku", "sonnet"]
    )  # Model for brief prompt crafting
    detail_level: str = "standard"  # "brief" | "standard" | "thorough"
    source_format: str = "structured"  # "minimal" | "structured" | "detailed"
    search_breadth: str = "balanced"  # "narrow" | "balanced" | "broad"
    citation_mode: str = "standard"  # "off" | "standard" | "strict"
    synthesis_anchor: str = ""  # Hard-locked instruction injected into every synthesis prompt (immune to crafting/loops)


@dataclass
class TimeoutConfig:
    claude_call_s: int = 120  # Per-call timeout for Claude CLI
    gemini_call_s: int = 180  # Per-call timeout for Gemini CLI
    mcp_call_s: int = 120  # Per-call timeout for MCP Gemini calls (quick graph N2)
    synthesis_call_s: int = 0  # Synthesis timeout (0 = use claude_call_s as fallback)
    compile_call_s: int = 0  # Compile timeout (0 = use claude_call_s as fallback)
    total_run_s: int = 3600  # Safety-net wall-clock timeout (0 = no limit); gap_analysis_min_remaining_s is the primary control
    gap_analysis_min_remaining_s: int = (
        360  # Skip gap_analysis if remaining time < this (0 = never skip)
    )


@dataclass
class ContextConfig:
    primary: int = CTX_PRIMARY
    secondary: int = CTX_SECONDARY
    history: int = CTX_HISTORY
    max_history: int = CTX_MAX_HISTORY


@dataclass
class RetryConfig:
    """Retry settings for various graph stages.

    Three retry layers:
    1. **Per-model CLI retries** (``cli_timeout_retries``): within invoke_with_fallback,
       retry the same model's CLI on timeout before escalating to REST API.
    2. **Per-node Claude retries** (``claude_*``): retry Claude calls at each node.
    3. **Node-level retries** (``researcher``, ``craft_prompt``, ``synthesis``):
       retry the entire node function.
    """

    # Gemini fallback chain: CLI retries per model before trying API
    cli_timeout_retries: int = 1

    # Per-node Claude retry counts (how many times to retry each Claude call)
    claude_craft_prompt: int = 1
    claude_search_prompt: int = 1
    claude_analysis: int = 1
    claude_compile: int = 1
    claude_synthesize_prompts: int = 1
    claude_synthesis: int = 1
    claude_gap_analysis: int = 1
    claude_summarize_history: int = 1

    # Node-level retries (retry the entire node function)
    researcher: int = 2  # Max retries for researcher nodes (claude/gemini)
    craft_prompt: int = 1  # Max retries for prompt crafting nodes
    synthesis: int = 1  # Max retries for synthesis node


@dataclass
class ClaudeApiThinkingConfig:
    """Per-node thinking budget_tokens for direct Anthropic API calls.

    0 = fall back to claude_thinking effort -> _EFFORT_TO_BUDGET mapping.
    """

    craft_prompt: int = 0
    search_prompt: int = 0
    researcher: int = 0
    synthesis: int = 0
    gap_analysis: int = 0
    summarize_history: int = 0


@dataclass
class ClaudeApiConfig:
    """Config for _APIBackend (direct Anthropic SDK) calls.

    Takes precedence over claude_thinking when backend.supports_thinking is True.
    max_tokens=0 uses _call_with_api_backend default (8192).
    """

    max_tokens: int = 0
    thinking: ClaudeApiThinkingConfig = field(default_factory=ClaudeApiThinkingConfig)


@dataclass
class ClaudeThinkingConfig:
    """Per-node Claude effort levels (maps to --effort CLI flag).

    Valid values: "low", "medium", "high", "max", or "" (no flag = Claude decides).
    """

    craft_prompt: str = "low"
    search_prompt: str = "low"
    researcher: str = "medium"  # analysis + compile phases
    synthesis: str = "high"
    gap_analysis: str = "medium"
    summarize_history: str = "low"


@dataclass
class MonitoringConfig:
    """Built-in graph monitoring — checks run after every N node completions."""

    enabled: bool = True
    interval_nodes: int = 1  # Check every N node completions
    time_budget_warn_pct: int = 90  # Warn when N% of total_timeout_s consumed
    node_stall_threshold_s: int = 300  # Warn if single node exceeds this (seconds)
    max_consecutive_empty: int = 2  # Warn after N consecutive empty results
    log_burn_rate: bool = True  # Include token burn rate in status line
    quota_refresh_interval_nodes: int = 5  # Re-check quota API every N nodes (0 = disabled)


@dataclass
class SPRTConfig:
    """SPRT early-stopping config (E3). Stops adversarial rounds when challenge_count drops low."""

    enabled: bool = True
    min_rounds: int = 1  # Minimum rounds before SPRT can fire
    min_new_findings: int = 2  # Stop if fewer new findings than this threshold
    consecutive_rounds: int = 2  # Must be below threshold for this many consecutive rounds


@dataclass
class RetrievalToolsConfig:
    """Retrieval tool suite config (E4). Controls which modalities are available to researchers."""

    keyword: bool = True  # Keyword web search (BM25 / Gemini native)
    direct_read: bool = True  # Fetch and read a specific URL directly
    semantic: bool = False  # Semantic vector search (requires embedding infra)


@dataclass
class ExtensionsConfig:
    """v2 extension feature flags (D10). Zero-cost extensions default-on; paid opt-in."""

    scratchpad: bool = True  # E1: per-worker structured summaries
    adversarial_critic: bool = False  # E2: adversarial cross-review framing (costs tokens)
    sprt: bool = True  # E3: SPRT early stopping (pure Python, zero cost)
    iew_voting: bool = True  # E5: MoA confidence-weighted aggregation (pure Python)


@dataclass
class BudgetConfig:
    """Dual budget caps (D9). Hard limits on Claude tokens and Gemini paid API spend."""

    claude_tokens: int = 0  # 0 = uncapped
    gemini_api_usd: float = 0.0  # 0.0 = uncapped (only Gemini paid API calls count)


@dataclass
class CriticSpec:
    """Single critic instance spec for T-10 unified round architecture."""

    model: str = "sonnet"
    perspective: str = "contrarian"
    effort: str = "medium"
    params: dict = field(default_factory=dict)


@dataclass
class ResearcherConfig:
    """Config for the T-10 researcher_node API tool-use loop."""

    max_rounds: int = 10
    min_rounds: int = 1
    effort: str = "high"
    model: list[str] = field(default_factory=lambda: ["opus", "sonnet"])
    # TASK-0 quick-slice: model used for the decoupled web_search sub-call /
    # result summarization (Foundry-served). Default "haiku" preserves prior
    # hardcoded behavior; depth configs raise it to "sonnet" for fidelity on
    # complex/technical sources. (Full migration of remaining hardcoded model
    # values to config is tracked in TASK-0.)
    web_search_model: str = "haiku"
    # TASK-0: retrieval contract + bounded self-heal (all config-driven).
    require_retrieval: bool = True
    min_retrieval_calls: int = 1
    max_retrieval_retries: int = 2
    retrieval_mandate_enabled: bool = True


@dataclass
class BackendConfig:
    """Claude backend selection (TASK-0 D10, OQ2).

    backend: auto | api | vertex | cc_agent | api_with_cc_fallback | disabled
    auto reads ANTHROPIC_API_KEY / ANTHROPIC_FOUNDRY_API_KEY first, then
    ANTHROPIC_VERTEX_PROJECT_ID, then falls back to cc_agent.
    base_url: optional gateway URL (e.g. Foundry); if absent, reads ANTHROPIC_FOUNDRY_BASE_URL.
    """

    backend: str = "auto"
    api_key: str | None = None
    base_url: str | None = None


# Exported defaults for critics.py — single source of truth for cross-family model strings.
CRITIC_DEFAULT_MODEL_MAP: dict = {"dual": "gemini-3-flash-low"}
CRITIC_DEFAULT_HETEROGENEOUS_MODEL: str = "gemini-3-flash-low"


@dataclass
class WorkerSpec:
    """One Stage-1 researcher worker (TASK-0 D3/D4).

    ``model`` is a fallback chain — first entry is primary, rest are fallbacks.
    ``retrieval`` is the retrieval strategy: "shared" | "native" | "auto" (D5).
    """

    model: list = field(default_factory=lambda: ["sonnet"])
    retrieval: str = "auto"


@dataclass
class Stage1WorkersConfig:
    """Supersedes ``mode`` + ``claude_researcher_enabled`` (TASK-0 D4 / TASK-0 AD-7).

    ``specs`` is the ordered list of researcher workers. ``len(specs) == 1`` → solo,
    ``len(specs) == 2`` → dual. Empty specs list falls back to the legacy-shim.
    ``require`` controls synthesis success policy: "all" preserves the old dual
    "both must succeed" semantics; "any" allows synthesis on partial results.
    """

    specs: list = field(default_factory=list)
    require: str = "all"


@dataclass
class CriticsConfig:
    """Critics config for T-10 unified round architecture.

    Replaces Stage2CriticsConfig. Adds specs (explicit CriticSpec list) and
    deliberation_rounds. perspectives/heterogeneous shorthand flags expand to
    specs at load time when specs is empty.

    Combinations (shorthand flags, when specs=[]):
      perspectives=True,  heterogeneous=False → multi-perspective batch (Claude only)
      perspectives=False, heterogeneous=True  → two-model cross-review
      perspectives=True,  heterogeneous=True  → batch critics, then cross-review
      perspectives=False, heterogeneous=False → critics disabled

    model: Claude model(s) for batch critics and the Claude side of cross-review.
      Accepts aliases (opus/sonnet/haiku) or full model IDs.
    """

    perspectives: bool = True
    heterogeneous: bool = False
    model: list = field(default_factory=lambda: ["sonnet"])
    web_search: bool = False
    max_searches_per_critic: int = 3
    # Vantage points per depth tier. Keys: "deep", "thorough", "normal".
    vantage_points: dict = field(
        default_factory=lambda: {
            "deep": ["conventional", "contrarian", "historical", "adjacent", "skeptic"],
            "thorough": ["contrarian", "skeptic", "adjacent"],
            "normal": [],
        }
    )
    # T-10 additions
    specs: list = field(default_factory=list)  # list of CriticSpec dicts; empty → use flags
    deliberation_rounds: int = 0  # 0 = skip deliberation


# Backward compat alias — existing code and tests that reference Stage2CriticsConfig still work
Stage2CriticsConfig = CriticsConfig


@dataclass
class CitationValidationConfig:
    """Citation validation config (TASK-0 D11)."""

    enabled: bool = False
    parallel_workers: int = 4
    nli_model: str = "minicheck"
    minicheck_haiku_fallback: bool = True
    minicheck_threshold_pass: float = 0.75
    minicheck_threshold_fail: float = 0.40
    web_claim_check: bool = False
    timeout_s: int = 120


@dataclass
class WebFetchConfig:
    """Web fetch / ExtractorChain config (TASK-0 D5, OQ5)."""

    extractors: list = field(default_factory=lambda: ["trafilatura", "markdownify"])
    cache_ttl_s: int = 3600
    max_cache_entries: int = 200
    timeout_s: int = 30
    max_body_bytes: int = 5_242_880  # 5 MB
    max_extract_chars: int = 50_000
    trusted_domains: list = field(default_factory=list)


@dataclass
class ProvenanceConfig:
    """Research provenance ledger config.

    Controls claim→quote extraction (T-04) and quote→claim validation (T-05).
    The ledger persists to a git-tracked ``<doc>.provenance.jsonl`` sidecar (D7).
    """

    enabled: bool = True
    # Sonnet-primary: provenance is an accuracy-critical, low-volume validation
    # task (claim→quote extraction + NLI verdicts), so it should not depend on
    # the least-capable model. Sonnet supports extended thinking (better
    # extraction/NLI); haiku is the fallback (now works thinking-less after the
    # model_supports_thinking gate — it 400'd on adaptive thinking before).
    extraction_model: list = field(default_factory=lambda: ["sonnet", "haiku"])
    max_claims: int = 30  # cap claims extracted per run (cost/latency bound)
    # TASK-0 T-04: dedicated back-fill ceiling for provenance_fetch_node. Split from
    # max_claims so a normal deep run fetches ALL surfaced URLs (native + decoupled)
    # into the ledger instead of silently truncating at the extraction cap. This is an
    # extreme-runaway guard only — provenance_fetch_node warns loudly when it bites.
    max_backfill_urls: int = 200
    min_quote_chars: int = 20  # ignore trivially short "quotes"
    nli_pass_threshold: float = 0.75  # min ENTAILMENT score to tag SUPPORTED (else PLAUSIBLE)
    haiku_fallback: bool = True  # use haiku_classify when local NLI errors/SKIPs
    # TASK-0: model chain for the backend-routed haiku entailment fallback. Routed
    # through aido's backend abstraction (alias-resolved per provider), so it works on
    # machines with no direct Anthropic key (e.g. Vertex+Foundry) where roberta is absent.
    nli_haiku_model: list = field(default_factory=lambda: ["haiku", "sonnet"])


@dataclass
class CitationEnforcementConfig:
    """Citation-enforcement gate + bounded self-healing loop config (TASK-0 T-7/T-8).

    The gate runs after ``verify_and_remediate`` and deterministically blocks any
    ``[VERIFIABLE]`` whose URL is missing / not-in-provenance / unvalidated,
    then either backfills+repairs (bounded loop) or classify-and-tags on
    exhaustion. ``max_repair_attempts`` is the named, config-tunable bound
    (default mirrors ``CITATION_REPAIR_MAX_ATTEMPTS``); higher caps add latency
    with ~0 recovery yield.
    """

    enabled: bool = True
    max_repair_attempts: int = 2  # CITATION_REPAIR_MAX_ATTEMPTS — 2 loop passes
    validate_urls: bool = True  # T-3: live-validate fetched source URLs
    url_validate_timeout_s: int = 10


@dataclass
class CommitReportConfig:
    """commit_report git-commit behavior.

    ``commit_report_node`` writes the research doc to disk *before* the git step,
    so a commit failure never loses the artifact. A benign ``nothing to commit``
    (idempotent re-run / refine with no net change) is logged at INFO; a real
    failure (pre-commit-hook rejection, git error, failed ``git add``) is logged
    loudly at ERROR and surfaced in the run summary + ``commit_status`` state.

    ``fail_on_commit_error`` controls whether a *real* failure also aborts the
    run (raises ``SystemExit``). Default False (log-loud-and-continue, since the
    doc is safe and commit_report is the terminal node); set True for autonomous
    pipelines that want a non-zero exit to halt the chain on any commit failure.
    """

    fail_on_commit_error: bool = False


@dataclass
class ResearchConfig:
    mode: str = "solo"  # MODE_SOLO | MODE_DUAL (from depth.py)
    depth: str = ""  # Override auto-detected depth (empty = use auto-detection)
    max_loops: int = 0  # Max synthesis loops (0 = defer to depth.py rounds)
    claude_researcher_enabled: bool = True  # D7: False = Gemini-only; Claude orchestrates only
    claude_researcher: ClaudeResearcherConfig = field(default_factory=ClaudeResearcherConfig)
    gemini_researcher: GeminiResearcherConfig = field(default_factory=GeminiResearcherConfig)
    synthesis: SynthesisConfig = field(default_factory=SynthesisConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    timeouts: TimeoutConfig = field(default_factory=TimeoutConfig)
    prompt_style: PromptStyleConfig = field(default_factory=PromptStyleConfig)
    retries: RetryConfig = field(default_factory=RetryConfig)
    claude_thinking: ClaudeThinkingConfig = field(default_factory=ClaudeThinkingConfig)
    claude_api: ClaudeApiConfig = field(default_factory=ClaudeApiConfig)
    monitoring: MonitoringConfig = field(default_factory=MonitoringConfig)
    gap_analysis: dict = field(default_factory=dict)  # {"dual": bool, "cross_review": bool}
    # v2 additions (E1–E5, D9–D10)
    scratchpad_model: list[str] = field(default_factory=lambda: ["haiku", "sonnet"])
    adversarial_critic_model: list[str] = field(default_factory=lambda: ["sonnet"])
    sprt: SPRTConfig = field(default_factory=SPRTConfig)
    retrieval_tools: RetrievalToolsConfig = field(default_factory=RetrievalToolsConfig)
    extensions: ExtensionsConfig = field(default_factory=ExtensionsConfig)
    budgets: BudgetConfig = field(default_factory=BudgetConfig)
    # TASK-0 additions
    backend: BackendConfig = field(default_factory=BackendConfig)
    stage2_critics: CriticsConfig = field(default_factory=CriticsConfig)
    citation_validation: CitationValidationConfig = field(default_factory=CitationValidationConfig)
    web_fetch: WebFetchConfig = field(default_factory=WebFetchConfig)
    # T-10 additions
    researcher: ResearcherConfig = field(default_factory=ResearcherConfig)
    critics: CriticsConfig = field(default_factory=CriticsConfig)
    # TASK-0 additions
    provenance: ProvenanceConfig = field(default_factory=ProvenanceConfig)
    # TASK-0 additions
    citation_enforcement: CitationEnforcementConfig = field(
        default_factory=CitationEnforcementConfig
    )
    # TASK-0 additions
    commit_report: CommitReportConfig = field(default_factory=CommitReportConfig)
    # TASK-0 Phase 1 — skip preflight model-alias validation (for test fixtures / CI)
    skip_config_contract_check: bool = False
    # TASK-0 Phase 4 — optional per-node model overrides; None = fall back to researcher.model
    deliberation_model: list[str] | None = None

    def to_dict(self) -> dict:
        """Serialize to dict for state storage."""
        from dataclasses import asdict

        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> ResearchConfig:
        """Deserialize from dict (e.g., from state)."""
        sprt_raw = d.get("sprt", {})
        retrieval_raw = d.get("retrieval_tools", {})
        extensions_raw = d.get("extensions", {})
        budgets_raw = d.get("budgets", {})
        backend_raw = d.get("backend", {})
        # Each field prefers its own key; falls back to the alias for backward compat.
        stage2_raw = d.get("stage2_critics") or d.get("critics", {})
        critics_raw = d.get("critics") or d.get("stage2_critics", {})
        citation_raw = d.get("citation_validation", {})
        web_fetch_raw = d.get("web_fetch", {})
        researcher_raw = d.get("researcher", {})
        provenance_raw = d.get("provenance", {})
        citation_enforcement_raw = d.get("citation_enforcement", {})
        commit_report_raw = d.get("commit_report", {})

        def _load(raw, klass):
            return (
                klass(**{k: v for k, v in raw.items() if k in klass.__dataclass_fields__})
                if raw
                else klass()
            )

        return ResearchConfig(
            mode=d.get("mode", MODE_SOLO),
            max_loops=d.get("max_loops", 0),
            claude_researcher_enabled=d.get("claude_researcher_enabled", True),
            claude_researcher=ClaudeResearcherConfig(**d.get("claude_researcher", {})),
            gemini_researcher=GeminiResearcherConfig(**d.get("gemini_researcher", {})),
            synthesis=SynthesisConfig(**d.get("synthesis", {})),
            context=ContextConfig(**d.get("context", {})),
            timeouts=TimeoutConfig(**d.get("timeouts", {})),
            prompt_style=PromptStyleConfig(**d.get("prompt_style", {})),
            retries=RetryConfig(**d.get("retries", {})),
            claude_thinking=ClaudeThinkingConfig(**d.get("claude_thinking", {})),
            claude_api=ClaudeApiConfig(
                max_tokens=d.get("claude_api", {}).get("max_tokens", 0),
                thinking=ClaudeApiThinkingConfig(**d.get("claude_api", {}).get("thinking", {})),
            ),
            monitoring=MonitoringConfig(**d.get("monitoring", {})),
            scratchpad_model=d.get("scratchpad_model", ["haiku", "sonnet"]),
            adversarial_critic_model=d.get("adversarial_critic_model", ["sonnet"]),
            sprt=_load(sprt_raw, SPRTConfig),
            retrieval_tools=_load(retrieval_raw, RetrievalToolsConfig),
            extensions=_load(extensions_raw, ExtensionsConfig),
            budgets=_load(budgets_raw, BudgetConfig),
            backend=_load(backend_raw, BackendConfig),
            stage2_critics=_load(stage2_raw, CriticsConfig),
            citation_validation=_load(citation_raw, CitationValidationConfig),
            web_fetch=_load(web_fetch_raw, WebFetchConfig),
            researcher=_load(researcher_raw, ResearcherConfig),
            critics=_load(critics_raw, CriticsConfig),
            provenance=_load(provenance_raw, ProvenanceConfig),
            citation_enforcement=_load(citation_enforcement_raw, CitationEnforcementConfig),
            commit_report=_load(commit_report_raw, CommitReportConfig),
            skip_config_contract_check=d.get("skip_config_contract_check", False),
            deliberation_model=d.get("deliberation_model"),
        )


class ConfigValidationError(ValueError):
    """Raised when a research config has contradictory or invalid settings."""


def _validate_config(cfg: ResearchConfig, source: str) -> None:
    """Validate config consistency. Raises ConfigValidationError on problems."""
    errors: list[str] = []

    if cfg.mode == MODE_DUAL and cfg.gemini_researcher.max_external_iterations == 0:
        errors.append(
            "mode is 'dual' but gemini_researcher.max_external_iterations is 0. "
            "Dual mode requires at least 1 Gemini iteration. "
            "Set mode to 'solo' or increase max_external_iterations."
        )

    if cfg.max_loops == 0 and "research" in source.lower():
        import warnings

        warnings.warn(
            f"Config ({source}) has no explicit max_loops. "
            f"Defaulting to depth-based fallback. Set max_loops explicitly "
            f"to avoid unexpected loop counts.",
            stacklevel=3,
        )

    if errors:
        header = f"Invalid research config ({source}):"
        raise ConfigValidationError(f"{header}\n  - " + "\n  - ".join(errors))


def load_research_config(path: str | None = None) -> ResearchConfig:
    """Load research config from YAML. Falls back to defaults for missing fields.

    Existing files take precedence over bundled presets addressed as
    `configs/research_<depth>.yaml`.
    """
    if not path:
        return ResearchConfig()
    config_path = os.fspath(path)
    source = Path(config_path)
    if not source.is_file() and not source.is_absolute():
        if source.parent == Path("configs"):
            resource = files("aido").joinpath("configs", source.name)
            if resource.is_file():
                source = resource
        if isinstance(source, Path) and not source.is_file():
            checkout = Path(__file__).resolve().parents[2] / source
            if checkout.is_file():
                source = checkout
    if not source.is_file():
        raise FileNotFoundError(f"Research config not found: {config_path}")

    with source.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    def _load_sub(section: str, klass):
        raw_sub = raw.get(section, {})
        valid = {k: v for k, v in raw_sub.items() if k in klass.__dataclass_fields__}
        return klass(**valid) if valid else klass()

    cfg = ResearchConfig(
        mode=raw.get("mode", MODE_DUAL),
        max_loops=raw.get("max_loops", 0),
        claude_researcher_enabled=raw.get("claude_researcher_enabled", True),
        claude_researcher=ClaudeResearcherConfig(**raw.get("claude_researcher", {})),
        gemini_researcher=GeminiResearcherConfig(**raw.get("gemini_researcher", {})),
        synthesis=SynthesisConfig(**raw.get("synthesis", {})),
        context=ContextConfig(**raw.get("context", {})),
        timeouts=TimeoutConfig(**raw.get("timeouts", {})),
        prompt_style=PromptStyleConfig(**raw.get("prompt_style", {})),
        retries=RetryConfig(**raw.get("retries", {})),
        claude_thinking=ClaudeThinkingConfig(**raw.get("claude_thinking", {})),
        claude_api=ClaudeApiConfig(
            max_tokens=raw.get("claude_api", {}).get("max_tokens", 0),
            thinking=ClaudeApiThinkingConfig(**raw.get("claude_api", {}).get("thinking", {})),
        ),
        monitoring=MonitoringConfig(**raw.get("monitoring", {})),
        gap_analysis=raw.get("gap_analysis", {}),
        scratchpad_model=raw.get("scratchpad_model", ["haiku", "sonnet"]),
        adversarial_critic_model=raw.get("adversarial_critic_model", ["sonnet"]),
        sprt=_load_sub("sprt", SPRTConfig),
        retrieval_tools=_load_sub("retrieval_tools", RetrievalToolsConfig),
        extensions=_load_sub("extensions", ExtensionsConfig),
        budgets=_load_sub("budgets", BudgetConfig),
        backend=_load_sub("backend", BackendConfig),
        stage2_critics=_load_sub(
            "critics" if "critics" in raw else "stage2_critics", CriticsConfig
        ),
        citation_validation=_load_sub("citation_validation", CitationValidationConfig),
        web_fetch=_load_sub("web_fetch", WebFetchConfig),
        researcher=_load_sub("researcher", ResearcherConfig),
        critics=_load_sub("critics" if "critics" in raw else "stage2_critics", CriticsConfig),
        skip_config_contract_check=raw.get("skip_config_contract_check", False),
        deliberation_model=raw.get("deliberation_model"),
    )
    _validate_config(cfg, config_path)

    # TASK-0 D12 — emit WARNING if the loaded config has no explicit
    # verify_and_remediate block. Default (enabled=true, model=[sonnet]) still
    # fires for the actual run, but the warning gives CC monitoring a grep
    # signal so we never silently apply the default. The warning is decoupled
    # from validation: missing field is not an error, just a notice.
    try:
        from aido.nodes.verify_and_remediate import warn_if_verify_block_missing

        warn_if_verify_block_missing(raw, config_path=config_path)
    except Exception:  # noqa: BLE001, S110 — defensive, must not break config load
        pass

    return cfg


def _is_capacity_error(error: str | None) -> bool:
    """Detect transient VS Code Code Assist capacity limits.

    These are NOT actual quota exhaustion — quota may be 78%+ remaining.
    They recover in seconds. Should NOT trigger the circuit breaker.
    """
    if not error:
        return False
    return "capacity_early_kill" in error.lower()


def _is_quota_error(error: str | None) -> bool:
    """Detect actual quota exhaustion errors (NOT transient capacity limits)."""
    if not error:
        return False
    # Capacity errors are transient — don't treat as quota
    if _is_capacity_error(error):
        return False
    lower = error.lower()
    return any(
        kw in lower
        for kw in [
            "quota",
            "rate limit",
            "rate_limit",
            "ratelimit",
            "terminalquotaerror",
            "resource exhausted",
            "resource_exhausted",
            "429",
            "too many requests",
        ]
    )


def _is_model_error(error: str | None) -> bool:
    """Detect model unavailability errors."""
    if not error:
        return False
    lower = error.lower()
    return any(
        kw in lower
        for kw in [
            "not found",
            "invalid model",
            "model not found",
            "unknown model",
            "unsupported model",
        ]
    )


def _is_timeout_error(error: str | None) -> bool:
    """Detect timeout errors from CLI stderr or subprocess."""
    if not error:
        return False
    lower = error.lower()
    return any(
        kw in lower
        for kw in [
            "timeout",
            "timed out",
            "timedout",
            "deadline exceeded",
            "deadline_exceeded",
            "timeoutexpired",
        ]
    )


# Capacity cooldown — per-family (keyed by model family string, e.g. "3x", "2.5")
_CAPACITY_COOLDOWN_S = 30
_capacity_cooldown_until: dict[str, float] = {}


def reset_capacity_cooldown() -> None:
    """Reset all capacity cooldowns (for testing)."""
    _capacity_cooldown_until.clear()


def invoke_with_fallback(
    models: list[str],
    invoke_fn: Callable[..., CLIResponse],
    prompt: str,
    *,
    min_content_length: int = 20,
    timeout_s: int | None = None,
    node_name: str = "",
    cli_retries: int = 1,
    try_api_fallback: bool = True,
    timeout_backoff: float = 1.5,
    **kwargs,
) -> CLIResponse:
    """Try each model in the fallback chain until one succeeds.

    Per-model error handling (exact sequence):
    1. Try model via CLI
    2. **Timeout** → retry CLI up to ``cli_retries`` times (logged with stage)
    3. Still fails → try same model via REST API (``api:`` prefix)
    4. API timeout → move to next model in chain
    5. Repeat from step 1 with next model

    Other error types:
    - **Quota exhausted**: try REST API for same model, then next model
    - **Model error** (not found / unsupported): skip to next model
    - **Other failure**: try REST API, then next model

    Models already prefixed with ``api:`` are routed through the REST API
    backend directly. On failure for an ``api:`` model, moves to next model.

    ``node_name`` is included in log output so failures can be traced to a
    specific graph stage. ``cli_retries`` controls how many times to retry
    the CLI before escalating to REST API (default 1).
    """
    import time as _time

    from aido.cli_backends import invoke_interactions_api, log_event
    from aido.quota_api import get_model_family
    from aido.quota_tracker import cli_quota_tracker
    from aido.telemetry import record_cli_call

    last_error = None
    attempted: list[tuple[str, str]] = []  # [(model, error), ...]
    stage = f" at {node_name}" if node_name else ""
    thread_id = kwargs.get("thread_id", "")

    def _log(msg):
        log.info("cli", msg=msg)
        log_event(msg.strip())

    _current_timeout = timeout_s

    def _try(fn, model_name):
        call_kwargs = {**kwargs}
        if _current_timeout is not None:
            call_kwargs["timeout_s"] = _current_timeout
        return fn(prompt, model=model_name, **call_kwargs)

    def _ok(resp):
        return resp.success and len((resp.content or "").strip()) >= min_content_length

    def _record(model_name, result, content_len, elapsed):
        """Record CLI call telemetry (best-effort, never raises)."""
        try:
            thinking = ""
            for lvl in ("low", "medium", "high", "minimal"):
                if lvl in model_name:
                    thinking = lvl
                    break
            record_cli_call(
                model=model_name,
                thinking_level=thinking,
                prompt_length_chars=len(prompt),
                result=result,
                content_length=content_len,
                elapsed_s=round(elapsed, 2),
                node_name=node_name,
                thread_id=thread_id,
            )
        except Exception:  # noqa: BLE001, S110 — telemetry must never break the pipeline
            pass  # telemetry must never break the pipeline

    for model in models:
        # Route api:-prefixed models through the REST API backend
        if model.startswith("api:"):
            actual_model = model[4:]
            response = _try(invoke_interactions_api, actual_model)
            if _ok(response):
                response.model = model
                return response
            error_msg = response.error or "empty/short response"
            last_error = error_msg
            _log(f"  [fallback] {model} failed{stage}: {error_msg}")
            attempted.append((model, error_msg))
            continue

        actual_model = model

        # --- Capacity cooldown: skip CLI models in the same family ---
        # Capacity errors are per-family (3.x vs 2.5). One family's cooldown
        # should not block the other.
        if actual_model.startswith("gemini-"):
            family = get_model_family(actual_model)
            cooldown_until = _capacity_cooldown_until.get(family, 0)
            if cooldown_until > _time.time():
                remaining = cooldown_until - _time.time()
                _log(
                    f"  [capacity] skipping {model}{stage} — "
                    f"{family} family CLI cooldown, {remaining:.0f}s remaining"
                )
                attempted.append((model, "capacity-cooldown-skip"))
                continue

        # --- Circuit breaker: skip Gemini CLI models when quota family is exhausted ---
        # Only applies to Gemini models (gemini-*), not Claude (opus/sonnet/haiku)
        if actual_model.startswith("gemini-"):
            family = get_model_family(actual_model)
            if cli_quota_tracker.is_exhausted(family):
                remaining = cli_quota_tracker.remaining_cooldown(family)
                _log(
                    f"  [circuit-breaker] skipping {model}{stage} — "
                    f"{family} CLI quota exhausted, {remaining:.0f}s cooldown remaining"
                )
                attempted.append((model, "circuit-breaker-skip"))
                continue

        # Step 1: Try CLI
        t0 = _time.monotonic()
        response = _try(invoke_fn, actual_model)
        elapsed = _time.monotonic() - t0

        if _ok(response):
            response.model = model
            family = get_model_family(actual_model)
            cli_quota_tracker.record_success(family)
            _capacity_cooldown_until.pop(family, None)  # CLI works — clear family cooldown
            _record(actual_model, "success", len(response.content or ""), elapsed)
            return response

        error_msg = response.error or "empty/short response"
        last_error = error_msg

        # --- Model error: skip immediately, no API fallback ---
        if _is_model_error(error_msg):
            _log(f"  [fallback] {model} unsupported{stage}, skipping")
            _record(actual_model, "model_error", 0, elapsed)
            attempted.append((model, error_msg))
            continue

        # Step 2: Timeout → retry CLI up to cli_retries times with progressive timeout
        if _is_timeout_error(error_msg):
            _record(actual_model, "timeout", len(response.content or ""), elapsed)
            # Zero-output guard: if timeout produced nothing, process was stuck
            if not (response.content or "").strip():
                _log(
                    f"  [fallback] {model} timed out with 0 output{stage} — "
                    f"skipping {cli_retries} CLI retries (process was stuck)"
                )
            else:
                for retry_num in range(cli_retries):
                    if _current_timeout is not None:
                        _current_timeout = int(_current_timeout * timeout_backoff)
                    _log(
                        f"  [fallback] {model} timed out{stage}, CLI retry {retry_num + 1}/{cli_retries} "
                        f"(timeout {_current_timeout}s)..."
                    )
                    t0 = _time.monotonic()
                    response = _try(invoke_fn, actual_model)
                    elapsed = _time.monotonic() - t0
                    if _ok(response):
                        response.model = model
                        family = get_model_family(actual_model)
                        cli_quota_tracker.record_success(family)
                        _record(actual_model, "success", len(response.content or ""), elapsed)
                        return response
                    error_msg = response.error or "empty/short response"
                    last_error = error_msg
                    _record(
                        actual_model,
                        "timeout" if _is_timeout_error(error_msg) else "other",
                        len(response.content or ""),
                        elapsed,
                    )
                    if not _is_timeout_error(error_msg):
                        break  # Different error — fall through to API
                else:
                    _log(f"  [fallback] {model} CLI retries exhausted{stage}: {error_msg}")
        elif _is_capacity_error(error_msg):
            _record(actual_model, "capacity", 0, elapsed)
            family = get_model_family(actual_model)
            _capacity_cooldown_until[family] = _time.time() + _CAPACITY_COOLDOWN_S
            _log(
                f"  [capacity] {model} capacity limit{stage} — "
                f"{family} family CLI cooldown for {_CAPACITY_COOLDOWN_S}s, API fallback active"
            )
        elif _is_quota_error(error_msg):
            _record(actual_model, "quota", 0, elapsed)
            family = get_model_family(actual_model)
            cli_quota_tracker.record_quota_hit(family)
            _log(f"  [fallback] {model} quota exhausted{stage}, {family} circuit breaker activated")
        else:
            _record(actual_model, "other", len(response.content or ""), elapsed)
            _log(f"  [fallback] {model} failed{stage}: {error_msg}")

        # Step 3: Try REST API for same model (Gemini only)
        if try_api_fallback:
            _log(f"  [fallback] CLI exhausted, trying REST API: {actual_model}{stage}")
            response = _try(invoke_interactions_api, actual_model)
            if _ok(response):
                response.model = f"api:{model}"
                return response
            api_error = response.error or "empty/short response"
            last_error = api_error
            _log(f"  [fallback] api:{model} also failed{stage}: {api_error}")
            attempted.append((model, error_msg))
            attempted.append((f"api:{model}", api_error))
        else:
            attempted.append((model, error_msg))

        # Step 4: Move to next model in chain

    tried_names = [m for m, _ in attempted]
    _log(
        f"  [fallback] All {len(models)} models exhausted{stage}. "
        f"Tried: {tried_names}. Last error: {last_error}"
    )
    return CLIResponse(
        content="",
        model=models[-1] if models else "none",
        backend="fallback-exhausted",
        success=False,
        error=f"All {len(models)} models exhausted. Tried: {attempted}. Last: {last_error}",
    )
