"""T-10: critic_node — single critic instance per CriticSpec, dispatched via Send.

Each critic_node invocation processes one CriticSpec from state["current_critic_spec"].
Multiple critic_nodes run in parallel via LangGraph Send fan-out; their outputs are
merged into state["critic_outputs"] via the _merge_lists reducer.

CriticRunner ABC:
  ClaudeCriticRunner — uses _APIBackend / CLIBridgeBackend via make_backend()
  GeminiCriticRunner — uses invoke_with_fallback() for Gemini models
"""

from __future__ import annotations

import json as _json
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import structlog
from jinja2 import Environment

from aido.dispatch import AuthorizedInvoke
from aido.families import Family
from aido.node_calls import call_turn, make_family_caller
from aido.research_config import (
    CRITIC_DEFAULT_HETEROGENEOUS_MODEL,
    CRITIC_DEFAULT_MODEL_MAP,
    resolve_spec_family,
)

if TYPE_CHECKING:
    from aido.state import ResearchState

log = structlog.get_logger("aido.nodes.critics")

_JINJA_ENV = Environment(autoescape=False)

# ---------------------------------------------------------------------------
# Critic prompt template
# ---------------------------------------------------------------------------

_CRITIC_PROMPT_TEMPLATE = """\
You are a research critic with the {{ perspective }} perspective. Your task is to
critically evaluate the following research draft.
{% if world_context %}

{{ world_context }}
{% endif %}
## Research Topic
{{ query }}

## Research Draft to Review
{{ draft }}

{% if remaining_gaps %}
## Remaining Gaps (from researcher's self-assessment)
{{ remaining_gaps }}
{% endif %}
{% if provenance_block %}

{{ provenance_block }}
{% endif %}

## Your Perspective: {{ perspective }}
{% if perspective == "conventional" %}
Evaluate from the perspective of mainstream scholarship and established best practices.
Identify where the draft aligns with or contradicts established consensus.
{% elif perspective == "contrarian" %}
Challenge the conventional framing. Surface counterarguments and overlooked minority
positions. Where does the draft follow mainstream assumptions uncritically?
{% elif perspective == "historical" %}
Examine through the lens of prior art and historical solutions. What relevant history
does the draft miss or misrepresent?
{% elif perspective == "adjacent" %}
Review through insights from neighbouring disciplines. What cross-domain insights
does the draft overlook?
{% elif perspective == "skeptic" %}
Demand evidence for every claim. Identify unsupported assertions, weak citations,
and logical leaps. Every finding without a direct citation is suspect.
{% elif perspective == "adversarial" %}
Try to falsify the draft's central claims. Find the strongest counterarguments,
edge cases, and failure modes.
{% else %}
Apply your {{ perspective }} perspective rigorously to this draft.
{% endif %}

{%- if web_search %}
You may search the web up to {{ max_searches }} times to verify or challenge specific claims.
{%- endif %}

## Output Format
Return a JSON object with this structure:
{
  "perspective": "{{ perspective }}",
  "overall_assessment": "strong|adequate|weak|flawed",
  "findings": [
    {"severity": "high|medium|low", "description": "specific finding..."},
    ...
  ],
  "missing_evidence": ["claim that needs citation...", ...],
  "challenge_count": <integer count of substantive challenges>,
  "summary": "2-3 sentence summary of your overall critique"
}
"""


def _render_critic_prompt(
    perspective: str,
    query: str,
    draft: str,
    remaining_gaps: str,
    web_search: bool,
    max_searches: int,
    provenance_block: str = "",
    world_context: str = "",
) -> str:
    template = _JINJA_ENV.from_string(_CRITIC_PROMPT_TEMPLATE)
    return template.render(
        perspective=perspective,
        query=query,
        draft=draft[:30_000],  # cap draft length for prompt budget
        remaining_gaps=remaining_gaps,
        web_search=web_search,
        max_searches=max_searches,
        provenance_block=provenance_block,
        world_context=world_context,
    )


# ---------------------------------------------------------------------------
# CriticRunner ABC
# ---------------------------------------------------------------------------


class CriticRunner(ABC):
    """Strategy for running a single critic."""

    @abstractmethod
    def run(self, prompt: str, spec: dict, cfg_dict: dict) -> str:
        """Run the critic and return its JSON output as a string."""
        ...


class ClaudeCriticRunner(CriticRunner):
    """Runs a Claude critic through its authorized family capability."""

    def __init__(self, invoke: AuthorizedInvoke | None = None) -> None:
        self._invoke = invoke

    def run(self, prompt: str, spec: dict, cfg_dict: dict) -> str:
        model_alias = spec.get("model", "sonnet")
        if isinstance(model_alias, list):
            model_alias = model_alias[0]
        response = call_turn(
            self._invoke,
            prompt,
            family=Family.CLAUDE,
            model=model_alias,
            system_prompt="You are a rigorous research critic. Return only valid JSON as instructed.",
            effort=spec.get("effort", "medium"),
        )
        return _critic_response(response, spec)


class GeminiCriticRunner(CriticRunner):
    """Runs critic via Gemini CLI / API fallback chain."""

    def __init__(self, invoke: AuthorizedInvoke | None = None) -> None:
        self._invoke = invoke

    def run(self, prompt: str, spec: dict, cfg_dict: dict) -> str:
        from aido.research_config import invoke_with_fallback

        model_alias = spec.get("model", CRITIC_DEFAULT_HETEROGENEOUS_MODEL)
        if isinstance(model_alias, list):
            model_alias = model_alias[0]

        resp = invoke_with_fallback(
            [model_alias],
            make_family_caller(self._invoke, Family.GEMINI),
            prompt,
            node_name="critic_node_gemini",
        )
        return (
            resp.content
            if resp.success
            else _json.dumps(
                {
                    "perspective": spec.get("perspective", "unknown"),
                    "overall_assessment": "weak",
                    "findings": [],
                    "missing_evidence": [],
                    "challenge_count": 0,
                    "summary": f"Gemini critic failed: {resp.error}",
                    "error": resp.error or "unknown error",
                }
            )
        )


class CodexCriticRunner(CriticRunner):
    """Runs a Codex critic through its authorized family capability."""

    def __init__(self, invoke: AuthorizedInvoke | None = None) -> None:
        self._invoke = invoke

    def run(self, prompt: str, spec: dict, cfg_dict: dict) -> str:
        model_alias = spec.get("model", "codex:review")
        if isinstance(model_alias, list):
            model_alias = model_alias[0]
        response = call_turn(
            self._invoke,
            prompt,
            family=Family.CODEX,
            model=model_alias,
            system_prompt="You are a rigorous research critic. Return only valid JSON as instructed.",
            effort=spec.get("effort", "medium"),
        )
        return _critic_response(response, spec)


def _critic_response(response, spec: dict) -> str:
    if response.success:
        return response.content
    return _json.dumps(
        {
            "perspective": spec.get("perspective", "unknown"),
            "overall_assessment": "weak",
            "findings": [],
            "missing_evidence": [],
            "challenge_count": 0,
            "summary": f"Critic failed: {response.error}",
            "error": response.error or "unknown error",
        }
    )


def _make_runner(spec: dict, *, invoke: AuthorizedInvoke | None = None) -> CriticRunner:
    """Select the right runner based on registry resolution of the model alias."""
    family = resolve_spec_family(spec)
    if family is Family.CLAUDE:
        return ClaudeCriticRunner(invoke)
    if family is Family.GEMINI:
        return GeminiCriticRunner(invoke)
    if family is Family.CODEX:
        return CodexCriticRunner(invoke)
    raise ValueError(f"No critic runner is registered for family {family.value}")


def _expand_specs_from_flags(cfg_dict: dict, depth: str) -> list[dict]:
    """Build CriticSpec dicts from perspectives/heterogeneous flags (backward compat)."""
    # Try critics key first, fall back to stage2_critics
    critics_raw = cfg_dict.get("critics", cfg_dict.get("stage2_critics", {}))
    perspectives: bool = critics_raw.get("perspectives", True)
    heterogeneous: bool = critics_raw.get("heterogeneous", False)
    model_list = critics_raw.get("model", ["sonnet"])
    model = model_list[0] if isinstance(model_list, list) else model_list
    _ALL_5 = ["conventional", "contrarian", "historical", "adjacent", "skeptic"]
    vantage_map: dict = critics_raw.get(
        "vantage_points",
        {
            "deep": _ALL_5,
            "thorough": _ALL_5,
            "normal": _ALL_5,
            "dual": ["contrarian", "skeptic", "adjacent"],
        },
    )
    model_map: dict = critics_raw.get("model_map", CRITIC_DEFAULT_MODEL_MAP)
    vantage_points = vantage_map.get(depth, vantage_map.get("normal", []))
    depth_model = model_map.get(depth, model)

    specs: list[dict] = []
    if perspectives:
        for vp in vantage_points:
            specs.append(
                {"model": depth_model, "perspective": vp, "effort": "medium", "params": {}}
            )

    if heterogeneous:
        het_model = critics_raw.get("heterogeneous_model", CRITIC_DEFAULT_HETEROGENEOUS_MODEL)
        specs.append(
            {
                "model": het_model,
                "perspective": "adversarial",
                "effort": "medium",
                "params": {},
            }
        )

    return specs


def critic_node(state: ResearchState, *, invoke: AuthorizedInvoke | None = None) -> dict:
    """T-10 critic_node — runs one critic per CriticSpec, dispatched via Send.

    Reads state["current_critic_spec"] for this invocation's spec.
    Appends result to state["critic_outputs"] (fan-in via _merge_lists).
    """
    if state.get("smoke_mode"):
        spec = state.get("current_critic_spec") or {}
        perspective = spec.get("perspective", "unknown")
        log.info("critic_node_smoke", perspective=perspective)
        return {
            "critic_outputs": [
                {
                    "perspective": perspective,
                    "overall_assessment": "adequate",
                    "findings": [{"severity": "low", "description": "[SMOKE] stub finding"}],
                    "missing_evidence": [],
                    "challenge_count": 0,
                    "summary": f"[SMOKE] {perspective} critic stub.",
                }
            ]
        }

    spec = state.get("current_critic_spec") or {}
    if not spec:
        log.warning("critic_node_no_spec", msg="current_critic_spec not set — skipping")
        return {"critic_outputs": []}

    cfg_dict = state.get("research_config") or {}
    query = state.get("research_prompt", "")
    # Defense-in-depth: fall back to gemini_findings if researcher_draft is empty.
    # Primary guard is in _dispatch_critics; this catches any direct Send paths.
    draft = state.get("researcher_draft") or state.get("gemini_findings", "")
    if not draft:
        log.warning(
            "critic_node_empty_draft",
            perspective=perspective,
            msg="Both researcher_draft and gemini_findings are empty — critic will flag absent draft",
        )
    remaining_gaps = (state.get("research_status_parsed") or {}).get("remaining_gaps", "")
    perspective = spec.get("perspective", "unknown")

    critics_raw = cfg_dict.get("critics", cfg_dict.get("stage2_critics", {}))
    web_search: bool = critics_raw.get("web_search", False)
    max_searches: int = critics_raw.get("max_searches_per_critic", 3)

    # TASK-0 T-07 / AD-2: give the critic the fetched-source record so it does
    # not raise a false "not fetched" challenge — redirect skepticism to substance.
    from aido.research.provenance import format_critic_sources_block

    provenance_block = format_critic_sources_block(state.get("fetched_sources") or [])

    # TASK-0 T-01 (Defect A): current-world grounding so the critic does not mistake
    # post-cutoff model/product names for evidence of a simulated/forward-dated surface.
    from aido.nodes.common import build_world_context_block

    world_context = build_world_context_block(state)

    prompt = _render_critic_prompt(
        perspective=perspective,
        query=query,
        draft=draft,
        remaining_gaps=remaining_gaps,
        web_search=web_search,
        max_searches=max_searches,
        provenance_block=provenance_block,
        world_context=world_context,
    )

    runner = _make_runner(spec, invoke=invoke)
    log.info("critic_node_running", perspective=perspective, model=spec.get("model"))
    raw_output = runner.run(prompt, spec, cfg_dict)

    # Try to parse as JSON; fall back to raw string on failure
    try:
        output = _json.loads(raw_output)
    except (_json.JSONDecodeError, TypeError):
        output = {
            "perspective": perspective,
            "overall_assessment": "adequate",
            "findings": [{"severity": "medium", "description": raw_output[:500]}],
            "missing_evidence": [],
            "challenge_count": 0,
            "summary": raw_output[:200],
        }

    output.setdefault("perspective", perspective)

    log.info(
        "critic_node_complete",
        perspective=perspective,
        overall=output.get("overall_assessment"),
        findings=len(output.get("findings", [])),
    )

    return {"critic_outputs": [output]}
