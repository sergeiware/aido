"""Stage 2 batch critics node (TASK-0 T-04, T-05, D4, D6, OQ1, OQ3).

Runs 5 independent critic perspectives via Batch API in parallel when the backend
supports it. Falls back to the existing E2 adversarial critic (cross_review_claude_node)
when batch is unavailable.

Vantage points:
  - conventional  — mainstream view, established best practices
  - contrarian    — challenges consensus, surfacess counterarguments
  - historical    — prior art, how this problem was solved before
  - adjacent      — insights from neighbouring fields
  - skeptic       — demands citations, questions every unsupported claim

Depth-tier selection (from Stage2CriticsConfig.vantage_points):
  deep      → all 5 critics
  thorough  → contrarian, skeptic, adjacent
  normal    → empty (critics disabled at normal depth)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import structlog
from jinja2 import Environment

from aido.research.backends import (
    BackendConfig,
    UnsupportedOperationError,
    make_backend,
    resolve_claude_model,
)

if TYPE_CHECKING:
    from aido.state import ResearchState

log = structlog.get_logger("aido.nodes.stage2_critics")

_JINJA_ENV = Environment(autoescape=False)

# ---------------------------------------------------------------------------
# Critic prompt templates (Jinja2)
# ---------------------------------------------------------------------------

_CRITIC_PROMPTS: dict[str, str] = {
    "conventional": """\
You are a conventional research critic. Evaluate the following gap analysis from the
perspective of mainstream scholarship and established best practices.

## Research Topic
{{ query }}

## Gap Analysis to Review
{{ gap_analysis }}
{% if provenance_block %}

{{ provenance_block }}
{% endif %}

Identify gaps that align with or contradict established consensus.
{%- if web_search %}
You may search the web up to {{ max_searches }} times to verify claims.
{%- endif %}

Return ONLY valid JSON:
{"perspective": "conventional", "findings": [{"severity": "high|medium|low", "description": "..."}], "challenge_count": <int>}
""",
    "contrarian": """\
You are a contrarian research critic. Challenge the conventional framing in the gap
analysis. Identify where the analysis follows mainstream assumptions uncritically.

## Research Topic
{{ query }}

## Gap Analysis to Review
{{ gap_analysis }}
{% if provenance_block %}

{{ provenance_block }}
{% endif %}

Surface counterarguments and overlooked minority positions.
{%- if web_search %}
You may search the web up to {{ max_searches }} times to find contrarian sources.
{%- endif %}

Return ONLY valid JSON:
{"perspective": "contrarian", "findings": [{"severity": "high|medium|low", "description": "..."}], "challenge_count": <int>}
""",
    "historical": """\
You are a historical research critic. Examine the gap analysis through the lens of
prior art and historical solutions to similar problems.

## Research Topic
{{ query }}

## Gap Analysis to Review
{{ gap_analysis }}
{% if provenance_block %}

{{ provenance_block }}
{% endif %}

Identify connections to earlier work and lessons from history that the analysis misses.
{%- if web_search %}
You may search the web up to {{ max_searches }} times to find historical precedents.
{%- endif %}

Return ONLY valid JSON:
{"perspective": "historical", "findings": [{"severity": "high|medium|low", "description": "..."}], "challenge_count": <int>}
""",
    "adjacent": """\
You are an adjacent-field research critic. Review the gap analysis through insights
from neighbouring disciplines that could apply to this problem.

## Research Topic
{{ query }}

## Gap Analysis to Review
{{ gap_analysis }}
{% if provenance_block %}

{{ provenance_block }}
{% endif %}

Identify cross-domain insights that the analysis overlooks.
{%- if web_search %}
You may search the web up to {{ max_searches }} times to find adjacent-field examples.
{%- endif %}

Return ONLY valid JSON:
{"perspective": "adjacent", "findings": [{"severity": "high|medium|low", "description": "..."}], "challenge_count": <int>}
""",
    "skeptic": """\
You are a skeptical research critic. Demand evidence for every claim in the gap
analysis. Identify unsupported assertions, weak citations, and logical leaps.

## Research Topic
{{ query }}

## Gap Analysis to Review
{{ gap_analysis }}
{% if provenance_block %}

{{ provenance_block }}
{% endif %}

Be rigorous: every finding that lacks a direct citation is suspect.
{%- if web_search %}
You may search the web up to {{ max_searches }} times to fact-check specific claims.
{%- endif %}

Return ONLY valid JSON:
{"perspective": "skeptic", "findings": [{"severity": "high|medium|low", "description": "..."}], "challenge_count": <int>}
""",
}

_ALL_VANTAGE_POINTS = list(_CRITIC_PROMPTS.keys())


def _render_prompt(
    perspective: str,
    query: str,
    gap_analysis: str,
    web_search: bool,
    max_searches: int,
    provenance_block: str = "",
) -> str:
    template = _JINJA_ENV.from_string(_CRITIC_PROMPTS[perspective])
    return template.render(
        query=query,
        gap_analysis=gap_analysis,
        web_search=web_search,
        max_searches=max_searches,
        provenance_block=provenance_block,
    )


def _get_vantage_points(config: dict, depth: str) -> list[str]:
    """Return the list of vantage point names for the given depth tier."""
    stage2_cfg = config.get("stage2_critics", {})
    vantage_points_map = stage2_cfg.get("vantage_points", {})
    if not vantage_points_map:
        # Defaults from Stage2CriticsConfig
        vantage_points_map = {
            "deep": _ALL_VANTAGE_POINTS,
            "thorough": ["contrarian", "skeptic", "adjacent"],
            "normal": [],
        }
    return vantage_points_map.get(depth, vantage_points_map.get("normal", []))


def stage2_critic_batch_node(state: ResearchState) -> dict:
    """Stage 2 batch critics — 5-perspective parallel analysis (TASK-0 T-04).

    Runs the selected vantage points via Batch API. Auto-falls back to the
    existing E2 cross_review_claude_node when batch is not available.

    Reads from state:
      - research_config: for backend, stage2_critics, and depth config
      - gemini_gap_prompt: the gap analysis to critique
      - research_prompt: the original research question

    Writes to state:
      - claude_cross_review: aggregated critic findings (compatible with merge_gap_analysis_node)
    """
    import json as _json

    cfg = state.get("research_config") or {}
    query = state.get("research_prompt", "")
    gap_analysis = state.get("gemini_gap_prompt", "")
    depth = state.get("depth", "normal")

    if not gap_analysis:
        return {"claude_cross_review": ""}

    stage2_cfg = cfg.get("stage2_critics", {})
    web_search: bool = stage2_cfg.get("web_search", False)
    max_searches: int = stage2_cfg.get("max_searches_per_critic", 3)

    vantage_points = _get_vantage_points(cfg, depth)
    if not vantage_points:
        log.info("stage2_critics_skipped", depth=depth, reason="no vantage points for depth")
        return {"claude_cross_review": ""}

    backend_raw = cfg.get("backend", {})
    backend = make_backend(
        BackendConfig(
            **{k: v for k, v in backend_raw.items() if k in BackendConfig.__dataclass_fields__}
        )
    )

    if not backend.supports_batch:
        log.warning(
            "stage2_critics_batch_unavailable",
            backend=type(backend).__name__,
            fallback="cross_review_claude_node",
        )
        # Auto-fallback to E2 adversarial critic
        from aido.nodes.research import cross_review_claude_node

        return cross_review_claude_node(state)

    # Build batch requests — one per vantage point
    model_alias = stage2_cfg.get("model", ["sonnet"])
    model = resolve_claude_model(model_alias[0] if isinstance(model_alias, list) else model_alias)
    # TASK-0 T-07 / AD-2: give critics the fetched-source record so they don't
    # raise a false "not fetched" challenge — redirecting skepticism to substance.
    from aido.research.provenance import format_critic_sources_block

    provenance_block = format_critic_sources_block(state.get("fetched_sources") or [])

    requests = []
    for perspective in vantage_points:
        prompt = _render_prompt(
            perspective, query, gap_analysis, web_search, max_searches, provenance_block
        )
        requests.append(
            {
                "custom_id": perspective,
                "params": {
                    "model": model,
                    "max_tokens": 1024,
                    "messages": [{"role": "user", "content": prompt}],
                },
            }
        )

    log.info(
        "stage2_critics_batch_submit",
        count=len(requests),
        perspectives=vantage_points,
        depth=depth,
    )

    try:
        results = backend.batch_create(requests)
    except UnsupportedOperationError:
        log.warning("stage2_critics_batch_unsupported", fallback="cross_review_claude_node")
        from aido.nodes.research import cross_review_claude_node

        return cross_review_claude_node(state)

    # Aggregate critic outputs
    aggregated_findings: list[dict] = []
    total_challenges = 0

    for _i, (perspective, result) in enumerate(zip(vantage_points, results, strict=True)):
        if result is None:
            log.warning("stage2_critic_result_none", perspective=perspective)
            continue
        text = ""
        for block in getattr(result, "content", []):
            if getattr(block, "type", "") == "text":
                text = block.text
                break
        if not text:
            continue
        try:
            raw = text.strip()
            if raw.startswith("```"):
                raw = raw.split("```", 2)[1].lstrip("json").strip()
            parsed = _json.loads(raw)
            findings = parsed.get("findings", [])
            challenge_count = int(parsed.get("challenge_count", len(findings)))
            for f in findings:
                f["perspective"] = perspective
            aggregated_findings.extend(findings)
            total_challenges += challenge_count
        except Exception as exc:  # noqa: BLE001 — critic JSON parse failure falls back to raw text as medium-severity finding
            log.debug("stage2_critic_parse_error", perspective=perspective, error=str(exc))
            aggregated_findings.append(
                {"perspective": perspective, "severity": "medium", "description": text[:500]}
            )

    # Format for merge_gap_analysis_node (compatible with claude_cross_review format)
    output_sections = []
    for perspective in vantage_points:
        findings_for = [f for f in aggregated_findings if f.get("perspective") == perspective]
        if not findings_for:
            continue
        output_sections.append(f"\n### {perspective.title()} Critic")
        for f in findings_for:
            sev = f.get("severity", "medium").upper()
            desc = f.get("description", "")
            output_sections.append(f"- [{sev}] {desc}")

    combined = "\n".join(output_sections) if output_sections else ""

    log.info(
        "stage2_critics_complete",
        perspectives=len(vantage_points),
        total_challenges=total_challenges,
        output_chars=len(combined),
    )

    return {
        "claude_cross_review": combined,
        "sprt_challenge_history": [total_challenges],
    }
