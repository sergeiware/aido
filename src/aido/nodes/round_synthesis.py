"""T-10: round_synthesis_node + convergence_node.

round_synthesis_node:
  Merges researcher_draft + critic_outputs + deliberation_dialogue → round_final_doc.
  Writes to merged_report + claude_findings for backward compat with commit_report_node.
  Appends round_final_doc to round_doc_history.

convergence_node:
  Claude call weighing research_status, critic feedback, round delta, and round budget.
  No single signal is determinative. Returns Command(goto=...) routing to either
  craft_claude_search_prompt (next round) or commit_report (finish).
  In smoke mode, always routes to commit_report.
"""

from __future__ import annotations

import json as _json
import os
import re
from pathlib import Path
from typing import Literal

import structlog
from langgraph.types import Command

from aido.prompts import load_prompt
from aido.research.backends import BackendConfig, make_backend
from aido.state import ResearchState

log = structlog.get_logger("aido.nodes.round_synthesis")

# D17 (c): on a --refine run, thread the existing doc's section + citation
# inventory into the synthesis prompt so the model is constrained to preserve-or-supersede
# each — never silently drop one. The doc-contract merge primitive + guard (region_writer)
# are the hard structural backstop; this addresses the generative root cause.
_INV_HEADING_RE = re.compile(r"^(#{2,3})\s+(.+?)\s*$")
_INV_FOOTNOTE_RE = re.compile(r"^\[\^([^\]]+)\]:", re.MULTILINE)


def _read_existing_body(state: ResearchState) -> str:
    """Read the existing doc's `body` region text (the refine source-of-truth), else ''.

    Reads `state['report_path']` via the doc-contract parser. Returns '' when the doc is
    absent, marker-less, or has no `body` region — so non-refine / first-run paths are
    unchanged. Best-effort: never raises (a read failure logs + returns '').
    """
    report_path = state.get("report_path")
    if not report_path or not os.path.exists(report_path):
        return ""
    try:
        from aido.doc_contract import parse_regions

        raw = Path(report_path).read_text(encoding="utf-8")
        regions = parse_regions(raw)
        body = next((r for r in regions if r.name == "body"), None)
        if body is None:
            return ""
        lines = raw.splitlines(keepends=True)
        return "".join(lines[body.content_start_line - 1 : body.close_line - 1])
    except Exception as exc:  # noqa: BLE001 — best-effort; never block synthesis
        log.warning("synthesis_existing_body_read_failed", error=str(exc))
        return ""


def _build_existing_inventory(state: ResearchState) -> str:
    """Return a preserve-or-supersede inventory block for a refine run, else ''.

    Reads the existing doc's `body` region (via the doc-contract parser) and lists its
    `##`/`###` section headings + `[^N]:` footnote-definition labels, with an explicit
    instruction to preserve-or-supersede each. Returns '' when not refining, the doc is
    absent/marker-less, or the body is empty — so the non-refine path is unchanged.
    """
    if not state.get("refine_mode"):
        return ""
    body_text = _read_existing_body(state)
    if not body_text:
        return ""

    headings = [
        m.group(2).strip() for ln in body_text.splitlines() if (m := _INV_HEADING_RE.match(ln))
    ]
    fn_labels = sorted(set(_INV_FOOTNOTE_RE.findall(body_text)))
    if not headings and not fn_labels:
        return ""

    heading_list = "\n".join(f"- {h}" for h in headings) or "- (none)"
    fn_list = ", ".join(f"[^{x}]" for x in fn_labels) or "(none)"
    return (
        "## Existing Document Inventory — REFINE: preserve-or-supersede (do NOT drop)\n\n"
        "You are REFINING an existing document. For EACH existing section and footnote "
        "definition below you MUST either keep it (updated/expanded in place) or supersede "
        "it with better content — **never silently drop one**. Carry every footnote "
        "definition forward. Add new sections/sources as needed.\n\n"
        f"Existing sections ({len(headings)}):\n{heading_list}\n\n"
        f"Existing footnote definitions ({len(fn_labels)}): {fn_list}\n"
    )


# ---------------------------------------------------------------------------
# round_synthesis_node
# ---------------------------------------------------------------------------

_SYNTHESIS_SYSTEM = """\
You are a research synthesizer. Your task is to produce a comprehensive, well-structured
research document by integrating all available inputs.

## Output scope (TASK-0 D3 — where your output lands, NOT a length cap)

Produce a comprehensive, full-length research document — same depth and thoroughness
as a normal aido research synthesis. Your output is bounded by the model's
output-token cap (8k–16k depending on depth config), NOT by region size: the body
region accepts whatever you produce, of any length. The writer just decides where
your output is placed; it imposes no length constraint of its own.

Your output goes verbatim into the `body` region of the doc. The doc has other
regions that the writer preserves for you — do NOT include them in your output:

- `context` (immutable) — original framing, frozen.
- `ambiguous_items` (replaceable) — written by the verify-and-remediate node only.
- `appendix_research_prompt` (immutable) — the original prompt, frozen.
- `run_history` (append_only) — written by commit_report_node only.

Also do NOT output the YAML frontmatter (`--- ... ---`) at the top of the doc — the
writer preserves it. Do NOT emit any `<!-- doc:region ... -->` markers — the
writer manages them.

## Output format (mandatory)

Follow this structure exactly:

1. `## Temporal Scope` — state the time period covered and how sources were weighted
   (e.g. "Primary: 2026 and late-2025. Pre-2024 as background only.")
2. `## Executive Summary` — 3-5 actionable findings as a numbered list
3. `## Findings by Question` — one subsection per research question
4. `## Gaps and Open Questions` — honest gaps where evidence was thin or absent
5. `## Sources` — the GFM footnote *definitions* (`[^N]: ...`), one per cited URL,
   APA-shaped; flag [NO SOURCE] where absent

**Critical formatting rules:**
- Do NOT output a document title (no `#` H1 heading) — the stub already has one
- Do NOT output a preamble or "Here is the synthesized report:" intro line
- Start your output directly with `## Temporal Scope`
- Classify every major claim as [VERIFIABLE], [HEURISTIC],
  [INFERENCE], or [NO SOURCE]
- Do NOT emit any `<!-- doc:region ... -->` markers — the writer manages them

## Citation format (TASK-0 — mandatory GFM footnotes)

Citations are GFM footnotes, NOT inline URLs. Two coupled parts:
- **Inline ref:** put a footnote ref `[^N]` IMMEDIATELY after the tier tag on a
  `[VERIFIABLE]` claim — i.e. `[VERIFIABLE][^N]`. Do NOT write the bare URL inline.
  Multiple sources for one claim → ascending refs `[VERIFIABLE][^1][^2]`.
- **Definition:** under `## Sources`, one APA-shaped definition per cited URL:
  `[^N]: Author/Org. (Year). Title. https://full-url` — numbered ascending `[^1]`,
  `[^2]`, … in order of first inline appearance. One definition per URL (reuse the
  same `[^N]` when the same URL backs several claims).
- ONLY `[VERIFIABLE]` claims carry footnotes. `[HEURISTIC]`, `[INFERENCE]`, and
  `[NO SOURCE]` claims carry NO `[^N]` ref and NO Sources entry.

Mini-example:
```
## Findings by Question
GPT-class models show emergent few-shot ability at scale [VERIFIABLE][^1].
This likely generalizes to smaller domain models [INFERENCE].

## Sources
[^1]: Brown, T. et al. (2020). Language models are few-shot learners. https://arxiv.org/abs/2005.14165
```

## Footnote discipline (TASK-0 T-4 — mandatory)

A `[VERIFIABLE]` is a CONTRACT that a fetched, live source URL backs the claim.
- Tag a claim `[VERIFIABLE]` ONLY when it has a URL present in the
  "Fetched + Verified Provenance" block above (a source actually fetched +
  validated this run). Never attach a URL you did not see in that block. The
  URL is attached via its `[^N]` footnote definition (above), not inline.
- If a claim has no provenance-backed URL, do NOT tag it `[VERIFIABLE]`.
  Downgrade it honestly to `[HEURISTIC]`, `[INFERENCE]`, or
  `[NO SOURCE]` per its actual support level.
- A deterministic gate re-checks this after you write; a URL-less `[VERIFIABLE]`
  will be flagged and downgraded — so emit none.
- A source being **not in the ledger this run** does NOT mean **no source exists**.
  It is not the same as an unsupported claim: it is UNVERIFIABLE due to a retrieval
  gap, not lack of support. Downgrade such a claim to `[HEURISTIC]` (retrieval
  failure), never to `[NO SOURCE]` (which asserts no source exists at all).
"""


def _format_critics_for_synthesis(critic_outputs: list[dict]) -> str:
    if not critic_outputs:
        return "No critic feedback."
    parts = []
    for output in critic_outputs:
        perspective = output.get("perspective", "critic")
        assessment = output.get("overall_assessment", "?")
        summary = output.get("summary", "")
        findings = output.get("findings", [])
        findings_text = "\n".join(
            f"  [{f.get('severity', '?')}] {f.get('description', '')}" for f in findings[:5]
        )
        parts.append(f"**{perspective}** ({assessment}):\n{summary}\n{findings_text}")
    return "\n\n".join(parts)


def _format_deliberation(dialogue: list[dict]) -> str:
    if not dialogue:
        return ""
    parts = ["## Researcher's Response to Critics"]
    for entry in dialogue:
        role = entry.get("role", "unknown")
        content = entry.get("content", "")
        parts.append(f"**{role}:** {content}")
    return "\n\n".join(parts)


def round_synthesis_node(state: ResearchState) -> dict:
    """T-10 round_synthesis_node — merge draft + critics + dialogue → final_doc."""
    if state.get("smoke_mode"):
        stub = "[SMOKE] Synthesized research document stub."
        return {
            "round_final_doc": stub,
            "round_doc_history": [stub],
            "merged_report": stub,
            "claude_findings": stub,
        }

    cfg_dict = state.get("research_config") or {}
    draft = state.get("researcher_draft", "")
    critic_outputs: list[dict] = state.get("critic_outputs") or []
    dialogue: list[dict] = state.get("deliberation_dialogue") or []

    # Also include gemini findings in dual mode
    gemini_findings = state.get("gemini_findings", "")

    researcher_raw = cfg_dict.get("researcher", {})
    model_list = cfg_dict.get("synthesis", {}).get("model") or researcher_raw.get(
        "model", ["opus", "sonnet"]
    )
    model_alias = model_list[0] if isinstance(model_list, list) else model_list

    backend_raw = cfg_dict.get("backend", {})
    backend = make_backend(
        BackendConfig(
            **{k: v for k, v in backend_raw.items() if k in BackendConfig.__dataclass_fields__}
        )
    )

    critic_summaries = _format_critics_for_synthesis(critic_outputs)
    deliberation_section = _format_deliberation(dialogue)

    # Combine draft with gemini findings if present (dual mode)
    combined_draft = draft
    if gemini_findings:
        combined_draft = f"{draft}\n\n## Gemini Researcher Findings\n{gemini_findings}"

    # TASK-0 T-07: inject the validated provenance ledger so synthesis tags
    # entailed claims [VERIFIABLE] instead of falsely downgrading them.
    from aido.research.provenance import format_synthesis_provenance_block

    provenance_block = format_synthesis_provenance_block(
        state.get("provenance_ledger") or [],
        validated_urls=state.get("validated_urls") or {},
    )

    # D17 (c): preserve-or-supersede inventory (empty string on non-refine runs).
    existing_inventory = _build_existing_inventory(state)

    # TASK-0 T-01 (Defect A): current-world grounding slot.
    from aido.nodes.common import build_world_context_block

    prompt = load_prompt(
        "round_synthesis",
        draft=combined_draft[:25_000],
        critic_summaries=critic_summaries,
        deliberation_section=deliberation_section,
        provenance_block=provenance_block,
        existing_inventory=existing_inventory,
        world_context=build_world_context_block(state),
    )

    # TASK-0: read max_tokens from config (e.g. research_thorough_api.yaml sets 16000);
    # fall back to 8192 so shorter runs are unaffected.
    max_tokens = cfg_dict.get("claude_api", {}).get("max_tokens") or 8192

    try:
        response = backend.create(
            model=model_alias,
            messages=[{"role": "user", "content": prompt}],
            system=_SYNTHESIS_SYSTEM,
            max_tokens=max_tokens,
        )

        final_doc = ""
        for block in getattr(response, "content", []):
            if getattr(block, "type", "") == "text":
                final_doc += block.text

        if not final_doc:
            final_doc = combined_draft  # fall back to draft if synthesis fails

    except Exception as exc:  # noqa: BLE001
        log.warning("round_synthesis_error", error=str(exc))
        final_doc = combined_draft  # fall back to draft

    # TASK-0 (D17 a): structural augment. On --refine the prior body is the BASE and
    # is never regenerated — deterministically merge the synthesis output (its deltas:
    # superseded + brand-new sections) onto the prior body so every prior section and
    # footnote definition survives verbatim, instead of trusting the prompt alone. This
    # makes the body flowing downstream already on-base, so verify_and_remediate never
    # sees an 80%-shrunk doc and the lossy restore cascade is not triggered.
    if state.get("refine_mode") and final_doc.strip():
        prior_body = _read_existing_body(state)
        if prior_body.strip():
            from aido.doc_contract import merge_region_bodies

            merged = merge_region_bodies(prior_body, final_doc)
            log.info(
                "round_synthesis_refine_merged",
                prior_len=len(prior_body),
                synth_len=len(final_doc),
                merged_len=len(merged),
            )
            final_doc = merged

    log.info("round_synthesis_complete", doc_len=len(final_doc))

    return {
        "round_final_doc": final_doc,
        "round_doc_history": [final_doc],
        "merged_report": final_doc,  # backward compat: commit_report_node reads this
        "claude_findings": final_doc,  # backward compat
    }


# ---------------------------------------------------------------------------
# convergence_node
# ---------------------------------------------------------------------------

_CONVERGENCE_SYSTEM = """\
You are a research convergence judge. Your task is to decide whether the research
is ready to commit (stop) or whether another round of research would meaningfully
improve it.

You must weigh MULTIPLE signals — no single signal is determinative:
  - researcher's self-assessment (stop_reason, confidence, coverage)
  - critic feedback (severity distribution, challenge_count)
  - document growth (how much did this round add?)
  - round budget (how many rounds remain?)

Bias toward stopping when:
  - stop_reason is "satisfied" AND confidence ≥ 0.75 AND critics mostly agree
  - stop_reason is "blocked" or "out_of_scope" (can't improve with more rounds)
  - round budget is exhausted (rounds_remaining = 0)

Bias toward continuing when:
  - stop_reason is "depth_limit" (researcher hit max rounds — more is beneficial)
  - stop_reason is "contradictory" (conflicting sources need reconciliation)
  - Multiple high-severity critic findings that could be addressed
  - remaining_gaps is substantial and rounds remain

Return a JSON object:
{
  "decision": "continue" | "commit",
  "reason": "1-2 sentence explanation",
  "confidence": 0.0-1.0
}
"""


def _summarize_critics_for_convergence(critic_outputs: list[dict]) -> str:
    if not critic_outputs:
        return "No critic feedback."
    assessments = [o.get("overall_assessment", "?") for o in critic_outputs]
    high_count = sum(
        len([f for f in o.get("findings", []) if f.get("severity") == "high"])
        for o in critic_outputs
    )
    challenge_total = sum(o.get("challenge_count", 0) for o in critic_outputs)
    perspectives = [o.get("perspective", "?") for o in critic_outputs]
    return (
        f"Perspectives reviewed: {', '.join(perspectives)}\n"
        f"Assessments: {', '.join(assessments)}\n"
        f"High-severity findings: {high_count}\n"
        f"Total challenges: {challenge_total}"
    )


def _commit_destination(state: dict) -> str:
    """Return next node after convergence decides to commit.

    TASK-0: citation_validation runs first if enabled.
    TASK-0: verify_and_remediate_node runs immediately before commit_report
    (after citation_validation if present) — the node itself decides to skip
    based on smoke_mode / --skip / depth-config / empty-body / first-run.
    """
    cfg = state.get("research_config") or {}
    if cfg.get("citation_validation", {}).get("enabled", False):
        return "citation_validation"
    return "verify_and_remediate"


def convergence_node(
    state: ResearchState,
) -> Command[Literal["craft_claude_search_prompt", "citation_validation", "verify_and_remediate"]]:
    """T-10 convergence_node — weighted multi-signal judgment: continue or commit.

    Returns Command(goto=...) routing to craft_claude_search_prompt (next round)
    or commit_report (finish). In smoke mode, always commits.
    """
    if state.get("smoke_mode"):
        log.info("convergence_node_smoke", decision="commit")
        return Command(
            goto=_commit_destination(state),
            update={
                "convergence_decision": {
                    "decision": "commit",
                    "reason": "smoke mode — always commit",
                    "confidence": 1.0,
                },
                "round_number": (state.get("round_number") or 1),
            },
        )

    cfg_dict = state.get("research_config") or {}
    current_round = state.get("round_number") or 1
    max_loops = state.get("max_loops") or 2

    # Hard stop: round budget exhausted
    if current_round >= max_loops:
        log.info("convergence_node_budget_exhausted", round=current_round, max_loops=max_loops)
        return Command(
            goto=_commit_destination(state),
            update={
                "convergence_decision": {
                    "decision": "commit",
                    "reason": "round budget exhausted",
                    "confidence": 1.0,
                },
                "round_number": current_round,
            },
        )

    research_status: dict = state.get("research_status_parsed") or {}
    stop_reason = research_status.get("stop_reason", "depth_limit")
    confidence = research_status.get("confidence", 0.5)
    coverage = research_status.get("coverage", 0.5)
    remaining_gaps = research_status.get("remaining_gaps", "")
    notes = research_status.get("notes", "")

    critic_outputs: list[dict] = state.get("critic_outputs") or []
    critic_summary = _summarize_critics_for_convergence(critic_outputs)

    round_doc = state.get("round_final_doc", "")
    doc_history: list[str] = state.get("round_doc_history") or []
    prev_doc = doc_history[-2] if len(doc_history) >= 2 else ""
    prev_doc_len = len(prev_doc)
    doc_len = len(round_doc)
    growth_pct = (
        ((doc_len - prev_doc_len) / max(prev_doc_len, 1)) * 100 if prev_doc_len > 0 else 100.0
    )

    rounds_remaining = max_loops - current_round

    # Fast-path: hard signals that don't need a Claude call
    if stop_reason in ("blocked", "out_of_scope"):
        log.info("convergence_node_fast_commit", stop_reason=stop_reason)
        return Command(
            goto=_commit_destination(state),
            update={
                "convergence_decision": {
                    "decision": "commit",
                    "reason": f"stop_reason={stop_reason} — cannot improve with more rounds",
                    "confidence": 0.9,
                },
                "round_number": current_round,
            },
        )

    # Claude call for weighted judgment
    researcher_raw = cfg_dict.get("researcher", {})
    model_list = cfg_dict.get("synthesis", {}).get("model") or researcher_raw.get(
        "model", ["opus", "sonnet"]
    )
    model_alias = model_list[0] if isinstance(model_list, list) else model_list

    backend_raw = cfg_dict.get("backend", {})
    backend = make_backend(
        BackendConfig(
            **{k: v for k, v in backend_raw.items() if k in BackendConfig.__dataclass_fields__}
        )
    )

    prompt = load_prompt(
        "convergence",
        stop_reason=stop_reason,
        confidence=confidence,
        coverage=coverage,
        remaining_gaps=remaining_gaps or "none",
        notes=notes or "none",
        critic_summary=critic_summary,
        current_round=current_round,
        max_rounds=max_loops,
        rounds_remaining=rounds_remaining,
        doc_len=doc_len,
        prev_doc_len=prev_doc_len,
        growth_pct=growth_pct,
    )

    decision_dict = {"decision": "commit", "reason": "default", "confidence": 0.8}

    try:
        response = backend.create(
            model=model_alias,
            messages=[{"role": "user", "content": prompt}],
            system=_CONVERGENCE_SYSTEM,
            max_tokens=512,
        )

        text = ""
        for block in getattr(response, "content", []):
            if getattr(block, "type", "") == "text":
                text += block.text

        try:
            # Try parsing JSON from response
            import re as _re

            json_match = _re.search(r"\{[^}]+\}", text, _re.DOTALL)
            if json_match:
                decision_dict = _json.loads(json_match.group())
        except (_json.JSONDecodeError, AttributeError):
            pass

    except Exception as exc:  # noqa: BLE001
        log.warning("convergence_node_error", error=str(exc))
        # Default: commit on error (conservative)

    decision = decision_dict.get("decision", "commit")
    log.info(
        "convergence_node_decision",
        decision=decision,
        reason=decision_dict.get("reason", ""),
        round=current_round,
        max_loops=max_loops,
    )

    next_node = (
        "craft_claude_search_prompt" if decision == "continue" else _commit_destination(state)
    )

    return Command(
        goto=next_node,
        update={
            "convergence_decision": decision_dict,
            "round_number": current_round + 1 if decision == "continue" else current_round,
            # Reset per-round state for next round
            "critic_outputs": [] if decision == "continue" else state.get("critic_outputs"),
            "deliberation_dialogue": []
            if decision == "continue"
            else state.get("deliberation_dialogue"),
        },
    )
