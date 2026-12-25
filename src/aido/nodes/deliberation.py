"""T-10: deliberation_node — optional researcher ↔ critic dialogue.

The researcher reads all critic_outputs and writes a consolidated reply.
deliberation_rounds=0 skips this node entirely (returns empty dialogue).

Supports M configured rounds of back-and-forth. In practice most configs
use 0 (skip) or 1 (single researcher response to critics).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import structlog

from aido.prompts import load_prompt
from aido.research.backends import BackendConfig, make_backend

if TYPE_CHECKING:
    from aido.state import ResearchState

log = structlog.get_logger("aido.nodes.deliberation")

_RESEARCHER_REPLY_SYSTEM = """\
You are the researcher who produced the draft being critiqued. You have received
feedback from multiple independent critics. Your job is to acknowledge valid criticisms,
defend well-supported claims, and identify what additional research would address
the remaining gaps.

Be honest and constructive. Do not defensively dismiss criticisms without engaging them.
"""


def _format_critic_summaries(critic_outputs: list[dict]) -> str:
    """Format critic outputs into a readable summary for the researcher."""
    if not critic_outputs:
        return "No critic feedback available."
    parts = []
    for i, output in enumerate(critic_outputs, 1):
        perspective = output.get("perspective", f"critic_{i}")
        assessment = output.get("overall_assessment", "unknown")
        summary = output.get("summary", "")
        findings = output.get("findings", [])
        high_findings = [f for f in findings if f.get("severity") == "high"]
        parts.append(
            f"### Critic {i}: {perspective} (assessment: {assessment})\n"
            + (f"Summary: {summary}\n" if summary else "")
            + (
                "High-severity findings:\n"
                + "\n".join(f"  - {f.get('description', '')}" for f in high_findings[:3])
                + "\n"
                if high_findings
                else ""
            )
        )
    return "\n".join(parts)


def deliberation_node(state: ResearchState) -> dict:
    """T-10 deliberation_node — researcher responds to critic feedback.

    Skips entirely when deliberation_rounds=0 (default).
    Returns updated deliberation_dialogue list.
    """
    if state.get("smoke_mode"):
        log.info("deliberation_node_smoke", msg="smoke mode — returning stub")
        return {
            "deliberation_dialogue": [{"role": "smoke", "content": "[SMOKE] deliberation stub"}]
        }

    cfg_dict = state.get("research_config") or {}
    critics_raw = cfg_dict.get("critics", cfg_dict.get("stage2_critics", {}))
    deliberation_rounds = int(critics_raw.get("deliberation_rounds", 0))

    if deliberation_rounds == 0:
        log.info("deliberation_node_skipped", reason="deliberation_rounds=0")
        return {"deliberation_dialogue": []}

    critic_outputs: list[dict] = state.get("critic_outputs") or []
    if not critic_outputs:
        log.info("deliberation_node_skipped", reason="no critic outputs")
        return {"deliberation_dialogue": []}

    draft = state.get("researcher_draft", "")
    critic_summaries = _format_critic_summaries(critic_outputs)

    researcher_raw = cfg_dict.get("researcher", {})
    model_list = cfg_dict.get("deliberation_model") or researcher_raw.get(
        "model", ["opus", "sonnet"]
    )
    model_alias = model_list[0] if isinstance(model_list, list) else model_list

    backend_raw = cfg_dict.get("backend", {})
    backend = make_backend(
        BackendConfig(
            **{k: v for k, v in backend_raw.items() if k in BackendConfig.__dataclass_fields__}
        )
    )

    dialogue: list[dict] = []

    try:
        # TASK-0 T-01 (Defect A): current-world grounding slot.
        from aido.nodes.common import build_world_context_block

        prompt = load_prompt(
            "deliberation_researcher_reply",
            draft=draft[:20_000],
            critic_summaries=critic_summaries,
            world_context=build_world_context_block(state),
        )

        response = backend.create(
            model=model_alias,
            messages=[{"role": "user", "content": prompt}],
            system=_RESEARCHER_REPLY_SYSTEM,
            max_tokens=2048,
        )

        researcher_reply = ""
        for block in getattr(response, "content", []):
            if getattr(block, "type", "") == "text":
                researcher_reply += block.text

        if researcher_reply:
            dialogue.append(
                {
                    "role": "researcher_reply",
                    "content": researcher_reply,
                    "round": 1,
                }
            )
            log.info("deliberation_node_complete", rounds=1, response_len=len(researcher_reply))

    except Exception as exc:  # noqa: BLE001
        log.warning("deliberation_node_error", error=str(exc))
        # Non-fatal — continue without deliberation

    return {"deliberation_dialogue": dialogue}
