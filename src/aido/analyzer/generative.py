"""Tier-2 generative analyst pass + Verification-Matrix self-check (TASK-0 Phase 3).

The only mechanism that surfaces *emergent* issues the fixed metric set can't name
(a gameable exit criterion, Opus-where-Sonnet routing waste, a weak prompt default).
But the open-ended "find what's wrong" prompt is empirically the one that *degrades*
LLM judgement toward **over-critique of correct work** (design §"Tier 2"), so the
generative tier is a **hypothesis generator, not a finding generator**:

1. **Verification-Matrix self-check** — every candidate finding must be *re-derivable
   from the concrete trace*: the events it cites as evidence must actually exist in the
   log. A finding citing evidence not in the trace is a hallucination and is dropped,
   not filed.
2. **Corroboration cap** — a finding without tier-1 (deterministic) corroboration is
   capped at **advisory** severity regardless of the model's stated confidence. Only a
   generative finding a metric corroborates may exceed advisory.

The analyst itself is a **seam** (``analyst`` callable): production wires the loop's
subscription-model executor; tests inject a fake. Phase 3 builds + verifies the
self-check + cap machinery around it (the exit gate), not the model call.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass

from aido.analyzer.deterministic import ADVISORY, Finding
from aido.auth import CallTarget, Operation
from aido.backends.turn import BackgroundReapError, TurnRequest
from aido.dispatch import AuthorizedInvoke
from aido.families import Family
from aido.research.backends import ModelCapabilities, UnsupportedOperationError

logger = logging.getLogger(__name__)


@dataclass
class Candidate:  # pragma: no mutate block
    """A generative hypothesis before the self-check. ``evidence_event_ids`` /
    ``evidence_run_ids`` are what the model claims the finding is derived from."""

    description: str
    stated_severity: str
    stated_confidence: float
    evidence_event_ids: tuple[str, ...] = ()
    evidence_run_ids: tuple[str, ...] = ()
    fingerprint: str = ""


#: An analyst turns the event log into candidate hypotheses (the LLM seam).
Analyst = Callable[[list[dict]], list[Candidate]]


_ANALYST_MODELS = {
    Family.CLAUDE: "sonnet",
    Family.CODEX: "codex:review",
    Family.GEMINI: "flash",
}
_CANDIDATE_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "description": {"type": "string"},
            "stated_severity": {"type": "string"},
            "stated_confidence": {"type": "number"},
            "evidence_event_ids": {"type": "array", "items": {"type": "string"}},
            "evidence_run_ids": {"type": "array", "items": {"type": "string"}},
            "fingerprint": {"type": "string"},
        },
        "required": ["description", "stated_severity", "stated_confidence"],
    },
}


def _candidate_from_dict(value: object) -> Candidate | None:  # pragma: no mutate block
    if not isinstance(value, dict):
        return None
    description = value.get("description")
    severity = value.get("stated_severity")
    confidence = value.get("stated_confidence")
    if not isinstance(description, str) or not isinstance(severity, str):
        return None
    if not isinstance(confidence, (int, float)):
        return None
    event_ids = value.get("evidence_event_ids", [])
    run_ids = value.get("evidence_run_ids", [])
    if not isinstance(event_ids, list) or not all(isinstance(item, str) for item in event_ids):
        return None
    if not isinstance(run_ids, list) or not all(isinstance(item, str) for item in run_ids):
        return None
    fingerprint = value.get("fingerprint", "")
    if not isinstance(fingerprint, str):
        return None
    return Candidate(
        description=description,
        stated_severity=severity,
        stated_confidence=float(confidence),
        evidence_event_ids=tuple(event_ids),
        evidence_run_ids=tuple(run_ids),
        fingerprint=fingerprint,
    )


def _candidate_values(parsed: object, content: str) -> list[object]:  # pragma: no mutate block
    if isinstance(parsed, dict):
        parsed = parsed.get("candidates", parsed)
    if isinstance(parsed, list):
        return parsed
    try:
        decoded = json.loads(content)
    except json.JSONDecodeError:
        return []
    if isinstance(decoded, dict):
        decoded = decoded.get("candidates", decoded)
    return decoded if isinstance(decoded, list) else []


def make_analyst(invoke: AuthorizedInvoke, family: Family) -> Analyst:  # pragma: no mutate block
    """Bind one structured-output tier-2 judge to an authorized family call."""
    if not ModelCapabilities.for_family(family).supports_structured_output:
        raise UnsupportedOperationError(
            f"Analyzer judge family {family.value} does not support structured output"
        )
    model = _ANALYST_MODELS[family]

    def analyst(events: list[dict]) -> list[Candidate]:
        prompt = (
            "Analyze this event trace for evidence-backed improvement candidates. "
            "Return only candidates that cite event_ids or run_ids present in the trace.\n\n"
            + json.dumps(events, default=str)
        )
        try:
            response = invoke(
                CallTarget(family, Operation.GENERAL, model, "messages"),
                TurnRequest(prompt, model, output_schema=_CANDIDATE_SCHEMA),
            )
        except BackgroundReapError:
            logger.error("analyzer judge call reaped", extra={"family": family.value})
            raise
        if not response.success:
            logger.error(
                "analyzer judge call failed",
                extra={"family": family.value, "error": response.error},
            )
            return []
        return [
            candidate
            for value in _candidate_values(response.parsed, response.content)
            if (candidate := _candidate_from_dict(value)) is not None
        ]

    return analyst


def is_rederivable(candidate: Candidate, events: list[dict]) -> bool:  # pragma: no mutate block
    """Verification-Matrix check: every cited evidence id must exist in the trace.

    A candidate that cites no evidence at all, or cites an event_id / run_id absent
    from the log, cannot be re-derived from the trace and is treated as a
    hallucination (dropped). Accuracy over completeness.
    """
    if not candidate.evidence_event_ids and not candidate.evidence_run_ids:
        return False
    event_ids = {e.get("event_id") for e in events}
    run_ids = {e.get("run_id") for e in events if e.get("run_id")}
    if any(eid not in event_ids for eid in candidate.evidence_event_ids):
        return False
    return not any(rid not in run_ids for rid in candidate.evidence_run_ids)


def _corroborated(candidate: Candidate, tier1: list[Finding]) -> bool:  # pragma: no mutate block
    """True if a deterministic (tier-1) finding shares one of the candidate's runs."""
    t1_runs = {r for f in tier1 for r in f.evidence.get("run_ids", [])}
    t1_runs |= {f.evidence.get("run_id") for f in tier1 if f.evidence.get("run_id")}
    return any(rid in t1_runs for rid in candidate.evidence_run_ids)


def _capped_severity(candidate: Candidate, corroborated: bool) -> str:  # pragma: no mutate block
    """Cap at advisory unless a tier-1 metric corroborates the finding."""
    if not corroborated:
        return ADVISORY
    return candidate.stated_severity


def run_tier2(
    events: list[dict],
    analyst: Analyst,
    tier1_findings: list[Finding] | None = None,
) -> list[Finding]:  # pragma: no mutate block
    """Run the generative pass, self-check each hypothesis, and cap severity.

    Returns only re-derivable findings; each un-corroborated finding is advisory-
    capped. An analyst that proposes nothing (or only hallucinations) yields [].
    """
    tier1_findings = tier1_findings or []
    findings: list[Finding] = []
    for cand in analyst(events):
        if not is_rederivable(cand, events):
            continue  # dropped: not re-derivable from the trace
        corroborated = _corroborated(cand, tier1_findings)
        findings.append(
            Finding(
                metric="generative",
                severity=_capped_severity(cand, corroborated),
                title=cand.description,
                fingerprint=cand.fingerprint or f"generative:{cand.description[:60]}",
                evidence={
                    "run_ids": list(cand.evidence_run_ids),
                    "event_ids": list(cand.evidence_event_ids),
                    "stated_severity": cand.stated_severity,
                },
                tier="generative",
                confidence=cand.stated_confidence,
                corroborated=corroborated,
            )
        )
    return findings


def _judge_findings(
    events: list[dict], analyst: Analyst, tier1_findings: list[Finding] | None
) -> list[Finding]:  # pragma: no mutate block
    return run_tier2(events, analyst, tier1_findings=tier1_findings)


def run_tier2_judges(
    events: list[dict],
    analysts: tuple[Analyst, ...],
    *,
    judge_call_cap: int,
    tier1_findings: list[Finding] | None = None,
) -> list[Finding]:
    """Run no more than the configured number of tier-2 judge calls in one sweep."""
    if judge_call_cap < 1:  # pragma: no mutate
        raise ValueError("judge_call_cap must be at least 1")  # pragma: no mutate
    findings: list[Finding] = []  # pragma: no mutate
    calls_issued = 0  # pragma: no mutate
    for analyst in analysts:
        if calls_issued < judge_call_cap:
            findings.extend(_judge_findings(events, analyst, tier1_findings))  # pragma: no mutate
            calls_issued += 1  # pragma: no mutate
    return findings
