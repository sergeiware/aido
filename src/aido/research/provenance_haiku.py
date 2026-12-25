"""Backend-routed haiku entailment fallback for provenance validation.

The provenance validator's primary entailment engine is local roberta NLI
(``aido.citation_validator.nli.classify``), with an LLM haiku fallback for
entries roberta cannot score. The legacy fallback (``haiku_classify`` in that same
script) hard-wires ``anthropic.Anthropic()`` — the *direct* Anthropic API — and
swallows every failure as a silent ``UNVERIFIABLE``. On machines with no direct
``ANTHROPIC_API_KEY`` (e.g. a host with Vertex + Foundry only) and no local
transformers, that meant **every** entry validated as ``UNVERIFIABLE``, cascading
into false ``[NO SOURCE — likely fabricated]`` tags on genuinely-sourced claims.

This module builds the haiku fallback on aido's own backend abstraction instead,
so it routes through whichever provider the run is configured for (Foundry serves
Haiku 4.5 on a Vertex + Foundry host) with correct alias→model resolution — and **surfaces**
a technical failure by raising :class:`HaikuClassifierUnavailable` rather than
masquerading it as a content verdict. The graph node injects the resulting callable
as ``validate_entry``'s ``haiku_fn``.
"""

from __future__ import annotations

from dataclasses import dataclass

# Mirror the legacy haiku verdict vocabulary so parse_haiku_verdict stays the
# single owner of label parsing (provenance_validate.parse_haiku_verdict).
_VALID_VERDICTS = frozenset({"SUPPORTED", "PLAUSIBLE", "UNVERIFIABLE", "CONTRADICTED"})

_PROMPT_TEMPLATE = (
    "Does the following abstract plausibly support this claim?\n\n"
    "Abstract: {abstract}\n\n"
    "Claim: {claim}\n\n"
    "Reply with exactly one word: SUPPORTED, PLAUSIBLE, UNVERIFIABLE, or CONTRADICTED.\n"
    "- SUPPORTED: abstract directly confirms the claim\n"
    "- PLAUSIBLE: abstract is consistent with the claim but doesn't confirm it\n"
    "- UNVERIFIABLE: abstract doesn't have enough information to judge\n"
    "- CONTRADICTED: abstract contradicts the claim"
)


class HaikuClassifierUnavailable(RuntimeError):
    """Raised when the backend-routed haiku call fails technically (auth/availability).

    Distinct from a real ``UNVERIFIABLE`` content verdict: the caller catches this
    and records the entry as ``model=nli-unavailable`` (honest "could not validate"),
    never as a haiku judgment.
    """


@dataclass
class _HaikuResult:
    """Drop-in for ``NLIResult`` — ``validate_entry`` reads ``.label`` / ``.score``."""

    label: str
    score: float = 0.0


def make_haiku_classifier(backend, model_aliases, *, max_tokens: int = 16):
    """Build a backend-routed haiku entailment classifier.

    Returns ``haiku_fn(claim, abstract) -> _HaikuResult`` matching the
    citation-validator ``haiku_classify`` signature, so it is a drop-in
    ``haiku_fn`` for :func:`aido.research.provenance_validate.validate_entry`.

    The closure resolves ``model_aliases`` through aido's backend (alias ``haiku``
    → the provider's canonical id; never the 403-ing dated snapshot) and invokes it
    via the same ``_retry_claude_call`` path the extraction node uses. On a backend
    failure it raises :class:`HaikuClassifierUnavailable` instead of returning a
    verdict — the failure is surfaced, not swallowed.
    """

    def haiku_fn(claim: str, abstract: str) -> _HaikuResult:
        if not abstract or not claim:
            return _HaikuResult(label="LLM-HAIKU (UNVERIFIABLE)")

        # Imported here (not at module load) to avoid a heavy import for callers
        # that never invoke the fallback, and to keep the dependency direction
        # node → research/* clean.
        from aido.nodes.common import _retry_claude_call

        prompt = _PROMPT_TEMPLATE.format(abstract=abstract[:1200], claim=claim[:400])
        response = _retry_claude_call(
            list(model_aliases),
            prompt,
            node_name="provenance_haiku",
            retries=1,
            timeout_s=60,
            max_turns=1,
            effort="low",
            api_max_tokens=max_tokens,
            backend=backend,
        )
        if not (response.success and (response.content or "").strip()):
            raise HaikuClassifierUnavailable(response.error or "haiku backend returned no content")
        word = response.content.strip().upper().split()[0]
        verdict = word if word in _VALID_VERDICTS else "UNVERIFIABLE"
        return _HaikuResult(label=f"LLM-HAIKU ({verdict})")

    return haiku_fn
