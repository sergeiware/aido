"""Quote→claim validation for the provenance ledger (TASK-0 T-05 / D6).

Reuses the existing citation-validator engine — ``classify`` (roberta-large-mnli
entailment) with a ``haiku_classify`` fallback — on ``(verbatim_quote, claim)``.
The quote is the premise; the claim is the hypothesis. A claim earns
``[VERIFIABLE]`` only when its quote *entails* it (verdict SUPPORTED);
``CONTRADICTED`` is surfaced, not hidden.

The two engines speak different label vocabularies, so this module owns the
NLI→verdict mapping layer:

    ENTAILMENT   → SUPPORTED  (if score ≥ pass_threshold) else PLAUSIBLE
    CONTRADICTION→ CONTRADICTED
    NEUTRAL      → PLAUSIBLE   (on-topic, not entailed, not contradicting)
    ERROR/SKIP   → haiku fallback, else UNVERIFIABLE  (never a false SUPPORTED)

The pure mapping/parse helpers live here; the graph node that loads the engine
and walks the ledger lives in ``aido.nodes.provenance``.
"""

from __future__ import annotations

import re

import structlog

from aido.research.provenance import (
    VALID_VERDICTS,
    VERDICT_CONTRADICTED,
    VERDICT_PLAUSIBLE,
    VERDICT_SUPPORTED,
    VERDICT_UNVERIFIABLE,
    ProvenanceEntry,
)
from aido.research.provenance_haiku import HaikuClassifierUnavailable

_log = structlog.get_logger("aido.research.provenance_validate")

MODEL_NLI = "roberta-large-mnli"
MODEL_HAIKU = "claude-haiku-4-5"
MODEL_UNAVAILABLE = "nli-unavailable"

_HAIKU_VERDICT_RE = re.compile(r"\(([A-Z]+)\)")


def map_nli_to_verdict(label: str, score: float, *, pass_threshold: float) -> str | None:
    """Map a roberta NLI label+score to a ledger verdict.

    Returns None for ERROR/SKIPPED/unknown labels — the signal to fall back to
    ``haiku_classify`` (or, if unavailable, default to UNVERIFIABLE).
    """
    normalized = (label or "").upper()
    if normalized == "ENTAILMENT":
        return VERDICT_SUPPORTED if (score or 0.0) >= pass_threshold else VERDICT_PLAUSIBLE
    if normalized == "CONTRADICTION":
        return VERDICT_CONTRADICTED
    if normalized == "NEUTRAL":
        return VERDICT_PLAUSIBLE
    return None


def parse_haiku_verdict(label: str) -> str:
    """Extract the verdict from a haiku_classify label like ``LLM-HAIKU (SUPPORTED)``."""
    match = _HAIKU_VERDICT_RE.search(label or "")
    verdict = match.group(1) if match else ""
    return verdict if verdict in VALID_VERDICTS else VERDICT_UNVERIFIABLE


def validate_entry(
    entry: ProvenanceEntry,
    *,
    classify_fn,
    haiku_fn=None,
    pass_threshold: float = 0.75,
    haiku_fallback: bool = True,
) -> ProvenanceEntry:
    """Validate one ledger entry, returning a copy with ``verdict`` + ``model`` set.

    ``classify_fn(premise, hypothesis)`` and ``haiku_fn(claim, abstract)`` match
    the citation-validator signatures and return an object with ``.label`` /
    ``.score``. Injected so the engine can be loaded lazily (and mocked in tests).
    """
    out: ProvenanceEntry = dict(entry)  # type: ignore[assignment]
    claim = entry.get("claim", "")
    quote = entry.get("verbatim_quote", "")
    if not claim or not quote:
        out["verdict"] = VERDICT_UNVERIFIABLE
        out["model"] = MODEL_UNAVAILABLE
        return out

    result = classify_fn(quote, claim)  # premise=quote, hypothesis=claim
    verdict = map_nli_to_verdict(
        getattr(result, "label", ""),
        getattr(result, "score", 0.0),
        pass_threshold=pass_threshold,
    )
    if verdict is not None:
        out["verdict"] = verdict
        out["model"] = MODEL_NLI
        return out

    # NLI errored/skipped → haiku fallback (never a false SUPPORTED)
    if haiku_fallback and haiku_fn is not None:
        try:
            haiku_result = haiku_fn(claim, quote)  # (claim, abstract=quote)
        except HaikuClassifierUnavailable as exc:
            # TASK-0: a technical failure (auth/availability) must NOT read as a
            # content verdict. Record it honestly as "could not validate" — loud,
            # never as a haiku judgment that downstream tagging trusts.
            _log.error("provenance_haiku_unavailable", claim=claim[:120], error=str(exc))
            out["verdict"] = VERDICT_UNVERIFIABLE
            out["model"] = MODEL_UNAVAILABLE
            return out
        out["verdict"] = parse_haiku_verdict(getattr(haiku_result, "label", ""))
        out["model"] = MODEL_HAIKU
        return out

    out["verdict"] = VERDICT_UNVERIFIABLE
    out["model"] = MODEL_UNAVAILABLE
    return out
