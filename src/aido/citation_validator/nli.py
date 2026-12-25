"""NLI entailment via roberta-large-mnli. Downloaded on first use, cached by HuggingFace.

Also provides haiku_classify() — LLM fallback for citations with no retrievable snippet.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

_MODEL_NAME = "roberta-large-mnli"
_HAIKU_MODEL = "claude-haiku-4-5-20251001"

_VALID_VERDICTS = frozenset({"SUPPORTED", "PLAUSIBLE", "UNVERIFIABLE", "CONTRADICTED"})


@dataclass
class NLIResult:
    label: str  # ENTAILMENT / NEUTRAL / CONTRADICTION / ERROR / SKIPPED / LLM-HAIKU (VERDICT)
    score: float  # confidence 0-1; 0.0 for LLM-based results


@lru_cache(maxsize=1)
def _pipeline():
    from transformers import pipeline as hf_pipeline

    return hf_pipeline("text-classification", model=_MODEL_NAME)


def classify(premise: str, hypothesis: str) -> NLIResult:
    """Check whether `hypothesis` (our claim) is entailed by `premise` (retrieved snippet).

    Returns ENTAILMENT, NEUTRAL, CONTRADICTION, or ERROR.
    """
    try:
        pipe = _pipeline()
        # roberta-large-mnli expects "premise </s></s> hypothesis"
        text = f"{premise[:400]} </s></s> {hypothesis[:200]}"
        result = pipe(text, truncation=True, max_length=512)[0]
        label = result["label"].upper()
        return NLIResult(label=label, score=round(result["score"], 3))
    except Exception:
        return NLIResult(label="ERROR", score=0.0)


def haiku_classify(claim: str, abstract: str) -> NLIResult:
    """LLM fallback when no body-text snippet is available.

    Sends the paper abstract to Claude Haiku and asks whether it plausibly supports
    the claim.  Only fires when NLI would otherwise produce ERROR/SKIPPED.

    Returns NLIResult with label "LLM-HAIKU (VERDICT)" where VERDICT is one of:
        SUPPORTED | PLAUSIBLE | UNVERIFIABLE | CONTRADICTED
    """
    if not abstract or not claim:
        return NLIResult(label="LLM-HAIKU (UNVERIFIABLE)", score=0.0)

    try:
        import anthropic

        client = anthropic.Anthropic()
        prompt = (
            "Does the following abstract plausibly support this claim?\n\n"
            f"Abstract: {abstract[:1200]}\n\n"
            f"Claim: {claim[:400]}\n\n"
            "Reply with exactly one word: SUPPORTED, PLAUSIBLE, UNVERIFIABLE, or CONTRADICTED.\n"
            "- SUPPORTED: abstract directly confirms the claim\n"
            "- PLAUSIBLE: abstract is consistent with the claim but doesn't confirm it\n"
            "- UNVERIFIABLE: abstract doesn't have enough information to judge\n"
            "- CONTRADICTED: abstract contradicts the claim"
        )
        message = client.messages.create(
            model=_HAIKU_MODEL,
            max_tokens=16,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = message.content[0].text.strip().upper().split()[0]
        verdict = raw if raw in _VALID_VERDICTS else "UNVERIFIABLE"
    except Exception as exc:
        # TASK-0: a technical failure (auth/availability) must be visible, not
        # silently recorded as a content verdict. Surface it loudly and return a
        # distinct ERROR label — callers (parse_haiku_verdict) degrade it to
        # UNVERIFIABLE safely, but the error is greppable instead of masquerading.
        import sys

        print(f"[nli] haiku_classify failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return NLIResult(label="LLM-HAIKU (ERROR)", score=0.0)

    return NLIResult(label=f"LLM-HAIKU ({verdict})", score=0.0)
