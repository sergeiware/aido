"""Unfetchable-URL classification for the citation-enforcement loop (TASK-0 T-8).

When a citation's URL can't be validated-live after the bounded repair loop, the
``classify_and_tag`` node must diagnose *why* rather than blanket-downgrade. This
module owns the pure, deterministic decision — ``classify_url(status, error_kind)``
→ ``(classification, tag, downgrade)`` — keyed on the HTTP status and the
``error_kind`` from :func:`aido.research.provenance_validate_url.validate_url_live`:

    transient    (timeout / connect / 5xx)      → [SOURCE UNVERIFIED — transient]   keep
    dead         (404 / 410)                     → [SOURCE UNREACHABLE — dead]       downgrade
    paywalled    (401 / 403)                     → [SOURCE PAYWALLED]                keep
    hallucinated (NXDOMAIN / malformed url)      → [NO SOURCE — likely fabricated] downgrade + loud

A real source must not be lost to a recoverable failure, so transient/paywalled
keep the citation (flag for human re-check); only genuinely-gone (dead) or
genuinely-fabricated (hallucinated) URLs are downgraded out of ``[VERIFIABLE]``.
"""

from __future__ import annotations

from aido.research.provenance_validate_url import (
    ERR_CONNECT,
    ERR_DNS,
    ERR_TIMEOUT,
)

CLASS_TRANSIENT = "transient"
CLASS_DEAD = "dead"
CLASS_PAYWALLED = "paywalled"
CLASS_HALLUCINATED = "hallucinated"
CLASS_LIVE = "live"
# TASK-0 T-05 (Defect E, D-5): a real, cited URL absent from the provenance ledger.
CLASS_CITED_UNFETCHED = "cited_unfetched"  # live but never fetched this run (no error)
CLASS_FETCH_ERROR = "fetch_error"  # its fetch/validation actually errored (tooling failure)
CLASS_BARE_OR_PLACEHOLDER = "bare_or_placeholder"

TAG_TRANSIENT = "[SOURCE UNVERIFIED — transient]"
TAG_DEAD = "[SOURCE UNREACHABLE — dead]"
TAG_PAYWALLED = "[SOURCE PAYWALLED]"
TAG_HALLUCINATED = "[NO SOURCE — likely fabricated]"
# Live-but-unfetched holds the honest [HEURISTIC] floor (D-5(a)); a fetch/validation
# error gets a distinct, loudly-logged follow-up tag (D-5(c)) — never a silent [NO SOURCE].
TAG_CITED_UNFETCHED = "[HEURISTIC]"
TAG_FETCH_ERROR = "[SOURCE UNVERIFIED — fetch error]"
TAG_BARE_OR_PLACEHOLDER = "[NO SOURCE — bare/placeholder URL]"

_DEAD_STATUSES = frozenset({404, 410})
_PAYWALL_STATUSES = frozenset({401, 403})
_SERVER_ERROR_MIN = 500


def classify_url(http_status: int, error_kind: str = "") -> dict:
    """Classify a non-validated URL. Returns ``{classification, tag, downgrade}``.

    ``downgrade`` is True only for ``dead`` and ``hallucinated`` — the two classes
    where the source is genuinely unavailable/fabricated. ``transient`` and
    ``paywalled`` keep the citation (the source likely exists), tagged for a
    human re-check.
    """
    # DNS / malformed-url failures = the URL does not resolve to a real host.
    if error_kind == ERR_DNS:
        return {
            "classification": CLASS_HALLUCINATED,
            "tag": TAG_HALLUCINATED,
            "downgrade": True,
        }
    # Network-level failures with no HTTP response = likely transient.
    if error_kind in (ERR_TIMEOUT, ERR_CONNECT):
        return {"classification": CLASS_TRANSIENT, "tag": TAG_TRANSIENT, "downgrade": False}

    if http_status in _DEAD_STATUSES:
        return {"classification": CLASS_DEAD, "tag": TAG_DEAD, "downgrade": True}
    if http_status in _PAYWALL_STATUSES:
        return {"classification": CLASS_PAYWALLED, "tag": TAG_PAYWALLED, "downgrade": False}
    if http_status >= 500:
        return {"classification": CLASS_TRANSIENT, "tag": TAG_TRANSIENT, "downgrade": False}
    if 200 <= http_status < 400:
        # Reachable — not a violation class. Defensive: callers only classify
        # failed URLs, but if a live one arrives, never downgrade it.
        return {"classification": CLASS_LIVE, "tag": "", "downgrade": False}

    # Unknown status (e.g. 0 with no error_kind, or 4xx other than dead/paywall):
    # conservative — treat as transient, keep the citation, flag for re-check.
    return {"classification": CLASS_TRANSIENT, "tag": TAG_TRANSIENT, "downgrade": False}


def classify_cited_unfetched(http_status: int, error_kind: str = "") -> dict:
    """Classify a cited ``[VERIFIABLE]`` URL that is absent from the provenance ledger.

    TASK-0 T-05 (Defect E, D-5). The URL was cited but never fetched into the ledger
    this run — the reason decides the tag. Returns
    ``{classification, tag, downgrade, fetch_error}``:

    - live 2xx, no error → ``cited_unfetched`` → hold ``[HEURISTIC]`` (the honest floor;
      the ``[VERIFIABLE]`` contract — fetched + in-ledger + validated — wasn't met).
    - fetch/validation errored (timeout / connection / 5xx) → ``fetch_error`` → the
      distinct ``[SOURCE UNVERIFIED — fetch error]`` tag (loudly logged by the caller).
    - genuinely dead (404/410) / hallucinated (NXDOMAIN) / paywalled → DEFER to
      :func:`classify_url` — unchanged downgrade behavior (no regression).

    ``downgrade`` is True for cited_unfetched (``[VERIFIABLE]`` → ``[HEURISTIC]``) and
    fetch_error (``[VERIFIABLE]`` → the distinct tag); never a silent ``[NO SOURCE]``.
    """
    # Genuinely gone / fabricated / paywalled — unchanged behavior (do not intercept).
    if error_kind == ERR_DNS or http_status in _DEAD_STATUSES or http_status in _PAYWALL_STATUSES:
        verdict = classify_url(http_status, error_kind)
        verdict["fetch_error"] = False
        return verdict
    # Fetch/validation actually errored (network timeout, connection failure, 5xx).
    if error_kind in (ERR_TIMEOUT, ERR_CONNECT) or http_status >= _SERVER_ERROR_MIN:
        return {
            "classification": CLASS_FETCH_ERROR,
            "tag": TAG_FETCH_ERROR,
            "downgrade": True,
            "fetch_error": True,
        }
    # Live 2xx (or unknown-benign) — a real URL simply not fetched into the ledger.
    return {
        "classification": CLASS_CITED_UNFETCHED,
        "tag": TAG_CITED_UNFETCHED,
        "downgrade": True,
        "fetch_error": False,
    }
