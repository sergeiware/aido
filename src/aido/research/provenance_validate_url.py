"""Live URL validation for the citation-enforcement gate (TASK-0 T-3).

``validate_url_live(url)`` checks that a source URL is actually reachable (HEAD,
then GET when HEAD is blocked/unsupported) and returns a structured record the
enforcement gate (T-7) and classifier (T-8) consume. It is network-bounded but
fully mockable and **never raises** — a dead/unreachable URL is recorded as such
(with an ``error_kind`` the classifier maps to dead/transient/hallucinated), so
a failed validation gets tagged, not crashed on (TASK-0 fail-loud spirit).
"""

from __future__ import annotations

import time

import structlog

log = structlog.get_logger("aido.research.provenance_validate_url")

_HEADERS = {
    "User-Agent": "aido-research/2.0 (TASK-0 citation-validation; +https://github.com/)",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

# HEAD often returns these for live pages that just don't support/permit HEAD —
# retry such with GET before concluding anything about liveness.
_RETRY_WITH_GET = frozenset({403, 405, 501})

# Error-kind taxonomy fed to the T-8 classifier.
ERR_NONE = ""
ERR_TIMEOUT = "timeout"
ERR_DNS = "dns"
ERR_CONNECT = "connect"
ERR_OTHER = "other"


def _is_live_status(status: int) -> bool:
    """A 2xx/3xx status means the URL is reachable/live."""
    return 200 <= status < 400


def _classify_exception(exc: Exception) -> str:
    """Map a fetch exception to an ``ERR_*`` kind (best-effort, import-safe)."""
    transient_dns_markers = (
        "temporary failure in name resolution",
        "try again",
    )
    try:
        import httpx

        if isinstance(exc, httpx.TimeoutException):
            return ERR_TIMEOUT
        if isinstance(exc, httpx.ConnectError):
            msg = str(exc).lower()
            if any(m in msg for m in transient_dns_markers):
                return ERR_CONNECT
            dns_markers = (
                "name or service not known",
                "nodename nor servname",
                "no address associated",
                "getaddrinfo",
            )
            if any(m in msg for m in dns_markers):
                return ERR_DNS
            return ERR_CONNECT
    except Exception:  # noqa: BLE001, S110 — httpx import failure falls through to text-based error classification
        pass
    msg = str(exc).lower()
    if "timeout" in msg or "timed out" in msg:
        return ERR_TIMEOUT
    if any(m in msg for m in transient_dns_markers):
        return ERR_CONNECT
    if "getaddrinfo" in msg or "name or service not known" in msg or "nodename" in msg:
        return ERR_DNS
    return ERR_OTHER


def validate_url_live(url: str, *, timeout_s: int = 10) -> dict:
    """Validate that ``url`` is live; return a record (never raises).

    Returns ``{url, http_status, validated_live, validated_at, error, error_kind}``.
    ``http_status`` is 0 when no response was received (network error); the
    ``error_kind`` then carries the diagnosis (timeout / dns / connect / other).
    """
    record = {
        "url": url,
        "http_status": 0,
        "validated_live": False,
        "validated_at": time.time(),
        "error": "",
        "error_kind": ERR_NONE,
    }
    if not url or not url.lower().startswith(("http://", "https://")):
        record["error"] = "malformed or non-http url"
        record["error_kind"] = ERR_DNS  # not a resolvable web URL → treat as fabricated
        return record

    try:
        import httpx
    except Exception as exc:  # noqa: BLE001
        record["error"] = f"httpx unavailable: {exc}"
        record["error_kind"] = ERR_OTHER
        return record

    try:
        with httpx.Client(follow_redirects=True, timeout=timeout_s, headers=_HEADERS) as client:
            try:
                resp = client.head(url)
                status = resp.status_code
                if status in _RETRY_WITH_GET or status >= 500:
                    resp = client.get(url)
                    status = resp.status_code
            except Exception:  # noqa: BLE001 — HEAD unsupported by server; fall back to GET
                resp = client.get(url)
                status = resp.status_code
            record["http_status"] = status
            record["validated_live"] = _is_live_status(status)
    except Exception as exc:  # noqa: BLE001 — recorded, never raised
        record["error"] = str(exc)
        record["error_kind"] = _classify_exception(exc)

    log.info(
        "citation_url_validated",
        url=url,
        http_status=record["http_status"],
        live=record["validated_live"],
        error_kind=record["error_kind"],
    )
    return record
