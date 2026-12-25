"""Web fetch utility — httpx + ExtractorChain (TASK-0 T-09, D5).

fetch_and_extract() is a utility function, not a graph node. It is called
inside claude_researcher_node's URL processing loop when web_fetch config
is enabled. Falls back to plain urllib when httpx/trafilatura are unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass

import structlog

log = structlog.get_logger("aido.research.web_fetch")

_HEADERS = {
    "User-Agent": "aido-research/2.0 (TASK-0; +https://github.com/)",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
}


@dataclass
class FetchResult:
    """Structured result of a fetch+extract (TASK-0 T-02).

    Carries the extracted ``text`` plus the source metadata needed for the
    provenance ledger (URL, title, extractor, char count) and a clear
    success/failure signal so failed fetches are distinguishable (TASK-0
    fail-loud spirit) rather than silently treated as empty content.
    """

    text: str
    url: str
    title: str = ""
    char_count: int = 0
    extractor_name: str = ""
    extraction_ok: bool = False
    failure_reason: str = ""


def fetch_and_extract(url: str, web_fetch_config: dict | None = None) -> str:
    """Fetch URL and extract main content as markdown (string convenience wrapper).

    Backward-compatible entry point: returns just the extracted text (or an
    error/placeholder string on failure), exactly as before. New callers that
    need source provenance should use :func:`fetch_and_extract_doc`.
    """
    return fetch_and_extract_doc(url, web_fetch_config).text


def fetch_and_extract_doc(url: str, web_fetch_config: dict | None = None) -> FetchResult:
    """Fetch URL and extract main content, returning structured provenance.

    Uses httpx for fetching and the two-tier ExtractorChain for extraction.

    Args:
        url: URL to fetch
        web_fetch_config: serialised WebFetchConfig dict from research_config

    Returns:
        A :class:`FetchResult` with the extracted text and source metadata.
        ``extraction_ok`` is True only when usable source text was obtained;
        ``failure_reason`` explains a False result.
    """
    cfg = web_fetch_config or {}
    timeout_s: int = cfg.get("timeout_s", 30)
    max_body_bytes: int = cfg.get("max_body_bytes", 5_242_880)
    max_extract_chars: int = cfg.get("max_extract_chars", 50_000)

    try:
        import httpx

        with httpx.Client(follow_redirects=True, timeout=timeout_s) as client:
            resp = client.get(url, headers=_HEADERS)
            resp.raise_for_status()
            content_type = resp.headers.get("content-type", "")
            if "text" not in content_type and "html" not in content_type:
                reason = f"non-text content: {content_type}"
                return FetchResult(
                    text=f"[non-text content at {url}: {content_type}]",
                    url=url,
                    extraction_ok=False,
                    failure_reason=reason,
                )
            html = resp.content[:max_body_bytes].decode("utf-8", errors="replace")

    except Exception as exc:  # noqa: BLE001 — httpx fetch failure falls back to urllib
        log.debug("web_fetch_failed", url=url, error=str(exc))
        return _fallback_fetch(url, timeout_s)

    # Extract content via ExtractorChain
    try:
        from aido.research.extractors import default_chain

        chain = default_chain()
        doc = chain.extract(html, url)
        if doc is not None:
            content = doc.markdown[:max_extract_chars]
            log.debug(
                "web_fetch_extracted",
                url=url,
                extractor=doc.extractor_name,
                chars=len(content),
            )
            return FetchResult(
                text=content,
                url=url,
                title=doc.title,
                char_count=len(content),
                extractor_name=doc.extractor_name,
                extraction_ok=bool(content),
                failure_reason="" if content else "extractor returned empty content",
            )
        return FetchResult(
            text=f"[extraction failed for {url} — no content found]",
            url=url,
            extraction_ok=False,
            failure_reason="no content extracted",
        )

    except Exception as exc:  # noqa: BLE001 — extraction failure falls back to raw HTML
        log.debug("web_fetch_extract_error", url=url, error=str(exc))
        raw = html[:max_extract_chars]
        return FetchResult(
            text=raw,
            url=url,
            char_count=len(raw),
            extractor_name="raw-html",
            extraction_ok=bool(raw),
            failure_reason=f"extractor error: {exc}",
        )


def _fallback_fetch(url: str, timeout_s: int = 30) -> FetchResult:
    """Fallback to plain urllib when httpx is unavailable or fails."""
    import urllib.request

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "aido-research/1.0"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read(131072)
            content_type = resp.headers.get("Content-Type", "")
            if "text" in content_type:
                text = raw.decode("utf-8", errors="replace")
                return FetchResult(
                    text=text,
                    url=url,
                    char_count=len(text),
                    extractor_name="urllib-fallback",
                    extraction_ok=bool(text),
                    failure_reason="" if text else "fallback returned empty body",
                )
            return FetchResult(
                text=f"[binary content at {url}]",
                url=url,
                extraction_ok=False,
                failure_reason=f"binary content: {content_type}",
            )
    except Exception as exc:  # noqa: BLE001 — fallback urllib fetch failure returns error result
        return FetchResult(
            text=f"[fetch failed for {url}: {exc}]",
            url=url,
            extraction_ok=False,
            failure_reason=f"fetch failed: {exc}",
        )
