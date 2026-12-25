"""Claim→quote extraction for the provenance ledger (TASK-0 T-04).

Maps each substantive claim in the worker findings to a *verbatim* quote from a
fetched source (D1b). Runs at the researcher per-round boundary, reading the
un-compressed ``fetched_sources`` captured in T-02. The extractor is an LLM, so
its output is guarded: a produced quote is accepted only if it actually appears
in the named source's text (no fabricated quotes enter the ledger).

This module holds the pure, LLM-free pieces (prompt assembly, response parse,
quote-presence guard). The graph node that runs the LLM lives in
``aido.nodes.provenance``.
"""

from __future__ import annotations

import json
import re

from aido.research.provenance import ProvenanceEntry, dedup_ledger, make_claim_hash

_WS_RE = re.compile(r"\s+")


def _norm_ws(text: str) -> str:
    """Collapse runs of whitespace to a single space (for reflow-tolerant match)."""
    return _WS_RE.sub(" ", text or "").strip()


def quote_present(quote: str, source_text: str, *, min_chars: int = 1) -> bool:
    """True if ``quote`` appears in ``source_text`` (whitespace-normalized).

    Case- and content-exact, but tolerant of whitespace reflow (extractors and
    LLMs routinely re-wrap lines). This is the anti-fabrication guard.
    """
    normalized_quote = _norm_ws(quote)
    if len(normalized_quote) < max(1, min_chars):
        return False
    return normalized_quote in _norm_ws(source_text)


def build_sources_block(fetched_sources: list[dict], *, per_source_chars: int = 6000) -> str:
    """Render fetched sources for the extraction prompt.

    Only sources with usable text (``extraction_ok``) are included; each is
    truncated to ``per_source_chars`` to bound prompt size.
    """
    blocks: list[str] = []
    for idx, src in enumerate(fetched_sources, start=1):
        if not src.get("extraction_ok"):
            continue
        text = (src.get("text") or "")[:per_source_chars]
        if not text.strip():
            continue
        url = src.get("url", "")
        title = src.get("title", "")
        header = f"### SOURCE {idx}: {url}"
        if title:
            header += f"  ({title})"
        blocks.append(f"{header}\n{text}")
    return "\n\n".join(blocks)


def sources_by_url(fetched_sources: list[dict]) -> dict[str, str]:
    """Map URL → extracted text for the quote-presence guard (ok sources only)."""
    out: dict[str, str] = {}
    for src in fetched_sources:
        if src.get("extraction_ok") and src.get("text"):
            out[src.get("url", "")] = src["text"]
    return out


def _parse_json_array(raw: str) -> list[dict]:
    """Parse a JSON array from an LLM response, tolerating code fences/prose."""
    if not raw or not raw.strip():
        return []
    text = raw.strip()
    if text.startswith("```"):
        # strip the opening fence (``` or ```json) and any trailing fence
        text = text.split("```", 2)[1] if "```" in text[3:] else text[3:]
        text = text.removeprefix("json")
        text = text.strip()
        if text.endswith("```"):
            text = text[:-3].strip()
    try:
        parsed = json.loads(text)
    except Exception:  # noqa: BLE001 — primary JSON parse failure triggers fallback extraction of first [...] span
        # Last resort: extract the first [...] span
        start, end = text.find("["), text.rfind("]")
        if start != -1 and end != -1 and end > start:
            try:
                parsed = json.loads(text[start : end + 1])
            except Exception:  # noqa: BLE001 — fallback parse also failed; returns empty list (no provenance extracted)
                return []
        else:
            return []
    return parsed if isinstance(parsed, list) else []


def parse_extraction_response(
    raw: str,
    source_text_by_url: dict[str, str],
    *,
    min_quote_chars: int = 20,
) -> list[ProvenanceEntry]:
    """Parse the extractor's JSON and build guarded ledger entries.

    Each item must name a fetched ``source_url`` and a ``verbatim_quote`` that
    is present in that source (anti-fabrication). Rejected: missing fields,
    unknown/hallucinated URLs, too-short quotes, quotes absent from the source.
    Returned entries carry ``claim``, ``source_url``, ``verbatim_quote``,
    ``claim_hash`` (verdict/commits fill in later stages). Deduped by hash.
    """
    entries: list[ProvenanceEntry] = []
    for item in _parse_json_array(raw):
        if not isinstance(item, dict):
            continue
        claim = (item.get("claim") or "").strip()
        url = (item.get("source_url") or "").strip()
        quote = (item.get("verbatim_quote") or "").strip()
        if not (claim and url and quote):
            continue
        source_text = source_text_by_url.get(url)
        if source_text is None:
            continue  # hallucinated / non-fetched URL
        if len(_norm_ws(quote)) < min_quote_chars:
            continue  # trivially short — not meaningful provenance
        if not quote_present(quote, source_text, min_chars=min_quote_chars):
            continue  # fabricated quote — not actually in the source
        entries.append(
            ProvenanceEntry(
                claim=claim,
                source_url=url,
                verbatim_quote=quote,
                claim_hash=make_claim_hash(claim, url, quote),
            )
        )
    return dedup_ledger(entries)
