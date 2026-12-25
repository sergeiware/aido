"""DBLP: CS paper metadata search. Free, no API key required."""

from __future__ import annotations

import re
from dataclasses import dataclass

import requests

_SEARCH_URL = "https://dblp.org/search/publ/api"
_HTML_TAG_RE = re.compile(r"<[^>]+>")


@dataclass
class DBLPMeta:
    found: bool
    title: str = ""
    year: int | None = None
    doi: str = ""
    venue: str = ""


def search(title: str, max_results: int = 1) -> DBLPMeta:
    """Search DBLP for a paper by title. Returns the top result or DBLPMeta(found=False)."""
    try:
        resp = requests.get(
            _SEARCH_URL,
            params={"q": title[:200], "format": "json", "h": max_results},
            timeout=10,
            headers={"User-Agent": "aido-citation-validator/1.0"},
        )
        if resp.status_code != 200:
            return DBLPMeta(found=False)
        data = resp.json()
        hits = data.get("result", {}).get("hits", {}).get("hit", [])
        if not hits:
            return DBLPMeta(found=False)
        info = hits[0].get("info", {})
        title_raw = info.get("title", "")
        title_clean = _HTML_TAG_RE.sub("", title_raw).strip()
        year_raw = info.get("year")
        year = int(year_raw) if year_raw else None
        doi = info.get("doi", "")
        venue = info.get("venue", "") or info.get("booktitle", "")
        if isinstance(venue, list):
            venue = venue[0] if venue else ""
        return DBLPMeta(found=True, title=title_clean, year=year, doi=doi, venue=str(venue))
    except Exception:
        return DBLPMeta(found=False)
