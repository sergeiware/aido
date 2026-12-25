"""OpenReview API v2: look up papers and get PDF URLs."""

from __future__ import annotations

import re
from dataclasses import dataclass

import requests

_API_V2 = "https://api2.openreview.net"
_API_V1 = "https://api.openreview.net"
_FORUM_RE = re.compile(r"openreview\.net/forum\?id=([A-Za-z0-9\-_]+)", re.IGNORECASE)
_PDF_RE = re.compile(r"openreview\.net/pdf\?id=([A-Za-z0-9\-_]+)", re.IGNORECASE)


@dataclass
class OpenReviewMeta:
    found: bool
    title: str = ""
    forum_id: str = ""
    pdf_url: str | None = None


def extract_forum_id(url: str) -> str | None:
    """Extract the forum ID from an openreview.net URL."""
    m = _FORUM_RE.search(url) or _PDF_RE.search(url)
    return m.group(1) if m else None


def _parse_notes_response(data: dict, forum_id: str) -> OpenReviewMeta | None:
    """Parse a /notes response dict. Returns None if no notes found."""
    notes = data.get("notes", [])
    if not notes:
        return None
    note = notes[0]
    content = note.get("content", {})
    title = content.get("title", {})
    if isinstance(title, dict):
        title = title.get("value", "")
    pdf_path = content.get("pdf", {})
    if isinstance(pdf_path, dict):
        pdf_path = pdf_path.get("value", "")
    pdf_url = None
    if pdf_path and isinstance(pdf_path, str) and pdf_path.startswith("/"):
        pdf_url = f"https://openreview.net{pdf_path}"
    return OpenReviewMeta(found=True, title=str(title), forum_id=forum_id, pdf_url=pdf_url)


def _fetch_notes(base_url: str, forum_id: str) -> OpenReviewMeta | None:
    """Try one API base URL. Returns None on any error or empty result."""
    try:
        resp = requests.get(
            f"{base_url}/notes",
            params={"id": forum_id},
            timeout=10,
            headers={"User-Agent": "aido-citation-validator/1.0"},
        )
        if resp.status_code != 200:
            return None
        return _parse_notes_response(resp.json(), forum_id)
    except Exception:
        return None


def get_paper(forum_id: str) -> OpenReviewMeta:
    """Look up a paper by forum ID. Tries API v2 first, falls back to v1.

    API v2 (api2.openreview.net) hosts papers from ~2022 onwards.
    API v1 (api.openreview.net) hosts older submissions and some workshop papers.
    """
    result = _fetch_notes(_API_V2, forum_id)
    if result is not None:
        return result
    result = _fetch_notes(_API_V1, forum_id)
    if result is not None:
        return result
    return OpenReviewMeta(found=False)
