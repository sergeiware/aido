"""URL pattern classification for citation venues."""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlparse

ARXIV_RE = re.compile(r"arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5})", re.IGNORECASE)
OPENREVIEW_RE = re.compile(r"openreview\.net/(?:forum|pdf)\?id=([A-Za-z0-9\-_]+)", re.IGNORECASE)
ACL_RE = re.compile(r"aclanthology\.org/([A-Za-z0-9.\-]+)", re.IGNORECASE)
DOI_URL_RE = re.compile(r'(?:dx\.)?doi\.org/(10\.\d{4,}/[^\s\])"]+)', re.IGNORECASE)

_ACADEMIC_DOMAINS = frozenset(
    {
        "proceedings.mlr.press",
        "papers.nips.cc",
        "neurips.cc",
        "icml.cc",
        "iclr.cc",
        "aaai.org",
        "ijcai.org",
        "dl.acm.org",
        "ieee.org",
        "springer.com",
        "nature.com",
        "science.org",
        "pnas.org",
        "cell.com",
        "wiley.com",
        "tandfonline.com",
        "sagepub.com",
        "biorxiv.org",
        "medrxiv.org",
        "royalsocietypublishing.org",
        "oup.com",
        "cambridge.org",
    }
)


def classify_url(url: str) -> str:
    """Return venue type: 'arxiv' | 'openreview' | 'acl' | 'doi' | 'unknown'."""
    if ARXIV_RE.search(url):
        return "arxiv"
    if OPENREVIEW_RE.search(url):
        return "openreview"
    if ACL_RE.search(url):
        return "acl"
    if DOI_URL_RE.search(url):
        return "doi"
    return "unknown"


def looks_academic(url: str) -> bool:
    """Heuristic: does this URL look like it's from an academic venue?"""
    try:
        parsed = urlparse(url)
        # `lstrip("www.")` strips any leading run of {'w', '.'} CHARACTERS, not the
        # prefix — so `whoi.edu` became `hoi.edu`, `web.mit.edu` became `eb.mit.edu`,
        # and `www.wiley.com` became `iley.com`, which then failed the exact-match
        # test against `wiley.com` in _ACADEMIC_DOMAINS below (B005).
        host = parsed.netloc.lower().removeprefix("www.")
        if any(host == d or host.endswith("." + d) for d in _ACADEMIC_DOMAINS):
            return True
        path = parsed.path.lower()
        return any(
            kw in path for kw in ("/paper/", "/abs/", "/pdf/", "/proceedings/", "/conference/")
        )
    except Exception:
        return False


@dataclass
class UnknownVenueCitation:
    url: str
    source_line: int
    context_line: str = ""
    claim: str = ""
