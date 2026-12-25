"""Fast heuristic check for research citation presence (TASK-0 T-07, D11 Phase 0).

Detects arXiv IDs, DOIs, and ACL Anthology IDs in text. Returns False immediately
when no patterns match — callers skip the full TASK-0 citation validation.
"""

from __future__ import annotations

import re

# arXiv: "arXiv:YYMM.NNNNN", "arxiv:...", "arxiv.org/abs/..."
_ARXIV_RE = re.compile(r"(?i)arxiv[:\s/]+\d{2}\d{2}\.\d{4,5}|arxiv\.org/abs/\d{4}\.\d{4,5}")

# DOI: "10.NNNN/..." — standard DOI prefix pattern
_DOI_RE = re.compile(r"\b10\.\d{4,9}/\S+")

# ACL Anthology: "YYYY.venue-type.N" — e.g. "2023.acl-long.42", "2022.emnlp-main.100"
_ACL_RE = re.compile(r"\b20\d{2}\.[a-z]+-[a-z]+\.\d+\b")


def has_research_citations(text: str) -> bool:
    """Return True if text contains at least one recognisable research citation.

    Checks for arXiv IDs, DOIs, and ACL Anthology IDs. Designed to run in <100ms
    on typical synthesis output (plain regex scan, no I/O).
    """
    if not text:
        return False
    return bool(_ARXIV_RE.search(text) or _DOI_RE.search(text) or _ACL_RE.search(text))
