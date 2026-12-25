"""Unpaywall: discover open-access PDF URL for any DOI."""

from __future__ import annotations

from dataclasses import dataclass

import requests

from aido.aido_config import load_citation_contact_email

_BASE_URL = "https://api.unpaywall.org/v2"


@dataclass
class UnpaywallResult:
    found: bool
    pdf_url: str | None = None
    version: str | None = None


def get_oa_pdf_url(doi: str) -> UnpaywallResult:
    """Return the best OA PDF URL for a DOI, or UnpaywallResult(found=False)."""
    email = load_citation_contact_email(required=True)
    try:
        resp = requests.get(
            f"{_BASE_URL}/{doi}",
            params={"email": email},
            timeout=10,
            headers={"User-Agent": "aido-citation-validator/1.0"},
        )
        if resp.status_code != 200:
            return UnpaywallResult(found=False)
        data = resp.json()
        loc = data.get("best_oa_location") or {}
        pdf_url = loc.get("url_for_pdf") or loc.get("url")
        version = loc.get("version")
        if pdf_url:
            return UnpaywallResult(found=True, pdf_url=pdf_url, version=version)
        for loc in data.get("oa_locations", []):
            pdf_url = loc.get("url_for_pdf") or loc.get("url")
            if pdf_url:
                return UnpaywallResult(found=True, pdf_url=pdf_url, version=loc.get("version"))
        return UnpaywallResult(found=False)
    except Exception:
        return UnpaywallResult(found=False)
