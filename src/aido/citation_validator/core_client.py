"""CORE API v3: open-access full-text lookup."""

from __future__ import annotations

import os
from dataclasses import dataclass

import requests

_BASE_URL = "https://api.core.ac.uk/v3"


@dataclass
class CoreResult:
    found: bool
    title: str = ""
    doi: str = ""
    download_url: str | None = None


def get_by_doi(doi: str) -> CoreResult:
    """Look up a paper in CORE by DOI. Requires CORE_API_KEY env var."""
    api_key = os.environ.get("CORE_API_KEY")
    if not api_key:
        return CoreResult(found=False)
    try:
        resp = requests.get(
            f"{_BASE_URL}/search/works",
            params={"q": f"doi:{doi}", "limit": 1},
            headers={
                "Authorization": f"Bearer {api_key}",
                "User-Agent": "aido-citation-validator/1.0",
            },
            timeout=10,
        )
        if resp.status_code != 200:
            return CoreResult(found=False)
        data = resp.json()
        results = data.get("results", [])
        if not results:
            return CoreResult(found=False)
        item = results[0]
        title = item.get("title", "")
        download_url = item.get("downloadUrl")
        if not download_url:
            for link in item.get("links", []):
                if link.get("type") == "download":
                    download_url = link.get("url")
                    break
        return CoreResult(
            found=True,
            title=title,
            doi=item.get("doi", ""),
            download_url=download_url,
        )
    except Exception:
        return CoreResult(found=False)
