"""OpenAlex via pyalex: tertiary metadata fallback when S2 doesn't know a paper."""

from dataclasses import dataclass

import pyalex
from pyalex import Works

from aido.aido_config import load_citation_contact_email


@dataclass
class OpenAlexMeta:
    found: bool
    title: str = ""
    authors: list[str] = None
    year: int | None = None

    def __post_init__(self):
        if self.authors is None:
            self.authors = []


def get_by_arxiv_id(arxiv_id: str) -> OpenAlexMeta:
    # arXiv papers get a canonical DOI: 10.48550/arXiv.NNNN.NNNNN
    return get_by_doi(f"10.48550/arxiv.{arxiv_id}")


def get_by_doi(doi: str) -> OpenAlexMeta:
    """Look up a paper by DOI in OpenAlex."""
    pyalex.config.email = load_citation_contact_email()
    try:
        results = Works().filter(doi=doi).get()
        if not results:
            return OpenAlexMeta(found=False)
        item = results[0]
        title = item.get("title", "")
        raw_authors = item.get("authorships", [])
        authors = [a.get("author", {}).get("display_name", "") for a in raw_authors]
        year = item.get("publication_year")
        return OpenAlexMeta(found=True, title=title, authors=authors, year=year)
    except Exception:
        return OpenAlexMeta(found=False)


def search(query: str) -> OpenAlexMeta:
    """Title search fallback."""
    pyalex.config.email = load_citation_contact_email()
    try:
        results = Works().search(query).get(per_page=1)
        if not results:
            return OpenAlexMeta(found=False)
        item = results[0]
        title = item.get("title", "")
        raw_authors = item.get("authorships", [])
        authors = [a.get("author", {}).get("display_name", "") for a in raw_authors]
        year = item.get("publication_year")
        return OpenAlexMeta(found=True, title=title, authors=authors, year=year)
    except Exception:
        return OpenAlexMeta(found=False)
