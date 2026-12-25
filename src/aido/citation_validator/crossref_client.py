"""CrossRef via habanero: parallel metadata cross-check for DOI-backed papers."""

from dataclasses import dataclass

from habanero import Crossref

from aido.aido_config import load_citation_contact_email


@dataclass
class CrossrefMeta:
    found: bool
    title: str = ""
    authors: list[str] = None
    year: int | None = None

    def __post_init__(self):
        if self.authors is None:
            self.authors = []


def get_by_doi(doi: str) -> CrossrefMeta:
    client = Crossref(mailto=load_citation_contact_email())
    try:
        result = client.works(ids=doi)
        item = result.get("message", {})
        titles = item.get("title", [])
        title = titles[0] if titles else ""
        raw_authors = item.get("author", [])
        authors = [f"{a.get('given', '')} {a.get('family', '')}".strip() for a in raw_authors]
        issued = item.get("issued", {}).get("date-parts", [[]])
        year = issued[0][0] if issued and issued[0] else None
        return CrossrefMeta(found=True, title=title, authors=authors, year=year)
    except Exception:
        return CrossrefMeta(found=False)


def search(query: str) -> CrossrefMeta:
    """Fuzzy title search — used as fallback when no DOI available."""
    client = Crossref(mailto=load_citation_contact_email())
    try:
        results = client.works(query=query, limit=1)
        items = results.get("message", {}).get("items", [])
        if not items:
            return CrossrefMeta(found=False)
        item = items[0]
        titles = item.get("title", [])
        title = titles[0] if titles else ""
        raw_authors = item.get("author", [])
        authors = [f"{a.get('given', '')} {a.get('family', '')}".strip() for a in raw_authors]
        issued = item.get("issued", {}).get("date-parts", [[]])
        year = issued[0][0] if issued and issued[0] else None
        return CrossrefMeta(found=True, title=title, authors=authors, year=year)
    except Exception:
        return CrossrefMeta(found=False)
