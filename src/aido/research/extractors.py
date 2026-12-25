"""Two-tier content extraction chain for web fetch (TASK-0 T-06, D5, OQ5).

Chain: TrafilaturaExtractor (fast=False) → MarkdownifyExtractor.

OQ5 Round 10 decision: trafilatura v2.0.0 already uses readability-lxml and
justext as internal fallbacks when fast=False. No ReadabilityExtractor needed.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import structlog
import trafilatura
from bs4 import BeautifulSoup
from markdownify import MarkdownConverter

log = structlog.get_logger("aido.research.extractors")


@dataclass
class ExtractedDocument:
    url: str
    title: str
    markdown: str
    extractor_name: str
    char_count: int


class ContentExtractor(ABC):
    @abstractmethod
    def extract(self, html: str, url: str) -> ExtractedDocument | None:
        """Extract content from HTML. Returns None on failure or empty result."""
        ...


class TrafilaturaExtractor(ContentExtractor):
    """Primary extractor — trafilatura with fast=False enables internal fallbacks.

    With fast=False, trafilatura v2.0.0 tries its own main algorithm, then
    falls back to readability-lxml and justext internally before giving up.
    """

    def extract(self, html: str, url: str) -> ExtractedDocument | None:
        if not html:
            return None
        try:
            result = trafilatura.extract(
                html,
                url=url,
                include_links=False,
                include_images=False,
                include_tables=True,
                output_format="markdown",
                fast=False,
            )
            if not result or len(result.strip()) < 50:
                return None
            meta = trafilatura.extract_metadata(html, default_url=url)
            title = (meta.title or "") if meta else ""
            return ExtractedDocument(
                url=url,
                title=title,
                markdown=result,
                extractor_name="trafilatura",
                char_count=len(result),
            )
        except Exception as exc:  # noqa: BLE001 — trafilatura extraction failure returns None; caller tries next extractor
            log.debug("trafilatura_extract_failed", url=url, error=str(exc))
            return None


class MarkdownifyExtractor(ContentExtractor):
    """Convert the visible page to Markdown when main-content extraction fails."""

    def extract(self, html: str, url: str) -> ExtractedDocument | None:
        if not html:
            return None
        try:
            soup = BeautifulSoup(html, "html.parser")
            for tag in reversed(soup.find_all(("head", "img", "script", "style"))):
                tag.decompose()
            markdown = MarkdownConverter(heading_style="atx", bullets="*").convert_soup(soup)
            if not markdown or len(markdown.strip()) < 20:
                return None
            return ExtractedDocument(
                url=url,
                title="",
                markdown=markdown,
                extractor_name="markdownify",
                char_count=len(markdown),
            )
        except Exception as exc:  # noqa: BLE001 — conversion errors return the chain's no-content result
            log.debug("markdownify_extract_failed", url=url, error=str(exc))
            return None


class ExtractorChain:
    """Tries each extractor in order, returns the first non-None result."""

    def __init__(self, extractors: list[ContentExtractor]) -> None:
        self._extractors = extractors

    def extract(self, html: str, url: str) -> ExtractedDocument | None:
        for extractor in self._extractors:
            result = extractor.extract(html, url)
            if result is not None:
                return result
        return None


def default_chain() -> ExtractorChain:
    """Build the standard two-tier chain: Trafilatura, then Markdownify."""
    return ExtractorChain([TrafilaturaExtractor(), MarkdownifyExtractor()])
