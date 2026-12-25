"""Parse markdown research docs: extract arXiv IDs, claim sentences, and URLs."""

import re
from dataclasses import dataclass, field
from pathlib import Path

# Matches arxiv.org/abs/NNNN.NNNNN[vN] and bare arXiv:NNNN.NNNNN[vN]
_ARXIV_URL_RE = re.compile(
    r"arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5}(?:v\d+)?)",
    re.IGNORECASE,
)
_ARXIV_REF_RE = re.compile(
    r"arXiv:(\d{4}\.\d{4,5}(?:v\d+)?)",
    re.IGNORECASE,
)
# DOIs: 10.NNNN/anything (used for arXiv-line DOI metadata cross-check)
_DOI_RE = re.compile(r'\b(10\.\d{4,}/[^\s\])"]+)')
# Explicit DOI markers (D1 Option A):
#   - doi.org/{doi} URLs (doi.org, dx.doi.org, https/http)
#   - doi: {doi} or DOI: {doi} prefixed references
_DOI_URL_RE = re.compile(
    r'https?://(?:dx\.)?doi\.org/(10\.\d{4,}/[^\s\])"]+)',
    re.IGNORECASE,
)
_DOI_PREFIX_RE = re.compile(
    r'\bdoi:\s*(10\.\d{4,}/[^\s\])"]+)',
    re.IGNORECASE,
)
# ACL Anthology URLs: aclanthology.org/{id} where id has no inherent DOI.
# These papers have DOIs assigned upstream (10.18653/v1/{id}).
_ACL_URL_RE = re.compile(
    r'aclanthology\.org/([A-Za-z0-9.\-]+?)(?:/?|\.pdf|\.bib)?(?=[\s\])"]|$)',
    re.IGNORECASE,
)
_OPENREVIEW_RE = re.compile(
    r"openreview\.net/(?:forum|pdf)\?id=([A-Za-z0-9\-_]+)",
    re.IGNORECASE,
)
# All markdown URLs
_URL_RE = re.compile(r'https?://[^\s\])"]+')
# TASK-0 D1/D11: GFM footnote definition lines (``[^label]: text``) + the markdown
# link within them. Mirrors the TASK-0 footnote regex so both surfaces agree.
_FOOTNOTE_DEF_RE = re.compile(r"^\[\^([^\]]+)\]:\s*(.*)$", re.MULTILINE)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^\s)]+)\)")


@dataclass
class Citation:
    arxiv_id: str  # normalized, no version suffix
    raw_id: str  # as found in the doc (may include vN)
    claim: str  # nearest claim sentence
    context: str  # surrounding paragraph (for NLI input)
    source_line: int
    doi: str = ""


@dataclass
class NonArxivCitation:
    """A DOI, ACL, or OpenReview citation extracted from a research doc."""

    doi: str  # normalized DOI or (for openreview) forum_id
    raw: str  # raw match text (URL or doi: prefix form)
    context_line: str  # the line the citation appeared on
    source_line: int = 0
    claim: str = ""  # nearest claim sentence (for snippet search)
    claimed_title: str | None = None
    claim_text: str | None = None
    citation_type: str = "doi"  # "doi" | "acl" | "openreview"


@dataclass
class FootnoteDef:
    """An TASK-0 ``[^label]:`` source definition line (D1/D11)."""

    label: str
    title: str  # markdown link title, or "" when bare-URL / none
    url: str  # first URL/DOI-link in the def, or "" when malformed
    raw: str  # the definition text after ``[^label]:``
    source_line: int = 0


@dataclass
class DocExtractions:
    path: Path
    citations: list[Citation] = field(default_factory=list)
    non_arxiv_citations: list[NonArxivCitation] = field(default_factory=list)
    urls: list[str] = field(default_factory=list)
    dois: list[str] = field(default_factory=list)
    unknown_venues: list = field(default_factory=list)  # list[UnknownVenueCitation]
    footnote_defs: list = field(default_factory=list)  # list[FootnoteDef]
    malformed_footnote_defs: list = field(default_factory=list)  # defs missing URL/DOI


def _normalize_arxiv_id(raw: str) -> str:
    """Strip version suffix: 2310.01798v2 → 2310.01798."""
    return re.sub(r"v\d+$", "", raw)


def _extract_claim_sentence(lines: list[str], line_idx: int) -> tuple[str, str]:
    """Return (claim_sentence, context_paragraph) around the citation line."""
    # Collect paragraph: up to 3 lines before and after, stopping at blank lines
    start = line_idx
    while start > 0 and lines[start - 1].strip():
        start -= 1
    end = line_idx
    while end < len(lines) - 1 and lines[end + 1].strip():
        end += 1
    paragraph = " ".join(lines[start : end + 1]).strip()

    # Best claim: the sentence on the citation line, or the full paragraph
    line_text = lines[line_idx].strip()
    # Split into sentences on . ! ? followed by space/end
    sentences = re.split(r"(?<=[.!?])\s+", line_text)
    claim = max(sentences, key=len) if sentences else line_text

    return claim, paragraph


def _normalize_doi(doi: str) -> str:
    """Strip trailing punctuation and lowercase the prefix portion."""
    doi = doi.strip().rstrip(".,;:)]}>")
    return doi


def extract(path: Path) -> DocExtractions:
    result = DocExtractions(path=path)
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()

    seen_ids: set[str] = set()
    seen_dois: set[str] = set()
    # Track lines containing arXiv hits so we don't double-count co-occurring DOIs
    arxiv_lines: set[int] = set()

    for i, line in enumerate(lines):
        # Collect all URLs for lychee
        result.urls.extend(_URL_RE.findall(line))

        # Collect DOIs
        dois = _DOI_RE.findall(line)
        result.dois.extend(dois)

        had_arxiv = False

        # arXiv IDs from URLs
        for raw_id in _ARXIV_URL_RE.findall(line):
            had_arxiv = True
            norm = _normalize_arxiv_id(raw_id)
            if norm not in seen_ids:
                seen_ids.add(norm)
                claim, context = _extract_claim_sentence(lines, i)
                doi = dois[0] if dois else ""
                result.citations.append(
                    Citation(
                        arxiv_id=norm,
                        raw_id=raw_id,
                        claim=claim,
                        context=context,
                        source_line=i + 1,
                        doi=doi,
                    )
                )

        # arXiv IDs from bare references (arXiv:NNNN.NNNNN)
        for raw_id in _ARXIV_REF_RE.findall(line):
            had_arxiv = True
            norm = _normalize_arxiv_id(raw_id)
            if norm not in seen_ids:
                seen_ids.add(norm)
                claim, context = _extract_claim_sentence(lines, i)
                doi = dois[0] if dois else ""
                result.citations.append(
                    Citation(
                        arxiv_id=norm,
                        raw_id=raw_id,
                        claim=claim,
                        context=context,
                        source_line=i + 1,
                        doi=doi,
                    )
                )

        if had_arxiv:
            arxiv_lines.add(i)

    # Non-arXiv citations: DOIs via doi.org URLs, doi: prefix, ACL URLs.
    # Skip any line that also contained an arXiv hit (AC: no double-counting).
    for i, line in enumerate(lines):
        if i in arxiv_lines:
            continue

        for match in _DOI_URL_RE.finditer(line):
            doi = _normalize_doi(match.group(1))
            if doi in seen_dois:
                continue
            seen_dois.add(doi)
            claim, _ = _extract_claim_sentence(lines, i)
            result.non_arxiv_citations.append(
                NonArxivCitation(
                    doi=doi,
                    raw=match.group(0),
                    context_line=line,
                    source_line=i + 1,
                    claim=claim,
                )
            )

        for match in _DOI_PREFIX_RE.finditer(line):
            doi = _normalize_doi(match.group(1))
            if doi in seen_dois:
                continue
            seen_dois.add(doi)
            claim, _ = _extract_claim_sentence(lines, i)
            result.non_arxiv_citations.append(
                NonArxivCitation(
                    doi=doi,
                    raw=match.group(0),
                    context_line=line,
                    source_line=i + 1,
                    claim=claim,
                )
            )

        for match in _ACL_URL_RE.finditer(line):
            acl_id = match.group(1).strip("/").rstrip(".")
            # Synthesize the ACL-assigned DOI: 10.18653/v1/{id}
            doi = f"10.18653/v1/{acl_id}"
            if doi in seen_dois:
                continue
            seen_dois.add(doi)
            claim, _ = _extract_claim_sentence(lines, i)
            result.non_arxiv_citations.append(
                NonArxivCitation(
                    doi=doi,
                    raw=match.group(0),
                    context_line=line,
                    source_line=i + 1,
                    claim=claim,
                    citation_type="acl",
                )
            )

        for match in _OPENREVIEW_RE.finditer(line):
            forum_id = match.group(1)
            # Use a synthetic ID that won't collide with DOIs
            synthetic_id = f"openreview:{forum_id}"
            if synthetic_id in seen_dois:
                continue
            seen_dois.add(synthetic_id)
            claim, _ = _extract_claim_sentence(lines, i)
            result.non_arxiv_citations.append(
                NonArxivCitation(
                    doi=forum_id,
                    raw=match.group(0),
                    context_line=line,
                    source_line=i + 1,
                    claim=claim,
                    citation_type="openreview",
                )
            )

    # TASK-0 D11: parse GFM footnote-definition lines into structured (label, title,
    # url). The existing per-path extraction above already runs on these lines (a def is
    # just a line), so arXiv/DOI/ACL/OpenReview/URL parsing is unchanged (parity). This
    # only ADDS the title+label structure and flags URL/DOI-less defs. Bullet `## Sources`
    # docs are unaffected (no `[^label]:` lines → no footnote_defs) — dual-format window.
    for i, line in enumerate(lines):
        m = _FOOTNOTE_DEF_RE.match(line)
        if not m:
            continue
        label, deftext = m.group(1), m.group(2)
        link = _MD_LINK_RE.search(deftext)
        if link:
            title, url = link.group(1), link.group(2)
        else:
            url_m = _URL_RE.search(deftext)
            url = url_m.group(0) if url_m else ""
            title = ""
        fn = FootnoteDef(label=label, title=title, url=url, raw=deftext, source_line=i + 1)
        result.footnote_defs.append(fn)
        if not url and not _DOI_RE.search(deftext):
            result.malformed_footnote_defs.append(fn)

    # Deduplicate URLs
    result.urls = list(dict.fromkeys(result.urls))
    result.dois = list(dict.fromkeys(result.dois))

    # Collect unknown academic venue URLs
    from .venues import UnknownVenueCitation, classify_url, looks_academic

    seen_citation_urls = {c.raw for c in result.non_arxiv_citations}
    for url in result.urls:
        if (
            classify_url(url) == "unknown"
            and looks_academic(url)
            and url not in seen_citation_urls
            and not any(u.url == url for u in result.unknown_venues)
        ):
            result.unknown_venues.append(UnknownVenueCitation(url=url, source_line=0))

    return result
