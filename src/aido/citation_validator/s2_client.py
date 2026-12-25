"""Semantic Scholar SDK wrapper: paper existence and claim snippet search."""

import concurrent.futures
import os
import time
from dataclasses import dataclass

from semanticscholar import SemanticScholar


@dataclass
class PaperMeta:
    found: bool
    title: str = ""
    authors: list[str] = None
    year: int | None = None
    abstract: str = ""
    paper_id: str = ""
    has_open_access_pdf: bool = False

    def __post_init__(self):
        if self.authors is None:
            self.authors = []


@dataclass
class SnippetResult:
    found: bool
    snippets: list[str] = None
    blocked: bool = False  # TASK-0 T-5: True when S2 was rate-limited/403'd (not a genuine miss)

    def __post_init__(self):
        if self.snippets is None:
            self.snippets = []


_MAX_RETRIES = 3
_BASE_BACKOFF = 5.0  # seconds; doubles per retry, capped at 30s
# Hard wall-clock cap per SDK call. The semanticscholar SDK (v0.12) uses a
# tenacity decorator with stop_after_attempt(10) + wait_exponential(min=5,
# max=60) that fires regardless of retry=False, so a single 429-heavy call
# can hang for ~10 min. This cap bounds the damage to one citation lookup.
_CALL_TIMEOUT = 90  # seconds


class S2Client:
    def __init__(self):
        api_key = os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
        self._sch = SemanticScholar(api_key=api_key, retry=False)
        self._delay = 1.1  # seconds between calls; shared pool ~1 rps effective
        self._last_error: str | None = None  # T-5: last call error (for block detection)
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="s2_call"
        )

    def close(self) -> None:
        """Shut down the executor. Safe to call multiple times."""
        self._executor.shutdown(wait=False, cancel_futures=True)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _sleep(self):
        time.sleep(self._delay)

    def _call_with_timeout(self, fn):
        """Run fn() in a thread with a hard wall-clock cap.

        The semanticscholar SDK (v0.12) uses a tenacity retry decorator that
        fires up to 10 times with exponential backoff regardless of retry=False,
        so fn() can block for ~10 minutes on a sustained 429 storm. The
        ThreadPoolExecutor timeout gives us a hard cap without needing to patch
        the SDK internals.
        """
        self._last_error = None
        future = self._executor.submit(fn)
        try:
            return future.result(timeout=_CALL_TIMEOUT)
        except concurrent.futures.TimeoutError:
            self._last_error = "timeout"
            return None
        except Exception as exc:
            self._last_error = str(exc)
            return None

    def get_paper(self, arxiv_id: str) -> PaperMeta:
        return self._get_paper_by_id(f"ARXIV:{arxiv_id}")

    def get_paper_by_doi(self, doi: str) -> PaperMeta:
        """Look up a paper by DOI (works for standalone DOIs and ACL-assigned DOIs)."""
        return self._get_paper_by_id(f"DOI:{doi}")

    def _get_paper_by_id(self, qualified_id: str) -> PaperMeta:
        self._sleep()
        paper = self._call_with_timeout(
            lambda: self._sch.get_paper(
                qualified_id,
                fields=["title", "authors", "year", "abstract", "paperId", "openAccessPdf"],
            )
        )
        if paper is None:
            return PaperMeta(found=False)
        open_access = getattr(paper, "openAccessPdf", None) or getattr(
            paper, "open_access_pdf", None
        )
        has_oa = bool(
            open_access
            and (
                open_access.get("url")
                if isinstance(open_access, dict)
                else getattr(open_access, "url", None)
            )
        )
        return PaperMeta(
            found=True,
            title=paper.title or "",
            authors=[a.name for a in (paper.authors or [])],
            year=paper.year,
            abstract=paper.abstract or "",
            paper_id=getattr(paper, "paperId", "") or "",
            has_open_access_pdf=has_oa,
        )

    def search_snippet(self, claim: str, arxiv_id: str) -> SnippetResult:
        return self._search_snippet_by_paper_id(claim, f"ARXIV:{arxiv_id}")

    def search_snippet_by_paper_id(self, claim: str, paper_id: str) -> SnippetResult:
        """Snippet search using any S2-accepted paper ID (e.g. 'DOI:...', raw paperId)."""
        return self._search_snippet_by_paper_id(claim, paper_id)

    def _search_snippet_by_paper_id(self, claim: str, qualified_id: str) -> SnippetResult:
        self._sleep()
        results = self._call_with_timeout(
            lambda: self._sch.search_snippet(
                query=claim,
                paper_ids=[qualified_id],
            )
        )
        if results is None:
            # T-5: distinguish a rate-limit/403 block from a genuine miss so the
            # caller can fall through to CrossRef/body-text instead of silently
            # degrading entailment to UNVERIFIABLE.
            err = (getattr(self, "_last_error", None) or "").lower()
            blocked = (
                "403" in err
                or "429" in err
                or "forbidden" in err
                or "rate" in err
                or err == "timeout"
            )
            return SnippetResult(found=False, blocked=blocked)
        snippets = []
        for r in results:
            text = getattr(r, "text", None) or getattr(r, "snippet", None)
            if text:
                snippets.append(text)
        return SnippetResult(found=bool(snippets), snippets=snippets)
