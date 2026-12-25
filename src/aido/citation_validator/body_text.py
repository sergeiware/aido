"""Body text extraction: arXiv HTML endpoint → pdfplumber fallback."""

import re
import tempfile
import time
from pathlib import Path

import arxiv
import pdfplumber
import requests
from bs4 import BeautifulSoup


def _fetch_arxiv_html(arxiv_id: str) -> str | None:
    """Fetch LaTeXML-rendered HTML from arxiv.org/html/{id}. Returns plain text or None."""
    url = f"https://arxiv.org/html/{arxiv_id}"
    try:
        resp = requests.get(url, timeout=15, headers={"User-Agent": "aido-citation-validator/1.0"})
        if resp.status_code == 200 and "text/html" in resp.headers.get("content-type", ""):
            soup = BeautifulSoup(resp.text, "html.parser")
            # Remove nav, header, footer noise
            for tag in soup.find_all(["nav", "header", "footer", "script", "style"]):
                tag.decompose()
            return soup.get_text(separator=" ", strip=True)
    except Exception:
        pass
    return None


def _fetch_pdf_text(arxiv_id: str) -> str | None:
    """Download PDF via arxiv lib and extract text with pdfplumber."""
    try:
        time.sleep(3)  # arXiv TOU: 1 req per 3s
        client = arxiv.Client()
        search = arxiv.Search(id_list=[arxiv_id])
        results = list(client.results(search))
        if not results:
            return None
        paper = results[0]
        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = paper.download_pdf(dirpath=tmpdir)
            with pdfplumber.open(pdf_path) as pdf:
                pages = []
                for page in pdf.pages:
                    text = page.extract_text(layout=True)
                    if text:
                        pages.append(text)
                return "\n".join(pages)
    except Exception:
        return None


def fetch_url_pdf_text(url: str) -> str | None:
    """Download a PDF from any URL and extract text with pdfplumber."""
    try:
        resp = requests.get(
            url,
            timeout=20,
            stream=True,
            headers={"User-Agent": "aido-citation-validator/1.0"},
            allow_redirects=True,
        )
        if resp.status_code != 200:
            return None
        content_type = resp.headers.get("content-type", "").lower()
        if "pdf" not in content_type and not url.lower().split("?")[0].endswith(".pdf"):
            return None
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            for chunk in resp.iter_content(chunk_size=8192):
                if chunk:
                    tmp.write(chunk)
            tmp_path = tmp.name
        try:
            with pdfplumber.open(tmp_path) as pdf:
                pages = []
                for page in pdf.pages:
                    text = page.extract_text(layout=True)
                    if text:
                        pages.append(text)
                return "\n".join(pages) if pages else None
        finally:
            Path(tmp_path).unlink(missing_ok=True)
    except Exception:
        return None


def find_claim_in_text(claim: str, text: str) -> tuple[bool, str]:
    """Search for a claim in a text string. Returns (found, best_snippet)."""
    query_terms = re.sub(r"[`*_\[\]]", "", claim).strip()[:200]
    anchors = re.findall(r"\d[\d.,%-]*\s*\w*", query_terms)
    anchors += re.findall(r'"([^"]{10,50})"', query_terms)
    for anchor in anchors:
        pattern = re.escape(anchor.strip())
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            start = max(0, match.start() - 150)
            end = min(len(text), match.end() + 150)
            snippet = text[start:end].replace("\n", " ").strip()
            return True, snippet
    claim_words = set(re.findall(r"\w{5,}", query_terms.lower()))
    if len(claim_words) >= 3:
        best_score = 0
        best_snippet = ""
        step = 200
        for i in range(0, max(1, len(text) - 300), step):
            window = text[i : i + 300]
            window_words = set(re.findall(r"\w{5,}", window.lower()))
            score = len(claim_words & window_words)
            if score > best_score:
                best_score = score
                best_snippet = window.replace("\n", " ").strip()
        if best_score >= 3:
            return True, best_snippet
    return False, ""


def search_claim(claim: str, arxiv_id: str) -> tuple[bool, str]:
    """
    Search for a claim in the paper body. Returns (found, best_snippet).
    Tries arXiv HTML first, falls back to PDF.
    """
    for get_text in [
        lambda: _fetch_arxiv_html(arxiv_id),
        lambda: _fetch_pdf_text(arxiv_id),
    ]:
        text = get_text()
        if text:
            found, snippet = find_claim_in_text(claim, text)
            if found:
                return True, snippet
    return False, ""
