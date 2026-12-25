"""Generate JSON and markdown validation reports. Unified CitationResult (D11=B)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path


@dataclass
class CitationResult:
    """Unified result for arXiv, DOI, ACL, OpenReview, and unknown citations."""

    citation_type: str  # "arxiv" | "doi" | "acl" | "openreview" | "unknown"
    id: str  # arxiv_id, doi, forum_id, url
    raw: str = ""
    claim: str = ""
    source_line: int = 0
    # Existence checks
    s2_found: bool = False
    s2_title: str = ""
    crossref_found: bool = False
    crossref_title: str = ""
    openalex_found: bool = False
    openalex_title: str = ""
    dblp_found: bool = False
    dblp_title: str = ""
    # Claim verification
    s2_snippet_found: bool = False
    body_text_found: bool = False
    best_snippet: str = ""
    body_text_source: str = ""  # which source found body text
    # NLI
    nli_label: str = ""  # ENTAILMENT / NEUTRAL / CONTRADICTION / ERROR / SKIPPED
    nli_score: float = 0.0
    # Verdict
    verdict: str = ""  # PASS | WARN | FAIL | EXISTENCE_ONLY | DEAD
    notes: list[str] = field(default_factory=list)


@dataclass
class DocReport:
    path: str
    run_at: str
    citations: list[CitationResult] = field(default_factory=list)
    dead_links: list[str] = field(default_factory=list)
    links_checked: int = 0
    lychee_error: str = ""
    unknown_venue_urls: list[str] = field(default_factory=list)

    @property
    def arxiv_citations(self) -> list[CitationResult]:
        return [c for c in self.citations if c.citation_type == "arxiv"]

    @property
    def non_arxiv_citations(self) -> list[CitationResult]:
        return [c for c in self.citations if c.citation_type != "arxiv"]

    @property
    def passes(self) -> int:
        return sum(1 for c in self.citations if c.verdict == "PASS")

    @property
    def warns(self) -> int:
        return sum(1 for c in self.citations if c.verdict == "WARN")

    @property
    def fails(self) -> int:
        return sum(1 for c in self.citations if c.verdict == "FAIL")

    @property
    def existence_only(self) -> int:
        return sum(1 for c in self.citations if c.verdict == "EXISTENCE_ONLY")

    @property
    def arxiv_passes(self) -> int:
        return sum(1 for c in self.arxiv_citations if c.verdict == "PASS")

    @property
    def arxiv_warns(self) -> int:
        return sum(1 for c in self.arxiv_citations if c.verdict == "WARN")

    @property
    def arxiv_fails(self) -> int:
        return sum(1 for c in self.arxiv_citations if c.verdict == "FAIL")

    @property
    def doi_passes(self) -> int:
        return sum(1 for c in self.non_arxiv_citations if c.verdict == "PASS")

    @property
    def doi_warns(self) -> int:
        return sum(1 for c in self.non_arxiv_citations if c.verdict == "WARN")

    @property
    def doi_fails(self) -> int:
        return sum(1 for c in self.non_arxiv_citations if c.verdict == "FAIL")

    @property
    def doi_existence_only(self) -> int:
        return sum(1 for c in self.non_arxiv_citations if c.verdict == "EXISTENCE_ONLY")


def compute_verdict(r: CitationResult) -> None:
    """Set r.verdict and r.notes in-place."""
    notes = []

    paper_found = r.s2_found or r.crossref_found or r.openalex_found or r.dblp_found
    if not paper_found:
        r.verdict = "FAIL"
        notes.append("Paper not found in S2, CrossRef, OpenAlex, or DBLP — ID may be fabricated")
        r.notes = notes
        return

    if not r.s2_found:
        sources = []
        if r.crossref_found:
            sources.append("CrossRef")
        if r.openalex_found:
            sources.append("OpenAlex")
        if r.dblp_found:
            sources.append("DBLP")
        if sources:
            notes.append(f"S2 miss — found via {', '.join(sources)}")

    claim_found = r.s2_snippet_found or r.body_text_found
    # TASK-0: LLM-Haiku abstract check counts as a verification path (no body text needed)
    llm_haiku = r.nli_label.startswith("LLM-HAIKU")

    if not claim_found and not llm_haiku:
        if r.citation_type == "arxiv":
            fallback_sources = [
                s
                for s, found in [
                    ("CrossRef", r.crossref_found),
                    ("OpenAlex", r.openalex_found),
                    ("DBLP", r.dblp_found),
                ]
                if found
            ]
            if not r.s2_found and fallback_sources:
                # S2 unavailable (likely rate-limited) — paper confirmed via fallback sources
                # but body text claim-matching failed (often paraphrased claims).
                # Downgrade FAIL → WARN: inconclusive, not evidence of fabrication.
                notes.append(
                    f"S2 unavailable — paper confirmed via {', '.join(fallback_sources)}; "
                    "claim could not be independently verified (S2 snippets blocked, "
                    "body text literal match failed — claim may be paraphrased)"
                )
                r.verdict = "WARN"
            else:
                # S2 found the paper (or nothing found) but claim still absent — suspicious
                notes.append(
                    "Claim not found in paper body (S2 snippets + body text fallback both miss)"
                )
                r.verdict = "FAIL"
        else:
            # Non-arXiv papers may be paywalled — existence confirmed but claim unverifiable
            notes.append("Claim unverifiable — open access body text not available")
            r.verdict = "EXISTENCE_ONLY"
        r.notes = notes
        return

    # Snippet found (claim_found) or LLM-Haiku abstract check used
    if llm_haiku:
        verdict_word = r.nli_label[len("LLM-HAIKU (") : -1]
        if verdict_word == "SUPPORTED":
            notes.append(f"NLI: {r.nli_label} — abstract supports claim (no body text available)")
            r.verdict = "WARN" if notes[:-1] else "PASS"
        elif verdict_word == "PLAUSIBLE":
            notes.append(f"NLI: {r.nli_label} — abstract consistent with claim (no body text)")
            r.verdict = "WARN"
        elif verdict_word == "CONTRADICTED":
            notes.append(f"NLI: {r.nli_label} — abstract contradicts claim")
            r.verdict = "WARN"
        else:  # UNVERIFIABLE
            notes.append(f"NLI: {r.nli_label} — abstract insufficient to verify claim")
            r.verdict = "EXISTENCE_ONLY"
    elif r.nli_label == "CONTRADICTION":
        notes.append(f"NLI: CONTRADICTION (score={r.nli_score}) — claim may misrepresent the paper")
        r.verdict = "WARN"
    elif r.nli_label == "NEUTRAL" and claim_found:
        notes.append(f"NLI: NEUTRAL (score={r.nli_score}) — snippet retrieved but entailment weak")
        r.verdict = "WARN"
    elif notes:
        r.verdict = "WARN"
    else:
        r.verdict = "PASS"

    r.notes = notes


def write_json(report: DocReport, out_path: Path) -> None:
    out_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")


def write_markdown(reports: list[DocReport], out_path: Path) -> None:
    lines = [
        "# Research Doc Validation Report",
        f"\n_Run: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}_\n",
    ]

    total_pass = sum(r.passes for r in reports)
    total_warn = sum(r.warns for r in reports)
    total_fail = sum(r.fails for r in reports)
    total_dead = sum(len(r.dead_links) for r in reports)
    total_links = sum(r.links_checked for r in reports)
    link_errors = sorted({r.lychee_error for r in reports if r.lychee_error})
    doi_pass = sum(r.doi_passes for r in reports)
    doi_warn = sum(r.doi_warns for r in reports)
    doi_fail = sum(r.doi_fails for r in reports)
    doi_exist = sum(r.doi_existence_only for r in reports)

    lines += [
        "## Summary\n",
        "| Docs | Citations | PASS | WARN | FAIL | Links Checked | Dead Links |",
        "|------|-----------|------|------|------|---------------|------------|",
        f"| {len(reports)} | {total_pass + total_warn + total_fail} | {total_pass} | {total_warn} | {total_fail} | {total_links} | {total_dead} |",
        "",
    ]
    if link_errors:
        lines += [f"**Dead link check FAILED: {'; '.join(link_errors)}.** No link was checked.", ""]

    if doi_pass + doi_warn + doi_fail + doi_exist > 0:
        total_doi = doi_pass + doi_warn + doi_fail + doi_exist
        lines += [
            f"_{total_doi} DOI citations: {doi_pass} PASS, {doi_exist} EXISTENCE_ONLY, {doi_warn} WARN, {doi_fail} FAIL_",
            "",
        ]

    for report in reports:
        lines.append(f"\n## `{report.path}`\n")

        if report.dead_links:
            lines.append("### Dead Links\n")
            for url in report.dead_links:
                lines.append(f"- {url}")
            lines.append("")

        if report.unknown_venue_urls:
            lines.append("### Unknown Academic Venues\n")
            for url in report.unknown_venue_urls:
                lines.append(f"- {url}")
            lines.append("")

        arxiv = report.arxiv_citations
        if arxiv:
            lines.append("### Citations\n")
            lines.append("| arXiv ID | Line | Verdict | Notes |")
            lines.append("|----------|------|---------|-------|")
            for c in arxiv:
                verdict_icon = {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌"}.get(c.verdict, "?")
                notes = "; ".join(c.notes) if c.notes else "—"
                lines.append(
                    f"| `{c.id}` | {c.source_line} | {verdict_icon} {c.verdict} | {notes} |"
                )
            lines.append("")

            for c in arxiv:
                if c.verdict != "PASS":
                    lines.append(f"<details><summary><code>{c.id}</code> — {c.verdict}</summary>\n")
                    lines.append(f"**Claim:** {c.claim}\n")
                    if c.s2_title:
                        lines.append(f"**S2 title:** {c.s2_title}")
                    if c.best_snippet:
                        lines.append(f"**Best snippet:** _{c.best_snippet[:300]}..._")
                    if c.nli_label:
                        lines.append(f"**NLI:** {c.nli_label} ({c.nli_score})")
                    lines.append("\n</details>\n")

        non_arxiv = report.non_arxiv_citations
        if non_arxiv:
            lines.append("### Non-arXiv Citations\n")
            lines.append("| DOI | Line | Verdict | Notes |")
            lines.append("|-----|------|---------|-------|")
            for c in non_arxiv:
                badge = {
                    "PASS": "✅ PASS",
                    "WARN": "⚠️ WARN",
                    "FAIL": "❌ FAIL",
                    "EXISTENCE_ONLY": "🔎 EXISTENCE_ONLY",
                }.get(c.verdict, f"? {c.verdict}")
                note = "; ".join(c.notes) if c.notes else "—"
                lines.append(f"| `{c.id}` | {c.source_line} | {badge} | {note} |")
            lines.append("")

            for c in non_arxiv:
                if c.verdict != "PASS":
                    lines.append(f"<details><summary><code>{c.id}</code> — {c.verdict}</summary>\n")
                    lines.append(f"**Claim:** {c.claim}\n")
                    if c.s2_title:
                        lines.append(f"**S2 title:** {c.s2_title}")
                    if c.crossref_title:
                        lines.append(f"**CrossRef title:** {c.crossref_title}")
                    if c.best_snippet:
                        lines.append(f"**Best snippet:** _{c.best_snippet[:300]}..._")
                    if c.nli_label:
                        lines.append(f"**NLI:** {c.nli_label} ({c.nli_score})")
                    lines.append("\n</details>\n")

    out_path.write_text("\n".join(lines), encoding="utf-8")
