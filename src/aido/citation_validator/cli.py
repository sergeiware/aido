#!/usr/bin/env python3
"""
Research doc citation validator.

Usage:
    python -m aido.citation_validator.cli [--path docs/research/] [--fix]

Steps:
    1. lychee     — dead URL check across all markdown
    2. S2         — paper existence + title/author metadata
    3. CrossRef   — parallel metadata cross-check (DOI-backed papers)
    4. OpenAlex   — tertiary metadata fallback if S2 miss
    5. DBLP       — quaternary existence fallback (CS papers)
    6. S2 snippet — claim appears in paper body (full-text index)
    7. Unpaywall  — open-access PDF discovery
    8. CORE       — open-access PDF discovery
    9. arXiv HTML → pdfplumber — body text fallback chain
    10. NLI       — roberta-large-mnli entailment on best retrieved snippet
"""

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from aido.citation_validator import (
    body_text,
    core_client,
    crossref_client,
    dblp_client,
    doi_validator,
    extractor,
    nli,
    openalex_client,
    reporter,
    s2_client,
    unpaywall_client,
)
from aido.citation_validator.reporter import CitationResult, DocReport, compute_verdict
from aido.citation_validator.validator_config import ValidatorConfig

log = logging.getLogger("citation_validator")


def _atomic_write(path: Path, content: str) -> None:
    """Write content atomically with .bak backup of previous version."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    if path.exists():
        bak = path.with_suffix(path.suffix + ".bak")
        os.replace(str(path), str(bak))
    os.replace(str(tmp), str(path))


LYCHEE_TIMEOUT_SECONDS = 600
LYCHEE_CHECKED_MAPS = ("success_map", "redirect_map", "error_map", "timeout_map")
LYCHEE_DEAD_MAPS = ("error_map", "timeout_map")


@dataclass
class LinkCheck:
    dead: dict[str, list[str]] = field(default_factory=dict)
    checked: dict[str, int] = field(default_factory=dict)
    error: str = ""


def run_lychee(paths: list[Path]) -> LinkCheck:
    """Run lychee on all docs and return the dead and checked links per file, or why it could not run."""
    cmd = [
        "lychee",
        "--no-progress",
        "--verbose",
        "--max-retries",
        "3",
        "--retry-wait-time",
        "2",
        "--format",
        "json",
        "--",
    ] + [str(p) for p in paths]
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=LYCHEE_TIMEOUT_SECONDS, check=False
        )
    except FileNotFoundError:
        return LinkCheck(error="lychee not found on PATH")
    except subprocess.TimeoutExpired:
        return LinkCheck(error=f"lychee timed out after {LYCHEE_TIMEOUT_SECONDS} s")
    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError:
        return LinkCheck(error=f"lychee printed no JSON report (exit {result.returncode})")
    check = LinkCheck()
    for key in LYCHEE_CHECKED_MAPS:
        for file_path, rows in data.get(key, {}).items():
            check.checked[file_path] = check.checked.get(file_path, 0) + len(rows)
            if key in LYCHEE_DEAD_MAPS:
                check.dead.setdefault(file_path, []).extend(r["url"] for r in rows)
    return check


def validate_doc(
    path: Path, s2: s2_client.S2Client, config: ValidatorConfig, no_llm: bool = False
) -> DocReport:
    log.info(f"\n{'=' * 60}")
    log.info(f"Validating: {path}")
    log.info(f"{'=' * 60}")

    report = DocReport(
        path=str(path),
        run_at=datetime.now(UTC).isoformat(),
    )

    extractions = extractor.extract(path)
    log.info(
        f"  Found {len(extractions.citations)} arXiv citations, "
        f"{len(extractions.non_arxiv_citations)} DOI/ACL citations, "
        f"{len(extractions.urls)} URLs"
    )

    for citation in extractions.citations:
        log.info(f"\n  [{citation.arxiv_id}] line {citation.source_line}")
        result = CitationResult(
            citation_type="arxiv",
            id=citation.arxiv_id,
            raw=f"arXiv:{citation.arxiv_id}",
            claim=citation.claim,
            source_line=citation.source_line,
        )

        # Existence: S2
        s2_meta = None
        if config.existence.semantic_scholar:
            log.info("    S2 lookup...")
            s2_meta = s2.get_paper(citation.arxiv_id)
            result.s2_found = s2_meta.found
            result.s2_title = s2_meta.title
            log.info(f"      {'found: ' + s2_meta.title[:60] if s2_meta.found else 'NOT FOUND'}")

        # Existence: CrossRef
        if config.existence.crossref:
            if citation.doi:
                log.info("    CrossRef DOI lookup...")
                cr_meta = crossref_client.get_by_doi(citation.doi)
            else:
                log.info("    CrossRef title search...")
                cr_meta = crossref_client.search(citation.claim[:80])
            result.crossref_found = cr_meta.found
            result.crossref_title = cr_meta.title
            log.info(f"      {'found: ' + cr_meta.title[:60] if cr_meta.found else 'not found'}")

        # Existence: OpenAlex fallback (only if S2 miss)
        if config.existence.openalex and not result.s2_found:
            log.info("    OpenAlex fallback...")
            oa_meta = openalex_client.get_by_arxiv_id(citation.arxiv_id)
            if not oa_meta.found:
                oa_meta = openalex_client.search(citation.claim[:80])
            result.openalex_found = oa_meta.found
            result.openalex_title = oa_meta.title
            log.info(f"      {'found: ' + oa_meta.title[:60] if oa_meta.found else 'not found'}")

        # Existence: DBLP fallback
        paper_found_so_far = result.s2_found or result.crossref_found or result.openalex_found
        if config.existence.dblp and not paper_found_so_far and citation.claim:
            log.info("    DBLP fallback...")
            dblp_meta = dblp_client.search(citation.claim[:100])
            result.dblp_found = dblp_meta.found
            result.dblp_title = dblp_meta.title
            log.info(
                f"      {'found: ' + dblp_meta.title[:60] if dblp_meta.found else 'not found'}"
            )

        paper_found = (
            result.s2_found or result.crossref_found or result.openalex_found or result.dblp_found
        )
        if not paper_found:
            log.info("    → Paper not found anywhere — skipping body text + NLI")
            compute_verdict(result)
            report.citations.append(result)
            continue

        # Body text: S2 snippet
        snippet_hit = False
        if config.body_text.s2_snippet:
            log.info("    S2 snippet search...")
            snippet_result = s2.search_snippet(citation.claim, citation.arxiv_id)
            result.s2_snippet_found = snippet_result.found
            if snippet_result.found:
                result.best_snippet = snippet_result.snippets[0]
                result.body_text_source = "s2_snippet"
                snippet_hit = True
                log.info(f"      found ({len(snippet_result.snippets)} snippets)")
            elif getattr(snippet_result, "blocked", False):
                # T-5: S2 was rate-limited/403'd — NOT a genuine miss. Fall through
                # to the CrossRef/Unpaywall/CORE/arXiv body-text path below so
                # entailment is not silently degraded.
                log.warning(
                    "s2_snippet_blocked: S2 rate-limited/403 — falling back to "
                    "CrossRef/body-text (entailment not degraded by the block)"
                )
            else:
                log.info("      miss")

        # Body text: Unpaywall (for arXiv too — via canonical arXiv DOI)
        if not snippet_hit and config.body_text.unpaywall and citation.claim:
            arxiv_doi = f"10.48550/arXiv.{citation.arxiv_id}"
            log.info("    Unpaywall lookup...")
            upw = unpaywall_client.get_oa_pdf_url(arxiv_doi)
            if upw.found and upw.pdf_url:
                text = body_text.fetch_url_pdf_text(upw.pdf_url)
                if text:
                    found, snippet = body_text.find_claim_in_text(citation.claim, text)
                    if found:
                        result.body_text_found = True
                        result.best_snippet = snippet
                        result.body_text_source = "unpaywall"
                        snippet_hit = True
                        log.info("      found")

        # Body text: CORE
        if not snippet_hit and config.body_text.core and citation.claim:
            arxiv_doi = f"10.48550/arXiv.{citation.arxiv_id}"
            log.info("    CORE lookup...")
            core_res = core_client.get_by_doi(arxiv_doi)
            if core_res.found and core_res.download_url:
                text = body_text.fetch_url_pdf_text(core_res.download_url)
                if text:
                    found, snippet = body_text.find_claim_in_text(citation.claim, text)
                    if found:
                        result.body_text_found = True
                        result.best_snippet = snippet
                        result.body_text_source = "core"
                        snippet_hit = True
                        log.info("      found")

        # Body text: arXiv HTML + PDF fallback
        if not snippet_hit and (config.body_text.arxiv_html or config.body_text.arxiv_pdf):
            log.info("    Body text fallback (HTML→PDF)...")
            found, snippet = body_text.search_claim(citation.claim, citation.arxiv_id)
            result.body_text_found = found
            if found:
                result.best_snippet = snippet
                result.body_text_source = "arxiv"
                snippet_hit = True
                log.info("      found")
            else:
                log.info("      miss")

        # NLI entailment
        if result.best_snippet and config.nli.enabled:
            log.info("    NLI entailment...")
            nli_result = nli.classify(
                premise=result.best_snippet,
                hypothesis=citation.claim,
            )
            result.nli_label = nli_result.label
            result.nli_score = nli_result.score
            log.info(f"      {nli_result.label} ({nli_result.score})")
        elif not result.best_snippet:
            # TASK-0: LLM fallback when no snippet retrievable
            abstract = (s2_meta.abstract if s2_meta else "") or ""
            if citation.claim and abstract and config.nli.llm_fallback and not no_llm:
                log.info("    NLI: no snippet — LLM Haiku fallback...")
                nli_result = nli.haiku_classify(citation.claim, abstract)
                result.nli_label = nli_result.label
                log.info(f"      {nli_result.label}")
            else:
                result.nli_label = "SKIPPED"
                # T-5: make entailment degradation explicit rather than a silent
                # SKIPPED, so a reader can tell "genuinely unverifiable" apart from
                # "no snippet/abstract retrievable this run (S2 blocked, no fallback)".
                log.warning(
                    "s2_entailment_degraded: no snippet or abstract retrievable for "
                    f'claim "{citation.claim[:80]}" — verdict is UNVERIFIABLE due to '
                    "retrieval failure, not lack of support"
                )

        compute_verdict(result)
        verdict_icon = {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌"}.get(result.verdict, "?")
        log.info(
            f"    → {verdict_icon} {result.verdict}"
            + (f": {result.notes[0]}" if result.notes else "")
        )
        report.citations.append(result)

    for non_arxiv in extractions.non_arxiv_citations:
        log.info(
            f"\n  [{non_arxiv.citation_type.upper()}:{non_arxiv.doi}] line {non_arxiv.source_line}"
        )
        log.info("    Expanded pipeline...")
        doi_result = doi_validator.validate_doi(
            non_arxiv,
            s2,
            crossref_client,
            nli_module=nli,
            config=config,
        )
        verdict_icon = {
            "PASS": "✅",
            "WARN": "⚠️",
            "FAIL": "❌",
            "EXISTENCE_ONLY": "🔎",
        }.get(doi_result.verdict, "?")
        notes_str = "; ".join(doi_result.notes) if doi_result.notes else ""
        log.info(
            f"      {verdict_icon} {doi_result.verdict}" + (f": {notes_str}" if notes_str else "")
        )
        report.citations.append(doi_result)

    report.unknown_venue_urls = [u.url for u in extractions.unknown_venues]
    return report


def _run_slug(run_id: str | None, run_at: str) -> str:
    """Derive a filesystem-safe slug for a validator run.

    Preference: Airflow run_id (or caller-supplied ID) → timestamp fallback.
    Colons and plus-signs in ISO timestamps get normalized so the slug is
    safe across macOS, Linux, and common Windows filesystems.
    """
    raw = run_id or f"manual_{run_at}"
    # `:` is unsafe on Windows; `+` is awkward in URLs; `/` and `\` never allowed.
    for bad, good in ((":", "-"), ("+", "_"), ("/", "-"), ("\\", "-"), (" ", "_")):
        raw = raw.replace(bad, good)
    return raw


def _write_reports(
    reports: list,
    out_dir: Path,
    project: str | None = None,
    run_id: str | None = None,
) -> tuple[Path, Path]:
    """Write validation-report_{run_slug}.{md,json} to `out_dir/citation-validation/`.

    Each run writes a separate report pair. The JSON records the timestamp,
    project, run ID, and output directory.
    """
    from dataclasses import asdict

    reports_dir = out_dir / "citation-validation"
    reports_dir.mkdir(parents=True, exist_ok=True)

    run_at = datetime.now(UTC).isoformat()
    slug = _run_slug(run_id, run_at)
    json_out = reports_dir / f"validation-report_{slug}.json"
    md_out = reports_dir / f"validation-report_{slug}.md"

    combined = {
        "run_at": run_at,
        "project": project,
        "run_id": run_id,
        "run_slug": slug,
        "out_dir": reports_dir.as_posix(),  # POSIX slashes — stable across platforms
        "docs": [asdict(r) for r in reports],
    }
    _atomic_write(json_out, json.dumps(combined, indent=2))

    # Render markdown to a tmp buffer, then atomic-write
    tmp_md = md_out.with_suffix(md_out.suffix + ".render")
    reporter.write_markdown(reports, tmp_md)
    md_content = tmp_md.read_text(encoding="utf-8")
    tmp_md.unlink(missing_ok=True)
    _atomic_write(md_out, md_content)

    return json_out, md_out


def _resolve_repo_root(target: Path) -> Path | None:
    """Return the git repo root that contains `target`, or None if not a git repo.

    Resolves from the target path (not the script's cwd) so the validator can be
    invoked from any working directory without misidentifying the repo.
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=target if target.is_dir() else target.parent,
            capture_output=True,
            text=True,
            check=True,
        )
        return Path(result.stdout.strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _git_checkpoint(md_out: Path, doc_num: int, total: int) -> None:
    """Commit and push the validation report as a checkpoint.

    Resolves the repo root from `md_out` so this works regardless of the
    script's cwd (e.g. when invoked by Airflow from $HOME).
    """
    repo_root = _resolve_repo_root(md_out.parent)
    if repo_root is None:
        log.info(f"  [checkpoint] {md_out.parent} is not a git repo — skipping")
        return
    try:
        rel = md_out.relative_to(repo_root)
        subprocess.run(
            ["git", "add", "--", str(rel)], cwd=repo_root, check=True, capture_output=True
        )
        msg = f"chore: citation validation checkpoint ({doc_num}/{total} docs)"
        result = subprocess.run(
            ["git", "commit", "-m", msg, "--", str(rel)],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0:
            branch_proc = subprocess.run(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=False,
            )
            current_branch = branch_proc.stdout.strip()
            if current_branch != "main":
                log.warning(
                    f"  [checkpoint] committed locally on {current_branch}; refusing push to main from non-main branch"
                )
                return
            push_res = subprocess.run(
                ["git", "push", "origin", "HEAD:main"],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=False,
            )
            if push_res.returncode == 0:
                log.info(f"  [checkpoint] committed + pushed ({doc_num}/{total} docs)")
            else:
                log.warning(
                    f"  [checkpoint] committed locally; push failed: {push_res.stderr.strip()[:200]}"
                )
        # returncode 1 with "nothing to commit" is fine — no new results
    except Exception as e:
        log.info(f"  [checkpoint] git error (non-fatal): {e}")


def main():
    parser = argparse.ArgumentParser(description="Validate research doc citations")
    parser.add_argument("--path", default="docs/research/", help="File or directory to validate")
    parser.add_argument(
        "--file-list", help="File containing one path per line to validate (resume mode)"
    )
    parser.add_argument(
        "--fix", action="store_true", help="Annotate docs inline (dry-run by default)"
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=0,
        help="Commit + push validation report every N docs (default: 0, disabled)",
    )
    parser.add_argument("--config", default=None, help="Path to validator config TOML")
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Disable LLM (Haiku) fallback for citations with no retrievable snippet",
    )
    parser.add_argument(
        "--project",
        default=None,
        help="Project name for report metadata + log filename (inferred from --path if omitted)",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Airflow run_id (or any caller-supplied identifier) embedded in report metadata",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Override output directory for validation reports (default: same dir as --path)",
    )
    args = parser.parse_args()

    # Infer project name from path (e.g. /.../<project>/docs/research → <project>)
    target_path = Path(args.path).resolve()
    if args.project:
        project = args.project
    else:
        # Walk up until we find a directory that isn't named "research" / "docs"
        # — the first named ancestor is the project.
        for ancestor in (target_path, *target_path.parents):
            if ancestor.name and ancestor.name not in {"research", "docs"}:
                project = ancestor.name
                break
        else:
            project = "unknown"

    # Logging setup — tag the filename with the project so parallel runs don't collide
    log_dir = Path.home() / ".aido" / "logs" / "citation-validation"
    log_dir.mkdir(parents=True, exist_ok=True)
    # Local time in the log filename is deliberate — the operator correlates these
    # with when they ran the command. `.astimezone()` states that (DTZ005).
    log_stamp = datetime.now(UTC).astimezone().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"{log_stamp}_{project}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
    )

    config = ValidatorConfig.load(args.config)
    log.info(f"[config] {config.summary()}")
    log.info(f"[log] {log_file}")

    if args.file_list:
        # Was a bare `open(...)` in a comprehension — the handle was left to the
        # GC, which on a non-refcounting interpreter can hold the fd open for the
        # whole run (SIM115).
        docs = [
            Path(line.strip())
            for line in Path(args.file_list).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        target = Path(args.path)
        if target.is_dir():
            docs = sorted(target.glob("*.md"))
        else:
            docs = [target]

    if not docs:
        log.info(f"No markdown files found at {args.path}")
        sys.exit(1)

    log.info(f"Validating {len(docs)} document(s)...\n")

    # Step 1: lychee dead link check across all docs
    if config.dead_links.lychee:
        log.info("Running lychee dead link check...")
        link_check = run_lychee(docs)
        if link_check.error:
            log.info(f"  [FAIL] dead link check did not run: {link_check.error}")
    else:
        link_check = LinkCheck(error="disabled in config")

    s2 = s2_client.S2Client()
    reports = []

    # Reports land next to the source docs, per project. Previously this was
    # hardcoded to Path("docs/research") which resolved relative to the caller's
    # cwd — so Airflow (which runs from $HOME) wrote every project's report to
    # the same `$HOME/docs/research/` path, overwriting each other.
    out_dir = (
        Path(args.out_dir).resolve()
        if args.out_dir
        else (target_path if target_path.is_dir() else target_path.parent)
    )
    _, md_out = _write_reports(
        [], out_dir, project=project, run_id=args.run_id
    )  # initialise empty report file

    for i, doc_path in enumerate(docs, start=1):
        if not doc_path.exists():
            log.info(f"\n[SKIP] {doc_path} — file not found (broken symlink?)")
            continue
        t0 = time.perf_counter()
        report = validate_doc(doc_path, s2, config, no_llm=args.no_llm)
        elapsed = time.perf_counter() - t0
        report.dead_links = link_check.dead.get(str(doc_path), [])
        report.links_checked = link_check.checked.get(str(doc_path), 0)
        report.lychee_error = link_check.error
        reports.append(report)
        log.info(
            f"  [{doc_path.name}] → {report.passes}P {report.warns}W "
            f"{report.fails}F {report.existence_only}EO ({elapsed:.1f}s)"
        )

        # Write cumulative report after every doc
        _, md_out = _write_reports(reports, out_dir, project=project, run_id=args.run_id)

        # Periodic git checkpoint
        if args.checkpoint_every > 0 and i % args.checkpoint_every == 0:
            _git_checkpoint(md_out, i, len(docs))

    # Final write + checkpoint
    json_out, md_out = _write_reports(reports, out_dir, project=project, run_id=args.run_id)
    if args.checkpoint_every > 0:
        _git_checkpoint(md_out, len(docs), len(docs))

    log.info(f"\n{'=' * 60}")
    log.info("Reports written:")
    log.info(f"  {md_out}  (human-readable)")
    log.info(f"  {json_out}  (machine-readable, gitignored)")

    total_fail = sum(r.fails for r in reports)
    total_warn = sum(r.warns for r in reports)
    total_pass = sum(r.passes for r in reports)
    total_dead = sum(len(r.dead_links) for r in reports)
    log.info(
        f"\nResults: ✅ {total_pass} PASS  ⚠️ {total_warn} WARN  ❌ {total_fail} FAIL  🔗 {total_dead} dead links"
    )

    doi_total_pass = sum(r.doi_passes for r in reports)
    doi_total_warn = sum(r.doi_warns for r in reports)
    doi_total_fail = sum(r.doi_fails for r in reports)
    doi_total_exist = sum(r.doi_existence_only for r in reports)
    if doi_total_pass + doi_total_warn + doi_total_fail + doi_total_exist > 0:
        log.info(
            f"DOI:     ✅ {doi_total_pass} PASS  🔎 {doi_total_exist} EXISTENCE_ONLY  "
            f"⚠️ {doi_total_warn} WARN  ❌ {doi_total_fail} FAIL"
        )

    if total_fail > 0 or doi_total_fail > 0 or (config.dead_links.lychee and link_check.error):
        sys.exit(1)


if __name__ == "__main__":
    main()
