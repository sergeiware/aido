"""Citation-enforcement gate + bounded self-healing loop (TASK-0 T-7/T-8).

The gate runs after ``verify_and_remediate`` and before ``commit_report``. It is
pure-Python and does **not** trust the synthesis prompt (T-4): it deterministically
re-checks every ``[VERIFIABLE]`` claim's URL is (a) present, (b) in the
provenance ledger, and (c) validated-live (T-3). On violations it does not
dead-stop — it **redirects** (conditional graph edge):

    no violations                          → commit_report
    violations & attempts < MAX            → resolve_citations (targeted repair) → gate
    violations & attempts ≥ MAX            → classify_and_tag (T-8) → commit_report

Repair is **surgical and deterministic** — fetch + validate the specific URLs,
or backfill a now-in-provenance URL onto its footnote — never a full re-synthesis
(avoids the D17 content-loss class). ``classify_and_tag`` is the terminal exit:
it diagnoses *why* a URL is unfetchable (transient/dead/paywalled/hallucinated)
and applies the correct tag + keep-or-downgrade, recording it in the doc body and
the logs.

The body the gate inspects and the repair nodes mutate is ``merged_report`` /
``claude_findings`` in state (what ``commit_report_node`` writes to the body
region), so repairs land in the committed doc.
"""

from __future__ import annotations

import re
from typing import Literal
from urllib.parse import urlparse

import structlog
from langgraph.types import Command

from aido.research.citation_classify import (
    CLASS_BARE_OR_PLACEHOLDER,
    TAG_BARE_OR_PLACEHOLDER,
    classify_cited_unfetched,
    classify_url,
)
from aido.research.provenance import VERDICT_PLAUSIBLE, VERDICT_SUPPORTED, normalize_claim
from aido.research.provenance_validate_url import validate_url_live
from aido.research.tier_tags import VERIFIABLE
from aido.research_config import ResearchConfig
from aido.state import ResearchState

log = structlog.get_logger("aido.nodes.citation_enforcement")

# Named, config-tunable bound (config-over-code). Two loop passes, each with the
# per-violation belt-and-suspenders fetch/validate; a URL surviving both is
# dead/paywalled/hallucinated → classify_and_tag. Higher caps add latency with
# ~0 recovery yield (TASK-0 spec, loop-defaults review 2026-06-05).
CITATION_REPAIR_MAX_ATTEMPTS = 2

_URL_RE = re.compile(r"https?://[^\s)\]>\"']+")
_FOOTNOTE_DEF_RE = re.compile(
    r"^\[\^([^\]]+)\]:[ \t]*(.*(?:\n(?![ \t]*$)(?!\[\^[^\]]+\]:)(?!#)(?!<!--\s*/?doc:region).*)*)",
    re.MULTILINE,
)
_FOOTNOTE_REF_RE = re.compile(r"\[\^([^\]]+)\]")

# Opening/closing fence: 3+ backticks or tildes, optionally indented. An opener may
# carry an info string (```text); a closer is the fence run + optional whitespace only.
_FENCE_OPEN_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_FENCE_CLOSE_RE = re.compile(r"^\s*(`{3,}|~{3,})\s*$")
_INLINE_CODE_SPAN_RE = re.compile(r"(`+)(?!`)([^\n]*?)(?<!`)\1(?!`)")
_META_VERIFIABLE_MENTION_RE = re.compile(
    r"""(?:["']\[VERIFIABLE\]["']|\[VERIFIABLE\][ \t]+(?:claims?|tags?|tiers?|markers?|citations?|labels?|entries|entry|lines?|items?|rows?|badges?|assertions?|statements?)\b)""",
    re.IGNORECASE,
)


def strip_verifiable_methodology_mentions(line: str) -> str:
    """Remove prose mentions of the literal ``[VERIFIABLE]`` tag as a methodology concept."""
    if VERIFIABLE not in line:
        return line
    return _META_VERIFIABLE_MENTION_RE.sub("", line)


def strip_inline_code_spans(text: str) -> str:
    """Replace inline Markdown code spans (`` `...` ``, `` ``...`` ``) with spaces.

    Preserves line count and offsets so inline mentions of tier tags or footnote
    markers (e.g. `` `[VERIFIABLE]` ``, `` `[^1]` ``) are not mistaken for live
    claims or footnote references.
    """
    if "`" not in text:
        return text
    return _INLINE_CODE_SPAN_RE.sub(lambda m: " " * len(m.group(0)), text)


def strip_fenced_code_blocks(text: str) -> str:
    """Blank out fenced code-block lines (``` / ~~~), preserving line count.

    Every fenced line (the opening fence, its content, and the closing fence) becomes
    an empty line; all non-fenced lines pass through byte-for-byte. The blank-not-delete
    approach keeps line indices stable so line-based citation scanners are unaffected.

    Shared by :func:`check_citations` and :func:`check_doc_citation_integrity` (the CLI
    linter and the in-graph gate both route through these) so neither lints illustrative
    tier tags / footnote examples inside a fence — e.g. the canonical
    ``<grounding_instructions>`` anchor — and the two paths stay fence-aware in lockstep.
    """
    if "```" not in text and "~~~" not in text:
        return text
    out: list[str] = []
    fence: str | None = None  # the fence character ('`' or '~') when inside a block
    fence_len = 0
    for line in text.splitlines():
        if fence is None:
            m = _FENCE_OPEN_RE.match(line)
            if m:
                fence = m.group(1)[0]
                fence_len = len(m.group(1))
                out.append("")
            else:
                out.append(line)
        else:
            close = _FENCE_CLOSE_RE.match(line)
            if close and close.group(1)[0] == fence and len(close.group(1)) >= fence_len:
                fence = None
                fence_len = 0
            out.append("")
    result = "\n".join(out)
    if text.endswith("\n"):
        result += "\n"
    return result


# Violation issue types.
ISSUE_MISSING_URL = "missing_url"
ISSUE_NOT_IN_PROVENANCE = "not_in_provenance"
ISSUE_UNVALIDATED = "unvalidated"
ISSUE_BARE_OR_PLACEHOLDER_URL = "bare_or_placeholder_url"
# Format-conformance issue (TASK-0 T-04, D3=(b)): a citation that is *correct* but
# off the TASK-0 footnote standard. The deterministic converter (citation_format_node)
# repairs this pre-gate; the gate is a fail-loud VERIFIER for anything that survives.
ISSUE_OFF_STANDARD_FORMAT = "off_standard_format"

_PLACEHOLDER_HOSTS = frozenset(
    {
        "placeholder",
        "placeholder.com",
        "your-domain",
        "your-domain.com",
        "yourdomain.com",
        "todo",
        "tbd",
        "url-here",
    }
)
_PLACEHOLDER_SEGMENTS = frozenset(
    {
        "todo",
        "tbd",
        "placeholder",
        "url-here",
        "your-url",
        "insert-url",
        "xxx",
    }
)
_DEF_MARKER_LINE_RE = re.compile(r"^\s*\[\^[^\]]+\]:")
_ID_TOKEN_RE = re.compile(r"\b(?:\d{3,}|\d{4}\.\d{4,5}(?:v\d+)?|10\.\d{4,}/[^\s)\]>\"']+)\b")
_WORD_TOKEN_RE = re.compile(r"[a-z0-9]{4,}")
_STOPWORDS = frozenset(
    {
        "http",
        "https",
        "www",
        "html",
        "with",
        "from",
        "that",
        "this",
        "were",
        "have",
        "been",
        "into",
        "about",
        "their",
        "there",
        "which",
        "when",
        "where",
        "what",
        "they",
        "them",
        "source",
        "verifiable",
        "claim",
        "docs",
        "issue",
        "page",
    }
)


def is_bare_or_placeholder_url(url: str) -> bool:
    """Return True when ``url`` is empty, malformed, a bare domain, or a placeholder."""
    raw = (url or "").strip()
    if not raw:
        return True
    if any(token in raw for token in ("...", "<", ">", "{", "}")):
        return True
    parsed = urlparse(raw)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        return True
    host = (parsed.hostname or "").lower()
    if not host or host in _PLACEHOLDER_HOSTS or host.endswith(".placeholder"):
        return True
    path_segments = [seg.lower() for seg in (parsed.path or "").split("/") if seg]
    if any(seg in _PLACEHOLDER_SEGMENTS for seg in path_segments):
        return True
    return not path_segments and not parsed.query and not parsed.fragment


def _norm_host(url: str) -> str:
    host = (urlparse((url or "").strip()).hostname or "").lower()
    return host.removeprefix("www.")


def _collect_authoritative_candidates(
    ledger: list,
    fetched_sources: list | None = None,
    validated_urls: dict | None = None,
) -> list[dict]:
    validated = validated_urls or {}
    by_url: dict[str, dict] = {}
    for entry in ledger or []:
        if entry.get("dropped_commit"):
            continue
        url = (entry.get("source_url") or "").strip()
        if not url or is_bare_or_placeholder_url(url):
            continue
        rec = by_url.setdefault(
            url,
            {
                "url": url,
                "host": _norm_host(url),
                "claims": [],
                "titles": [],
                "in_ledger": False,
                "supported": False,
                "validated_live": bool(validated.get(url, {}).get("validated_live")),
            },
        )
        rec["in_ledger"] = True
        if entry.get("verdict") in (VERDICT_SUPPORTED, VERDICT_PLAUSIBLE):
            rec["supported"] = True
        claim = (entry.get("claim") or "").strip()
        if claim:
            rec["claims"].append(claim)
    for src in fetched_sources or []:
        if not src.get("extraction_ok"):
            continue
        url = (src.get("url") or "").strip()
        if not url or is_bare_or_placeholder_url(url):
            continue
        rec = by_url.setdefault(
            url,
            {
                "url": url,
                "host": _norm_host(url),
                "claims": [],
                "titles": [],
                "in_ledger": False,
                "supported": False,
                "validated_live": bool(validated.get(url, {}).get("validated_live")),
            },
        )
        title = (src.get("title") or "").strip()
        if title:
            rec["titles"].append(title)
        text = (src.get("text") or "").strip()
        if text:
            rec["titles"].append(text[:300])
    return list(by_url.values())


def _resolve_authoritative_url(
    current_url: str,
    context_text: str,
    claim_lines: list[str],
    candidates: list[dict],
    ledger: list,
) -> str:
    if not candidates:
        return ""
    current_host = _norm_host(current_url)
    host_usable = bool(
        current_host
        and current_host not in _PLACEHOLDER_HOSTS
        and not current_host.endswith(".placeholder")
    )

    for claim_line in claim_lines:
        matched = _claim_ledger_url(claim_line, ledger)
        if matched and (not host_usable or _norm_host(matched) == current_host):
            return matched

    pool = [c for c in candidates if c["host"] == current_host] if host_usable else list(candidates)
    if not pool:
        return ""
    if host_usable and len(pool) == 1:
        return pool[0]["url"]
    if host_usable:
        live_pool = [c for c in pool if c["validated_live"]]
        if len(live_pool) == 1:
            return live_pool[0]["url"]

    combined_ctx = f"{context_text} {' '.join(claim_lines)}".lower()
    ctx_ids = set(_ID_TOKEN_RE.findall(combined_ctx))
    ctx_words = set(_WORD_TOKEN_RE.findall(combined_ctx)) - _STOPWORDS

    scored: list[tuple[float, str]] = []
    for cand in pool:
        cand_url_lower = cand["url"].lower()
        cand_blob = (
            f"{cand_url_lower} {' '.join(cand['claims'])} {' '.join(cand['titles'])}".lower()
        )
        cand_ids = set(_ID_TOKEN_RE.findall(cand_url_lower))
        id_overlap = len(ctx_ids & cand_ids)
        cand_words = set(_WORD_TOKEN_RE.findall(cand_blob)) - _STOPWORDS
        word_overlap = len(ctx_words & cand_words)
        base_score = (id_overlap * 10.0) + float(word_overlap)
        if base_score <= 0:
            continue
        bonus = (0.5 if cand["in_ledger"] else 0.0) + (0.25 if cand["validated_live"] else 0.0)
        scored.append((base_score + bonus, cand["url"]))

    if not scored:
        return ""
    scored.sort(key=lambda item: item[0], reverse=True)
    if len(scored) == 1 or scored[0][0] > scored[1][0]:
        return scored[0][1]
    return ""


def _label_claim_lines(body: str) -> dict[str, list[str]]:
    refs: dict[str, list[str]] = {}
    for line in body.splitlines():
        if _DEF_MARKER_LINE_RE.match(line):
            continue
        scan_line = strip_inline_code_spans(line)
        for label in _FOOTNOTE_REF_RE.findall(scan_line):
            refs.setdefault(label, []).append(line.strip())
    return refs


def reconcile_footnote_urls(
    body: str,
    ledger: list,
    *,
    fetched_sources: list | None = None,
    validated_urls: dict | None = None,
) -> str:
    """Overwrite bare/placeholder footnote URLs with authoritative provenance URLs."""
    if not body or not _FOOTNOTE_DEF_RE.search(body):
        return body
    candidates = _collect_authoritative_candidates(
        ledger,
        fetched_sources=fetched_sources,
        validated_urls=validated_urls,
    )
    if not candidates:
        return body
    claims_by_label = _label_claim_lines(strip_fenced_code_blocks(body))

    def _repl(match: re.Match) -> str:
        label, deftext = match.group(1), match.group(2)
        url_match = _URL_RE.search(deftext)
        raw_fn_url = url_match.group(0) if url_match else ""
        fn_url = _clean_url(raw_fn_url) if raw_fn_url else ""
        if fn_url and not is_bare_or_placeholder_url(fn_url):
            return match.group(0)
        resolved = _resolve_authoritative_url(
            fn_url,
            deftext,
            claims_by_label.get(label, []),
            candidates,
            ledger,
        )
        if not resolved or resolved == fn_url:
            return match.group(0)
        if url_match:
            trailing = raw_fn_url[len(fn_url) :]
            new_deftext = (
                deftext[: url_match.start()] + resolved + trailing + deftext[url_match.end() :]
            )
        else:
            suffix = f" {resolved}" if deftext.strip() else resolved
            new_deftext = f"{deftext}{suffix}"
        return f"[^{label}]: {new_deftext}"

    return _FOOTNOTE_DEF_RE.sub(_repl, body)


# ---------------------------------------------------------------------------
# Pure parsing / checking (deterministic — the guarantee, not the prompt)
# ---------------------------------------------------------------------------


_PRIOR_VERIFIED_EVIDENCE_RE = re.compile(
    r'\b(?:accessed|retrieved|verified)\b|"[^"]{4,}"',
    re.IGNORECASE,
)


def _clean_url(url: str) -> str:
    return url.rstrip(".,;:!?")


def _footnote_def_urls(body: str) -> dict[str, str]:
    """Map each ``[^label]`` definition to its first URL (or "" when none)."""
    out: dict[str, str] = {}
    for label, deftext in _FOOTNOTE_DEF_RE.findall(body):
        match = _URL_RE.search(deftext)
        out[label] = _clean_url(match.group(0)) if match else ""
    return out


def _prior_verified_urls(body: str) -> set[str]:
    """URLs in footnote definitions carrying prior-run access/quote verification evidence."""
    clean_body = strip_fenced_code_blocks(body or "")
    verified: set[str] = set()
    for _label, deftext in _FOOTNOTE_DEF_RE.findall(clean_body):
        if not _PRIOR_VERIFIED_EVIDENCE_RE.search(deftext):
            continue
        for raw_url in _URL_RE.findall(deftext):
            cleaned = _clean_url(raw_url)
            if cleaned:
                verified.add(cleaned)
    return verified


def _line_effective_urls(line: str, fn_urls: dict[str, str]) -> list[str]:
    """All URLs a citation line resolves to: inline + via footnote refs."""
    urls = [_clean_url(u) for u in _URL_RE.findall(line)]
    for label in _FOOTNOTE_REF_RE.findall(line):
        url = fn_urls.get(label, "")
        if url:
            urls.append(url)
    # De-dup, order-preserving.
    seen: set[str] = set()
    return [u for u in urls if not (u in seen or seen.add(u))]


def _ledger_source_urls(ledger: list) -> set[str]:
    """Source URLs present in the provenance ledger (any verdict)."""
    return {e.get("source_url", "") for e in (ledger or []) if e.get("source_url")}


def check_citations(body: str, ledger: list, validated_urls: dict) -> list[dict]:
    """Deterministically find every ``[VERIFIABLE]`` citation violation.

    A violation is a ``[VERIFIABLE]`` line whose URL is missing, or present
    but absent from the provenance ledger, or in the ledger but not validated-live.
    Returns ``[{claim, footnote, issue_type, url}, ...]`` (empty when clean).

    Fenced code blocks are blanked first so illustrative tier tags inside a
    fence — e.g. the grounding anchor's ``[VERIFIABLE][^N]`` examples — are never linted.
    """
    body = strip_fenced_code_blocks(body or "")
    if not body or VERIFIABLE not in body:
        return []
    fn_urls = _footnote_def_urls(body)
    ledger_urls = _ledger_source_urls(ledger)
    validated = validated_urls or {}
    violations: list[dict] = []

    for raw_line in body.splitlines():
        scan_line = strip_inline_code_spans(raw_line)
        if VERIFIABLE not in strip_verifiable_methodology_mentions(scan_line):
            continue
        claim = raw_line.strip()
        labels = _FOOTNOTE_REF_RE.findall(scan_line)
        footnote = f"[^{labels[0]}]" if labels else claim[:80]
        urls = _line_effective_urls(scan_line, fn_urls)

        if not urls:
            violations.append(
                {"claim": claim, "footnote": footnote, "issue_type": ISSUE_MISSING_URL, "url": ""}
            )
            continue

        usable_urls = [u for u in urls if not is_bare_or_placeholder_url(u)]
        if not usable_urls:
            violations.append(
                {
                    "claim": claim,
                    "footnote": footnote,
                    "issue_type": ISSUE_BARE_OR_PLACEHOLDER_URL,
                    "url": urls[0],
                }
            )
            continue

        # The line has URL(s). It is clean only if at least one is in-provenance
        # AND validated-live. Report the strongest deficiency of the first URL.
        if not any(u in ledger_urls for u in usable_urls):
            violations.append(
                {
                    "claim": claim,
                    "footnote": footnote,
                    "issue_type": ISSUE_NOT_IN_PROVENANCE,
                    "url": usable_urls[0],
                }
            )
            continue
        if not any(validated.get(u, {}).get("validated_live") for u in usable_urls):
            in_prov = next((u for u in usable_urls if u in ledger_urls), usable_urls[0])
            violations.append(
                {
                    "claim": claim,
                    "footnote": footnote,
                    "issue_type": ISSUE_UNVALIDATED,
                    "url": in_prov,
                }
            )
    return violations


def check_format_conformance(body: str) -> list[dict]:
    """Deterministic TASK-0 footnote-format check (TASK-0 T-04, D3=(b) verifier).

    Returns format violations a *correct* citation can still have — i.e. off the TASK-0
    GFM-footnote standard. The deterministic converter (``citation_format_node``) repairs
    these pre-gate; this is the gate's fail-loud verifier for any that survive (e.g. the
    URL-only-in-``## Sources`` ``map_refs`` gap, or a partial-doc inline straggler past an
    existing footnote).

    Signals: (1) a ``[VERIFIABLE]`` claim line carrying an inline URL but NO ``[^N]``
    footnote ref (the canonical off-standard shape); (2) footnote-integrity issues
    (orphan ref/def, def without URL/DOI) from the shared ``check_doc_citation_integrity``
    — excluding URL-less ``[VERIFIABLE]`` claims, which are a *correctness* concern already
    owned by :func:`check_citations` (``ISSUE_MISSING_URL``). Returns
    ``[{claim, footnote, issue_type, detail}, ...]`` (empty when conformant).
    """
    if not body:
        return []

    violations: list[dict] = []

    clean_body = strip_fenced_code_blocks(body)
    if VERIFIABLE in clean_body:
        for raw_line in clean_body.splitlines():
            scan_line = strip_inline_code_spans(raw_line)
            if VERIFIABLE not in scan_line:
                continue
            if _FOOTNOTE_DEF_RE.match(raw_line):  # a definition line, not a claim
                continue
            has_ref = bool(_FOOTNOTE_REF_RE.search(scan_line))
            has_inline_url = bool(_URL_RE.search(scan_line))
            if has_inline_url and not has_ref:
                stripped = raw_line.strip()
                violations.append(
                    {
                        "claim": stripped,
                        "footnote": stripped[:80],
                        "issue_type": ISSUE_OFF_STANDARD_FORMAT,
                        "detail": "[VERIFIABLE] claim carries an inline URL, not a [^N] footnote",
                    }
                )

    # Footnote-integrity issues (orphans, non-URL defs). Reuse the single integrity fn;
    # skip URL-less [VERIFIABLE] (correctness — owned by check_citations, not format).
    from aido.nodes.citation_format import check_doc_citation_integrity

    for issue in check_doc_citation_integrity(body):
        if "no source URL" in issue:
            continue
        violations.append(
            {
                "claim": issue,
                "footnote": "",
                "issue_type": ISSUE_OFF_STANDARD_FORMAT,
                "detail": issue,
            }
        )

    return violations


def _claim_ledger_url(claim: str, ledger: list) -> str:
    """Deterministic claim→ledger backfill: the source_url of a SUPPORTED entry
    whose normalized claim is a substring match of this line (no LLM)."""
    norm_line = normalize_claim(claim)
    if not norm_line:
        return ""
    for verdict in (VERDICT_SUPPORTED, VERDICT_PLAUSIBLE):
        for entry in ledger or []:
            if entry.get("dropped_commit"):
                continue
            url = (entry.get("source_url") or "").strip()
            if not url or is_bare_or_placeholder_url(url) or entry.get("verdict") != verdict:
                continue
            norm_claim = normalize_claim(entry.get("claim", ""))
            if norm_claim and (norm_claim in norm_line or norm_line in norm_claim):
                return url
    return ""


def backfill_url(body: str, claim_line: str, url: str) -> str:
    """Deterministically attach ``url`` to the first matching ``claim_line``.

    Appends a markdown source link so the next gate pass sees an inline URL. Pure
    (returns new body); no LLM, no fetch.
    """
    if not url or claim_line not in body:
        return body
    patched = f"{claim_line} ([source]({url}))"
    return body.replace(claim_line, patched, 1)


def apply_tag(body: str, claim_line: str, tag: str, *, downgrade: bool) -> str:
    """Apply a T-8 classification tag to a citation line. Pure (returns new body).

    ``downgrade`` replaces ``[VERIFIABLE]`` with the class tag (dead /
    hallucinated). Otherwise the ``[VERIFIABLE]`` is kept and the tag is
    appended as a flag (transient / paywalled — the source likely exists).
    """
    if claim_line not in body:
        return body
    if downgrade:
        new_line = claim_line.replace(VERIFIABLE, tag, 1)
    else:
        new_line = f"{claim_line} {tag}"
    return body.replace(claim_line, new_line, 1)


def _body_from_state(state: dict) -> str:
    return state.get("merged_report") or state.get("claude_findings") or ""


def _enforcement_enabled(state: dict) -> bool:
    if state.get("smoke_mode"):
        return False
    cfg = ResearchConfig.from_dict(state.get("research_config", {}))
    return cfg.citation_enforcement.enabled


def _max_attempts(state: dict) -> int:
    cfg = ResearchConfig.from_dict(state.get("research_config", {}))
    return cfg.citation_enforcement.max_repair_attempts or CITATION_REPAIR_MAX_ATTEMPTS


# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------


def citation_enforcement_gate(
    state: ResearchState,
) -> Command[Literal["commit_report", "resolve_citations", "classify_and_tag"]]:
    """T-7 gate: deterministically route on citation violations (returns Command).

    no violations → commit_report; violations & attempts<MAX → resolve_citations;
    violations & attempts≥MAX → classify_and_tag. No-op (→ commit_report) in smoke
    mode or when disabled.
    """
    if not _enforcement_enabled(state):
        return Command(goto="commit_report", update={"citation_enforcement_complete": True})

    body = _body_from_state(state)
    ledger = state.get("provenance_ledger") or []
    validated = state.get("validated_urls") or {}
    attempts = state.get("citation_repair_attempts") or 0
    max_attempts = _max_attempts(state)

    violations = check_citations(body, ledger, validated)
    if not violations:
        # Correctness is clean. TASK-0 T-04 (D3=(b)): the gate is also a fail-loud
        # VERIFIER for citation *format*. The deterministic converter already ran
        # pre-gate (citation_format_node); any surviving off-standard citation (e.g. the
        # URL-only-in-Sources map_refs gap, or a partial-doc straggler) cannot be
        # auto-converted, so it is surfaced loudly and recorded — never silently shipped.
        # Format does NOT enter the correctness repair loop or consume the attempt cap.
        format_violations = check_format_conformance(body)
        if format_violations:
            for fv in format_violations:
                log.error(
                    "citation_format_nonconformant",
                    footnote=fv.get("footnote", ""),
                    issue_type=fv["issue_type"],
                    detail=fv.get("detail", ""),
                )
            log.warning(
                "citation_enforcement_format_violations",
                format_violations=len(format_violations),
                attempts=attempts,
                msg="off-standard citations could not be auto-converted — surfaced "
                "loudly (D3=(b) verifier); committing (doc not lost)",
            )
            return Command(
                goto="commit_report",
                update={
                    "citation_violations": [],
                    "citation_format_violations": format_violations,
                    "citation_enforcement_complete": True,
                },
            )
        log.info("citation_enforcement_complete", violations=0, resolved=True, attempts=attempts)
        return Command(
            goto="commit_report",
            update={"citation_violations": [], "citation_enforcement_complete": True},
        )

    for v in violations:
        log.info(
            "citation_enforcement_violation",
            claim=v["claim"][:120],
            footnote=v["footnote"],
            issue_type=v["issue_type"],
        )

    if attempts < max_attempts:
        log.info("citation_repair_started", attempt=attempts + 1, violations=len(violations))
        return Command(
            goto="resolve_citations",
            update={"citation_violations": violations, "citation_enforcement_complete": False},
        )

    log.warning(
        "citation_enforcement_exhausted",
        violations=len(violations),
        attempts=attempts,
        msg="repair loop hit MAX — routing to classify_and_tag",
    )
    return Command(
        goto="classify_and_tag",
        update={"citation_violations": violations, "citation_enforcement_complete": False},
    )


def resolve_citations_node(state: ResearchState) -> dict:
    """T-7 surgical repair: fetch-to-provenance / deterministic backfill / re-validate.

    No LLM, no re-synthesis. Returns updated body (merged_report/claude_findings),
    ledger additions, validated_urls, and the incremented attempt counter.
    """
    body = _body_from_state(state)
    ledger = list(state.get("provenance_ledger") or [])
    fetched_sources = list(state.get("fetched_sources") or [])
    existing_validated = state.get("validated_urls") or {}
    violations = state.get("citation_violations") or []
    attempts = (state.get("citation_repair_attempts") or 0) + 1
    cfg = ResearchConfig.from_dict(state.get("research_config", {}))
    timeout_s = cfg.citation_enforcement.url_validate_timeout_s
    web_fetch_cfg = cfg.web_fetch.__dict__
    candidates = _collect_authoritative_candidates(
        ledger,
        fetched_sources=fetched_sources,
        validated_urls=existing_validated,
    )

    new_validated: dict = {}
    new_ledger: list = []
    repaired = 0

    for v in violations:
        issue = v["issue_type"]
        url = v.get("url", "")
        claim_line = v["claim"]

        if issue == ISSUE_MISSING_URL:
            # Deterministic claim→ledger backfill (no fetch, no LLM).
            backfill = _claim_ledger_url(claim_line, ledger)
            if backfill:
                body = backfill_url(body, claim_line, backfill)
                repaired += 1
                log.info("citation_repair_resolved", kind="backfill", url=backfill)
            continue

        if issue == ISSUE_BARE_OR_PLACEHOLDER_URL or is_bare_or_placeholder_url(url):
            reconciled = reconcile_footnote_urls(
                body,
                ledger,
                fetched_sources=fetched_sources,
                validated_urls=existing_validated,
            )
            if reconciled != body:
                body = reconciled
                repaired += 1
                log.info("citation_repair_resolved", kind="provenance_reconcile", url=url)
                continue
            resolved_inline = _resolve_authoritative_url(
                url,
                claim_line,
                [claim_line],
                candidates,
                ledger,
            )
            if resolved_inline and url and url in claim_line and claim_line in body:
                patched_line = claim_line.replace(url, resolved_inline, 1)
                body = body.replace(claim_line, patched_line, 1)
                repaired += 1
                log.info(
                    "citation_repair_resolved",
                    kind="provenance_reconcile_inline",
                    url=resolved_inline,
                )
            continue

        if not url:
            continue

        # not_in_provenance / unvalidated → fetch + live-validate the specific URL.
        try:
            from aido.research.web_fetch import fetch_and_extract_doc

            result = fetch_and_extract_doc(url, web_fetch_cfg)
        except Exception as exc:  # noqa: BLE001 — recorded as a self-heal data failure
            log.warning("citation_repair_fetch_error", url=url, error=str(exc))
            result = None

        live = validate_url_live(url, timeout_s=timeout_s)
        new_validated[url] = live
        if (
            result is not None
            and getattr(result, "extraction_ok", False)
            and live["validated_live"]
        ):
            new_ledger.append(
                {
                    "claim": claim_line[:300],
                    "source_url": url,
                    "verbatim_quote": (getattr(result, "text", "") or "")[:200],
                    "verdict": VERDICT_SUPPORTED,
                    "model": "aido-citation-repair",
                }
            )
            repaired += 1
            log.info("citation_repair_resolved", kind="fetch", url=url)

    log.info("citation_repair_complete", attempt=attempts, repaired=repaired)
    update: dict = {
        "merged_report": body,
        "claude_findings": body,
        "citation_repair_attempts": attempts,
    }
    if new_validated:
        update["validated_urls"] = new_validated
    if new_ledger:
        update["provenance_ledger"] = new_ledger
    return update


def classify_and_tag_node(state: ResearchState) -> dict:
    """T-8 terminal exit: classify each unresolved URL and tag keep-or-downgrade.

    transient/paywalled keep ``[VERIFIABLE]`` + a flag; dead/hallucinated
    downgrade it. Records each in ``citation_downgrades`` + a structured event.
    """
    body = _body_from_state(state)
    violations = state.get("citation_violations") or []
    validated = state.get("validated_urls") or {}
    cfg = ResearchConfig.from_dict(state.get("research_config", {}))
    timeout_s = cfg.citation_enforcement.url_validate_timeout_s
    prior_verified = _prior_verified_urls(body) if state.get("refine_mode") else set()

    downgrades: list = []
    for v in violations:
        url = _clean_url(v.get("url", ""))
        issue = v.get("issue_type", "")
        claim_line = v["claim"]
        if issue == ISSUE_BARE_OR_PLACEHOLDER_URL or (
            issue == ISSUE_NOT_IN_PROVENANCE and is_bare_or_placeholder_url(url)
        ):
            verdict = {
                "classification": CLASS_BARE_OR_PLACEHOLDER,
                "tag": TAG_BARE_OR_PLACEHOLDER,
                "downgrade": True,
                "fetch_error": False,
            }
            status, error_kind = 0, ""
        elif not url:
            # No URL at all and unrepairable → likely fabricated.
            from aido.research.citation_classify import (
                CLASS_HALLUCINATED,
                TAG_HALLUCINATED,
            )

            verdict = {
                "classification": CLASS_HALLUCINATED,
                "tag": TAG_HALLUCINATED,
                "downgrade": True,
            }
            status, error_kind = 0, "dns"
        else:
            rec = (
                validated.get(url)
                or validated.get(v.get("url", ""))
                or validate_url_live(url, timeout_s=timeout_s)
            )
            status = rec.get("http_status", 0)
            error_kind = rec.get("error_kind", "")
            # TASK-0 T-05 (Defect E, D-5): a real, cited URL that is simply absent from
            # the ledger (not-in-provenance) must never drop to [NO SOURCE]. Route it per
            # D-5 — live-but-unfetched → hold [HEURISTIC]; fetch/validation error → the
            # distinct loudly-logged [SOURCE UNVERIFIED — fetch error] tag. Dead/NXDOMAIN
            # defer to classify_url (unchanged downgrade). Other issue types are unchanged.
            if status == 0 and url in prior_verified:
                from aido.research.citation_classify import (
                    CLASS_TRANSIENT,
                    TAG_TRANSIENT,
                )

                verdict = {
                    "classification": CLASS_TRANSIENT,
                    "tag": TAG_TRANSIENT,
                    "downgrade": False,
                    "fetch_error": False,
                }
            elif issue == ISSUE_NOT_IN_PROVENANCE:
                verdict = classify_cited_unfetched(status, error_kind)
            else:
                verdict = classify_url(status, error_kind)

        body = apply_tag(body, claim_line, verdict["tag"], downgrade=verdict["downgrade"])
        entry = {
            "claim": claim_line[:200],
            "url": url,
            "classification": verdict["classification"],
            "tag": verdict["tag"],
            "downgrade": verdict["downgrade"],
            "http_status": status,
            "error_kind": error_kind,
            "fetch_error": verdict.get("fetch_error", False),
        }
        downgrades.append(entry)
        log.info(
            "citation_classify", **{k: entry[k] for k in ("url", "classification", "http_status")}
        )
        if verdict["classification"] == CLASS_BARE_OR_PLACEHOLDER:
            log.error(
                "citation_bare_or_placeholder_downgraded",
                claim=claim_line[:120],
                url=url,
                old_tag=VERIFIABLE,
                new_tag=verdict["tag"],
            )
        elif verdict.get("fetch_error"):
            # D-5(c): a tooling failure, loudly logged for follow-up (surfaced by T-06).
            log.error(
                "citation_fetch_error",
                claim=claim_line[:120],
                url=url,
                tag=verdict["tag"],
                classification=verdict["classification"],
                http_status=status,
                error_kind=error_kind,
            )
        elif verdict["downgrade"]:
            log.warning(
                "citation_downgrade_forced",
                claim=claim_line[:120],
                old_tag=VERIFIABLE,
                new_tag=verdict["tag"],
                reason=verdict["classification"],
            )

    log.info(
        "citation_enforcement_complete",
        violations=len(violations),
        downgrades=len([d for d in downgrades if d["downgrade"]]),
        attempts=state.get("citation_repair_attempts") or 0,
    )
    return {
        "merged_report": body,
        "claude_findings": body,
        "citation_downgrades": downgrades,
        "citation_enforcement_complete": True,
    }
