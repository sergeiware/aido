"""TASK-0 T-04: deterministic citation-format pass (renumber + APA-normalize).

This EXTENDS the TASK-0 deterministic surface — it reuses that module's footnote
regexes (``_FOOTNOTE_DEF_RE`` / ``_FOOTNOTE_REF_RE``) and its ``check_citations``
integrity check rather than re-implementing a second footnote parser. T-04 adds the
*formatting* behaviours the TASK-0 standard needs:

- **Renumber to document order (D4):** footnote refs are renumbered ``[^1]…[^N]`` in
  order of first inline appearance, so multi-cites render ascending and the labels are
  contiguous. Definitions are renumbered to match and sorted ascending.
- **APA-normalize (D3):** a loose ``[Title](URL)`` source entry is normalized to the
  APA footnote-definition shape.
- **Integrity (D5):** orphan refs (a ``[^N]`` with no definition) and orphan defs (a
  definition never referenced) are hard errors — reusing TASK-0's ``check_citations``
  for the URL/tier sweep so there is exactly one footnote parser in the codebase.

The same core is the D10-(c) retrofit core (used by ``aido citations reformat``, T-08).
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import structlog

from aido.nodes.citation_enforcement import (
    _FOOTNOTE_DEF_RE,
    _FOOTNOTE_REF_RE,
    _URL_RE,
    check_citations,
    reconcile_footnote_urls,
    strip_fenced_code_blocks,
    strip_inline_code_spans,
)
from aido.research.tier_tags import VERIFIABLE

if TYPE_CHECKING:
    from aido.state import ResearchState

log = structlog.get_logger("aido.nodes.citation_format")

__all__ = [
    "CitationFormatError",
    "check_citations",  # re-export the TASK-0 integrity check (single parser)
    "check_doc_citation_integrity",
    "citation_format_node",
    "convert_inline_urls_to_footnotes",
    "normalize_source_entry",
    "reformat_doc",
    "renumber_footnotes",
]

# A bare DOI (when no http URL is present), e.g. ``10.1145/3597503``.
_DOI_RE = re.compile(r"\b10\.\d{4,}/\S+")
# Sanctioned irreducible-case marker documented in research/prompts/TEMPLATE.md.
_NO_ONLINE_SOURCE_RE = re.compile(r"\[no online source located\]", re.IGNORECASE)
_BULLET_RE = re.compile(r"^\s*[-*]\s+(.*)$")
_SOURCES_HEADING_RE = re.compile(r"^#{1,6}\s+Sources\b", re.IGNORECASE)
_ANY_HEADING_RE = re.compile(r"^#{1,6}\s")


class CitationFormatError(ValueError):
    """A deterministic citation-format integrity violation (orphan ref/def)."""


# A leading footnote-definition marker, e.g. ``[^1]:`` at the start of a (stripped) line.
_DEF_MARKER_RE = re.compile(r"^\s*\[\^[^\]]+\]:")
# Markdown link ``[title](url)``.
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^\s)]+)\)")
_REPO_REL_MD_LINK_RE = re.compile(
    r"\[([^\]]+)\]\(((?:\.\.?/|[\w.-]+/)*[\w.-]+\.md(?:#[A-Za-z0-9._-]+)?)\)"
)
_LOCAL_PATH_LINE_RE = re.compile(
    r"(?<![A-Za-z0-9_/:])"
    r"(?:(?:\.\.?/|~/)?(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+|"
    r"[A-Za-z0-9_.-]+\.(?:py|sh|md|ts|tsx|js|jsx|json|ya?ml|toml|sql|ps1|jinja|j2|rs|go|rb|c|h|cpp|java|cfg|ini|txt))"
    r":\d+(?:-\d+)?(?![A-Za-z0-9_/:])"
)


def _has_local_path_line_ref(text: str) -> bool:
    without_urls = _URL_RE.sub("", text)
    return bool(_LOCAL_PATH_LINE_RE.search(without_urls))


def _def_map(body: str) -> dict[str, str]:
    """Label -> definition text (everything after ``[^label]:``), via the TASK-0 regex."""
    return dict(_FOOTNOTE_DEF_RE.findall(body))


def _inline_ref_order(body: str) -> list[str]:
    """Inline ref labels in first-appearance document order (excluding def markers)."""
    order: list[str] = []
    for line in body.splitlines():
        # Drop a leading ``[^label]:`` marker so a definition's own label is not
        # counted as an inline reference.
        inline = _DEF_MARKER_RE.sub("", line)
        for label in _FOOTNOTE_REF_RE.findall(inline):
            if label not in order:
                order.append(label)
    return order


def renumber_footnotes(body: str) -> str:
    """Renumber footnotes ``[^1]…[^N]`` by first inline appearance; sort defs ascending.

    Pure (returns a new string). Idempotent: running on already-normalized text returns
    byte-identical output. Raises :class:`CitationFormatError` on an orphan ref (no
    matching definition) or an orphan definition (never referenced) — the D5 integrity
    guarantee.
    """
    if not body or "[^" not in body:
        return body

    defs = _def_map(body)
    order = _inline_ref_order(body)

    for label in order:
        if label not in defs:
            raise CitationFormatError(f"orphan footnote ref [^{label}] has no definition")
    for label in defs:
        if label not in order:
            raise CitationFormatError(f"orphan footnote def [^{label}] is never referenced")

    mapping = {old: str(i + 1) for i, old in enumerate(order)}

    # Two-phase rewrite (sentinels) so renumbering can't collide (e.g. 2->1 then 1->2).
    def _sub_all(text: str, repl: callable[[str], str]) -> str:
        return re.sub(r"\[\^([^\]]+)\]", lambda m: repl(m.group(1)), text)

    sentinel = _sub_all(body, lambda lbl: f"[^\x00{mapping[lbl]}\x00]")
    renumbered = sentinel.replace("\x00", "")

    def_matches = list(_FOOTNOTE_DEF_RE.finditer(renumbered))
    def_lines = {m.group(1): f"[^{m.group(1)}]: {m.group(2)}".rstrip() for m in def_matches}
    ordered_defs = "\n".join(def_lines[str(i + 1)] for i in range(len(order)))
    if def_matches:
        first_pos = def_matches[0].start()
        prefix = re.sub(r"\n{3,}", "\n\n", renumbered[:first_pos]).rstrip()
        suffix = _FOOTNOTE_DEF_RE.sub("", renumbered[first_pos:])
        suffix = re.sub(r"\n{3,}", "\n\n", suffix).strip()
        parts = [p for p in (prefix, ordered_defs, suffix) if p]
        return "\n\n".join(parts) + "\n"
    without_defs = _FOOTNOTE_DEF_RE.sub("", renumbered)
    without_defs = re.sub(r"\n{3,}", "\n\n", without_defs).rstrip()
    return f"{without_defs}\n\n{ordered_defs}\n"


def normalize_source_entry(label: str, raw_entry: str) -> str:
    """Normalize a loose source entry to the APA footnote-definition shape (D3).

    Handles the common ``- [Title](URL) — note`` / ``[Title](URL)`` bullet form: extracts
    the markdown link (or a bare URL) and any trailing note, and renders
    ``[^label]: [Title](URL). note`` (org/year and the access-verification stamp are added
    by the T-05 live-validation pass, not here). Already-APA ``[^label]:`` defs pass through
    with the label normalized.
    """
    entry = raw_entry.strip().lstrip("-* ").strip()
    # Strip an existing footnote-def marker so we re-emit a clean one.
    entry = re.sub(r"^\[\^[^\]]+\]:\s*", "", entry)

    md = _MD_LINK_RE.search(entry)
    if md:
        lead = entry[: md.start()].strip()
        title, url = md.group(1), md.group(2)
        rest = entry[md.end() :]
    else:
        url_m = _URL_RE.search(entry)
        if not url_m:
            raise CitationFormatError(f"source entry has no URL or DOI: {raw_entry!r}")
        lead = ""
        url = url_m.group(0)
        title = entry[: url_m.start()].strip(" .—-") or url
        rest = entry[url_m.end() :]

    note = rest.strip(" .—-|").strip()
    link = f"[{title}]({url})."
    body = f"[^{label}]: {lead} {link}" if lead else f"[^{label}]: {link}"
    return f"{body} {note}" if note else body


def _has_no_online_source_justification(text: str) -> bool:
    """True when a footnote carries `[no online source located]` plus a justification.

    Matches the irreducible-case contract in research/prompts/TEMPLATE.md: a bare
    marker with no justification text still fails.
    """
    if not _NO_ONLINE_SOURCE_RE.search(text):
        return False
    remainder = _NO_ONLINE_SOURCE_RE.sub("", text)
    remainder = re.sub(r"[\s()\[\].:;,—–-]+", "", remainder)
    return bool(remainder)


def check_doc_citation_integrity(body: str) -> list[str]:
    """Kind-agnostic footnote-integrity issues for ``aido validate-doc`` (T-04b, D5).

    Integrity-only — NO provenance ledger and NO claim↔source NLI (those are not
    portable to hand-written design/plan/audit docs; they stay in the research-graph
    path, T-06). Opt-in by presence: returns ``[]`` when the doc has no footnote
    *definitions*, so illustrative ``[^N]`` mentions in prose/backticks don't trip it.

    Checks: (1) orphan refs (a ``[^N]`` with no definition) and orphan defs (a
    definition never referenced) — reusing the shared footnote regexes; (2) every
    definition carries a URL, DOI, or sanctioned ``[no online source located]``
    marker with justification (D6, TASK-0); (3) URL-less ``[VERIFIABLE]`` claims
    — reusing TASK-0 ``check_citations`` fed a doc-derived pseudo-ledger (every
    in-doc URL treated as in-provenance + validated) so only the missing-URL rule
    fires (no false not-in-provenance for hand-written docs). Returns human-readable
    issue strings (empty when clean).

    Fenced code blocks and inline code spans are blanked before scanning markers so illustrative tier tags and footnote examples inside
    fences or backticks never register as orphans or URL-less claims.
    """
    body = strip_fenced_code_blocks(body or "")
    if not body or not _FOOTNOTE_DEF_RE.search(body):
        return []

    issues: list[str] = []
    # The standard numbers footnotes (D4 ascending [^1][^2]); restrict the cross-kind
    # check to numeric labels so prose placeholders like `[^N]` / `[^label]` (common in
    # our own design/plan docs) don't register as orphan refs.
    defs = {k: v for k, v in _def_map(body).items() if k.isdigit()}
    order = [label for label in _inline_ref_order(strip_inline_code_spans(body)) if label.isdigit()]
    if not defs:
        return []

    sanctioned_no_url_labels: set[str] = set()
    for label in order:
        if label not in defs:
            issues.append(f"orphan footnote ref [^{label}] (no matching definition)")
    for label in defs:
        if label not in order:
            issues.append(f"orphan footnote def [^{label}] (never referenced inline)")
    for label, text in defs.items():
        has_url = bool(_URL_RE.search(text))
        has_doi = bool(_DOI_RE.search(text))
        has_no_online = _has_no_online_source_justification(text)
        has_repo_link = bool(_REPO_REL_MD_LINK_RE.search(text))
        has_local_ref = _has_local_path_line_ref(text)
        if (
            not has_url
            and not has_doi
            and not has_no_online
            and not has_repo_link
            and not has_local_ref
        ):
            issues.append(f"footnote def [^{label}] has no URL or DOI")
        elif not has_url and (has_doi or has_no_online or has_repo_link or has_local_ref):
            sanctioned_no_url_labels.add(label)

    # URL-less [VERIFIABLE] claims: reuse check_citations with a doc-derived pseudo-ledger
    # so only the missing-URL rule can fire (integrity-only — no real provenance).
    doc_urls = {u for text in defs.values() for u in _URL_RE.findall(text)}
    pseudo_ledger = [{"source_url": u, "verdict": "SUPPORTED"} for u in doc_urls]
    validated = {u: {"validated_live": True} for u in doc_urls}
    from aido.nodes.citation_enforcement import ISSUE_MISSING_URL

    for v in check_citations(body, pseudo_ledger, validated):
        if v["issue_type"] == ISSUE_MISSING_URL:
            claim_scan = strip_inline_code_spans(v["claim"])
            claim_labels = _FOOTNOTE_REF_RE.findall(claim_scan)
            if any(lbl in sanctioned_no_url_labels for lbl in claim_labels):
                continue
            if _REPO_REL_MD_LINK_RE.search(claim_scan):
                continue
            if _has_local_path_line_ref(v["claim"]):
                continue
            issues.append(f"[VERIFIABLE] claim with no source URL: {v['footnote']}")
    return issues


def _convert_bullet_sources_to_defs(text: str) -> str:
    """Convert a bullet ``## Sources`` list to numbered APA footnote-def skeletons.

    Deterministic structural half of the D10-c retrofit. A bullet whose entry has no URL
    is left as-is (the cross-kind integrity check flags it). Idempotent on already-def docs.
    """
    lines = text.splitlines()
    out: list[str] = []
    in_sources = False
    n = 0
    for line in lines:
        if _SOURCES_HEADING_RE.match(line):
            in_sources = True
            out.append(line)
            continue
        if in_sources and _ANY_HEADING_RE.match(line) and not _SOURCES_HEADING_RE.match(line):
            in_sources = False
        if in_sources:
            m = _BULLET_RE.match(line)
            if m and m.group(1).strip():
                n += 1
                try:
                    out.append(normalize_source_entry(str(n), m.group(1)))
                except CitationFormatError:
                    out.append(line)  # no URL — leave; integrity check will report it
                continue
        out.append(line)
    return "\n".join(out) + ("\n" if text.endswith("\n") else "")


def _normalize_existing_defs(text: str) -> str:
    """APA-normalize each existing ``[^N]:`` definition line in place (D3)."""

    def _repl(m: re.Match) -> str:
        label, deftext = m.group(1), m.group(2)
        try:
            return normalize_source_entry(label, deftext)
        except CitationFormatError:
            return m.group(0)  # no URL — leave; integrity check will report it

    return _FOOTNOTE_DEF_RE.sub(_repl, text)


# Inline citation decoration attached to a claim: optional separator, optional
# markdown-link wrapper and/or parens, capturing the URL. Matches the forms synthesis /
# the TASK-0 backfill emit:  " — https://x"  " https://x"  " (https://x)"
# " [text](https://x)"  " ([source](https://x))".
_INLINE_URL_DECORATION = re.compile(
    r"\s*(?:[—:\-]\s*)?\(?(?:\[[^\]]*\]\()?(https?://[^\s)\]]+)\)?\)?"
)


def convert_inline_urls_to_footnotes(body: str) -> str:
    """Convert inline-URL ``[VERIFIABLE]`` claims to GFM footnotes (TASK-0 T-02).

    The deterministic backstop for when synthesis emits ``[VERIFIABLE] — https://x``
    instead of ``[VERIFIABLE][^N]`` + an APA ``## Sources`` definition. For each
    ``[VERIFIABLE]`` claim line carrying inline URL(s) the URL decoration is replaced by
    ascending ``[^N]`` ref(s) immediately after the tier tag, and a matching ``[^N]:``
    APA definition (via :func:`normalize_source_entry`) is emitted under ``## Sources``
    (created if absent), deduping repeated URLs to one footnote number across the doc.
    Labels are then sorted to document order by the caller's :func:`renumber_footnotes`.

    Scope — the ``map_refs`` boundary: handles only URLs **inline on the claim line**. A
    claim whose URL lives only in a separate ``## Sources`` entry is the semantic mapping
    step this cannot do; those are left unconverted for the enforcement gate to flag. Only
    ``[VERIFIABLE]`` tiers are footnoted — ``[HEURISTIC]`` / ``[INFERENCE]`` / ``[NO
    SOURCE]`` lines are left untouched (TASK-0: non-VERIFIABLE tiers carry no footnote).

    No-op (returns input unchanged) when the body already contains any ``[^`` footnote
    (idempotent; a partial-footnote doc's inline straggler is left for the gate, per OQ2 /
    TASK-0 F-3) or when no convertible inline-URL ``[VERIFIABLE]`` claim is present.
    """
    if not body or "[^" in body or VERIFIABLE not in body:
        return body

    url_to_label: dict[str, int] = {}
    counter = 0
    changed = False
    out_lines: list[str] = []

    for line in body.splitlines():
        if VERIFIABLE not in line:
            out_lines.append(line)
            continue
        matches = [m for m in _INLINE_URL_DECORATION.finditer(line) if m.group(1)]
        if not matches:
            out_lines.append(line)
            continue
        line_refs: list[int] = []
        for m in matches:
            url = m.group(1)
            if url not in url_to_label:
                counter += 1
                url_to_label[url] = counter
            line_refs.append(url_to_label[url])
        # Remove decoration spans right-to-left so earlier offsets stay valid.
        new_line = line
        for m in reversed(matches):
            new_line = new_line[: m.start()] + new_line[m.end() :]
        new_line = new_line.rstrip(" .—-:")
        seen: set[int] = set()
        ref_str = "".join(f"[^{n}]" for n in line_refs if not (n in seen or seen.add(n)))
        new_line = new_line.replace(VERIFIABLE, f"{VERIFIABLE}{ref_str}", 1)
        out_lines.append(new_line)
        changed = True

    if not changed:
        return body

    label_to_url = {v: k for k, v in url_to_label.items()}
    defs_block = "\n".join(
        normalize_source_entry(str(n), label_to_url[n]) for n in sorted(label_to_url)
    )

    has_sources = any(_SOURCES_HEADING_RE.match(line) for line in out_lines)
    work = "\n".join(out_lines).rstrip()
    if has_sources:
        # renumber_footnotes relocates all defs to the doc end anyway; appending here
        # keeps them with the (typically trailing) Sources heading.
        work = f"{work}\n\n{defs_block}\n"
    else:
        work = f"{work}\n\n## Sources\n\n{defs_block}\n"
    return work


def reformat_doc(text: str, *, map_refs=None) -> tuple[str, list[str]]:
    """D10-c retrofit core: APA-normalize sources, renumber, validate. Returns (text, issues).

    Deterministic where it can be: a bullet ``## Sources`` doc is converted to footnote-def
    skeletons; a doc that already has ``[^N]:`` defs has them APA-normalized. ``map_refs`` is
    the injectable semantic step (the D10-c sub-agent) that inserts inline ``[^N]`` refs into
    the claims — pure structural retrofit can't do that. After mapping, footnotes are
    renumbered to document order and the integrity check runs; a non-empty ``issues`` list
    means the result is NOT integrity-clean (e.g. unmapped sources → orphan defs) and the
    caller must not treat it as converted. Idempotent on an already-clean doc.

    This wraps the SAME deterministic core (`renumber_footnotes`, `normalize_source_entry`,
    `check_doc_citation_integrity`) the T-04 graph node uses — no duplicate reformat logic.
    """
    if _FOOTNOTE_DEF_RE.search(text):
        work = _normalize_existing_defs(text)
    else:
        work = _convert_bullet_sources_to_defs(text)

    if map_refs is not None:
        work = map_refs(work)

    issues: list[str] = []
    try:
        work = renumber_footnotes(work)
    except CitationFormatError as exc:
        issues.append(str(exc))
    issues.extend(check_doc_citation_integrity(work))
    return work, issues


def citation_format_node(state: ResearchState) -> dict:
    """Graph node (D9-b / TASK-0 T-03): deterministically bring the body to the
    TASK-0 footnote format, then renumber to document order.

    Runs at generation time between ``verify_and_remediate`` and the TASK-0
    enforcement gate. Two passes:

    1. **Convert (TASK-0 T-02):** when the body has tier tags + inline URLs but NO
       ``[^`` footnotes (the synthesis under-emit case), rewrite inline-URL
       ``[VERIFIABLE]`` claims to ``[VERIFIABLE][^N]`` + an APA ``## Sources`` block via
       :func:`convert_inline_urls_to_footnotes`. Deterministic + idempotent: a doc that
       already has ``[^`` footnotes (incl. a partial doc with one inline straggler) skips
       the convert — the straggler is left for the enforcement gate (D3=(b), F-3). On
       ``--refine`` of a legacy off-standard doc (no ``[^``) the convert fires; once
       footnoted it no-ops.
    2. **Renumber (D4):** contiguous ascending footnotes in document order.

    Best-effort by design: on a :class:`CitationFormatError` (orphan ref/def from the
    model) it logs and leaves the body unchanged for the enforcement gate to flag — the
    deterministic *function* fails loud, the node does not crash the run. No-op in smoke
    mode or when there is nothing to convert and no footnotes to renumber.
    """
    if state.get("smoke_mode"):
        return {}
    body = state.get("merged_report") or state.get("claude_findings") or ""
    if not body:
        return {}
    work = convert_inline_urls_to_footnotes(body)  # no-op unless inline-URL + no [^
    if "[^" not in work:
        return {}  # nothing footnoted and nothing convertible — parity no-op
    work = reconcile_footnote_urls(
        work,
        state.get("provenance_ledger") or [],
        fetched_sources=state.get("fetched_sources") or [],
        validated_urls=state.get("validated_urls") or {},
    )
    try:
        work = renumber_footnotes(work)
    except CitationFormatError as exc:
        log.warning("citation_format_skipped", error=str(exc))
        if work == body:
            return {}
        return {"merged_report": work, "claude_findings": work}
    if work == body:
        return {}
    log.info("citation_format_applied", converted=bool("[^" not in body))
    return {"merged_report": work, "claude_findings": work}
