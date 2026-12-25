"""Research provenance ledger.

A structured, out-of-band record tying each claim to the verbatim quote from the
fetched source that supports it, plus an NLI/LLM verdict. The ledger lives in
``ResearchState`` and is **never passed to any prose summarizer or truncator**
(the T-03 no-input invariant), so verified-fact provenance survives compression.
Across ``--refine`` runs it persists to a git-tracked ``<doc>.provenance.jsonl``
sidecar with content-hash keying (D7).

This module owns the entry schema, the content-hash identity, and the dedup
reducer used by ``ResearchState.provenance_ledger``. Capture (T-02), claim→quote
extraction (T-04), validation (T-05), and cross-run persistence (T-08) build on
these primitives.
"""

from __future__ import annotations

import hashlib
import re

from typing_extensions import TypedDict

from aido.research.tier_tags import VERIFIABLE

# Verdicts a validated entry can carry. Mirrors the citation-validator vocabulary
# (haiku_classify) after the NLI label-mapping layer in T-05.
VERDICT_SUPPORTED = "SUPPORTED"
VERDICT_PLAUSIBLE = "PLAUSIBLE"
VERDICT_UNVERIFIABLE = "UNVERIFIABLE"
VERDICT_CONTRADICTED = "CONTRADICTED"
VALID_VERDICTS = frozenset(
    {VERDICT_SUPPORTED, VERDICT_PLAUSIBLE, VERDICT_UNVERIFIABLE, VERDICT_CONTRADICTED}
)


class ProvenanceEntry(TypedDict, total=False):
    """One claim→quote→verdict record (D7 schema).

    Fields fill in across pipeline stages, so all are optional:
      - T-04 (extraction): ``claim``, ``source_url``, ``verbatim_quote``, ``claim_hash``
      - T-05 (validation):  ``verdict``, ``model``
      - T-08 (persistence): ``first_seen_commit``, ``last_seen_commit``, ``dropped_commit``
    """

    claim_hash: str  # sha256(normalize(claim) + source_url + verbatim_quote)
    claim: str
    source_url: str
    verbatim_quote: str
    verdict: str  # one of VALID_VERDICTS
    model: str  # validator model that produced the verdict
    first_seen_commit: str  # git commit at first validation
    last_seen_commit: str  # git commit at most recent reconcile where still active
    dropped_commit: str  # git commit when the claim left the doc body ("" while active)


_WS_RE = re.compile(r"\s+")
_MD_RE = re.compile(r"[*_`#>\[\]()]")


def normalize_claim(text: str) -> str:
    """Normalize claim text for content-hash identity.

    Lowercase + collapse whitespace + strip common markdown punctuation. Two
    claims that differ only in formatting/casing hash to the same key (so their
    verdict carries forward, no re-validation — the D7 token saving); a genuine
    reword changes the hash and is re-validated.
    """
    if not text:
        return ""
    stripped = _MD_RE.sub("", text)
    collapsed = _WS_RE.sub(" ", stripped)
    return collapsed.strip().lower()


def make_claim_hash(claim: str, source_url: str, verbatim_quote: str) -> str:
    """Content-hash identity for a ledger entry (D7).

    Keyed on normalized claim + source URL + verbatim quote, so the entry is
    stable while all three are unchanged and changes when the evidence changes.
    """
    basis = "\x00".join(
        (
            normalize_claim(claim),
            (source_url or "").strip(),
            (verbatim_quote or "").strip(),
        )
    )
    return hashlib.sha256(basis.encode("utf-8")).hexdigest()


def _merge_entry(left: ProvenanceEntry, right: ProvenanceEntry) -> ProvenanceEntry:
    """Field-merge two entries sharing a ``claim_hash``.

    Right (newer) wins for non-empty fields; ``first_seen_commit`` keeps the
    earliest known value so version history is not lost on re-capture.
    """
    merged: dict = dict(left)
    for key, value in right.items():
        if value not in (None, ""):
            merged[key] = value
    left_first = left.get("first_seen_commit")
    if left_first:
        merged["first_seen_commit"] = left_first
    return merged  # type: ignore[return-value]


def dedup_ledger(entries: list[ProvenanceEntry]) -> list[ProvenanceEntry]:
    """Collapse entries sharing a ``claim_hash`` (order-preserving, field-merged).

    Entries without a ``claim_hash`` (not yet extracted) are kept as-is — they
    cannot be deduplicated until they have an identity.
    """
    by_hash: dict[str, ProvenanceEntry] = {}
    order: list[str] = []
    nohash_count = 0
    for entry in entries:
        digest = entry.get("claim_hash")
        if not digest:
            key = f"__nohash__{nohash_count}"
            nohash_count += 1
            by_hash[key] = entry
            order.append(key)
            continue
        if digest in by_hash:
            by_hash[digest] = _merge_entry(by_hash[digest], entry)
        else:
            by_hash[digest] = entry
            order.append(digest)
    return [by_hash[key] for key in order]


def merge_provenance(left: list, right: list) -> list:
    """LangGraph reducer for ``ResearchState.provenance_ledger``.

    Concatenates parallel-node contributions then dedups by ``claim_hash`` —
    the same claim captured/validated by two workers collapses to one entry
    (field-merged). Mirrors ``state._merge_lists`` but with content-hash dedup.
    """
    return dedup_ledger((left or []) + (right or []))


def _truncate(text: str, limit: int) -> str:
    text = (text or "").strip().replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def format_synthesis_provenance_block(
    ledger: list, *, max_entries: int = 40, validated_urls: dict | None = None
) -> str:
    """Authoritative validated-provenance block for the synthesis prompt (T-07/T-4).

    Lists each validated claim with its verdict, source URL, and supporting quote.
    Synthesis tags SUPPORTED claims ``[VERIFIABLE]`` and must not downgrade
    them; CONTRADICTED claims are surfaced honestly. When ``validated_urls`` (T-3
    live-validation records) is supplied, each entry is annotated with whether its
    URL was confirmed live this run, so synthesis only treats live-backed claims
    as facts. Returns "" when empty.
    """
    # Validated AND still active this run — exclude entries dropped from prior runs.
    entries = [e for e in (ledger or []) if e.get("verdict") and not e.get("dropped_commit")]
    if not entries:
        return ""
    validated = validated_urls or {}
    lines = [
        "## Fetched + Verified Provenance (authoritative — do not downgrade)",
        "",
        "These claims were checked in-session against sources actually fetched this run",
        "(quote→claim entailment via NLI/LLM). Treat this as authoritative:",
        "- Tag claims matching a SUPPORTED entry `[VERIFIABLE]` — do NOT downgrade",
        "  them to `[INFERENCE]` on the grounds that they were 'not fetched'.",
        "- Surface CONTRADICTED entries honestly (do not present them as fact).",
        "- Only URLs marked (live ✓) below were confirmed reachable this run; do not",
        "  tag a claim `[VERIFIABLE]` against a URL not listed here.",
        "",
    ]
    for entry in entries[:max_entries]:
        verdict = entry.get("verdict", "")
        claim = _truncate(entry.get("claim", ""), 200)
        url = entry.get("source_url", "")
        quote = _truncate(entry.get("verbatim_quote", ""), 200)
        live = " (live ✓)" if validated.get(url, {}).get("validated_live") else ""
        lines.append(f'- [{verdict}] "{claim}" — {url}{live}\n  quote: "{quote}"')
    return "\n".join(lines)


def _md_cell(text: str, limit: int = 200) -> str:
    """Escape a value for a single markdown table cell."""
    return _truncate(text, limit).replace("|", "\\|")


def render_provenance_appendix(ledger: list, sidecar_href: str, *, max_rows: int = 200) -> str:
    """Render the validated ledger into the appendix_provenance region content (T-09).

    A claim → verdict/tag → source → quote table, preceded by a hyperlink to the
    full machine-readable ``<doc>.provenance.jsonl`` sidecar (D7 — always linked
    when a sidecar exists). SUPPORTED entries render the ``[VERIFIABLE]`` tag.
    """
    lines = [
        "## Appendix: Provenance Ledger",
        "",
        f"Full machine-readable ledger: [{sidecar_href}]({sidecar_href})",
        "",
    ]
    # Active validated entries (dropped-from-prior-run history lives in the sidecar).
    validated = [e for e in (ledger or []) if e.get("verdict") and not e.get("dropped_commit")]
    if not validated:
        lines.append("(no validated provenance entries this run)")
        return "\n".join(lines)
    lines.append("| Verdict | Claim | Source | Quote |")
    lines.append("|---|---|---|---|")
    for entry in validated[:max_rows]:
        verdict = entry.get("verdict", "")
        tag = VERIFIABLE if verdict == VERDICT_SUPPORTED else f"[{verdict}]"
        claim = _md_cell(entry.get("claim", ""))
        url = entry.get("source_url", "")
        quote = _md_cell(entry.get("verbatim_quote", ""), 160)
        lines.append(f"| {tag} | {claim} | {url} | {quote} |")
    return "\n".join(lines)


def format_critic_sources_block(fetched_sources: list, *, max_entries: int = 40) -> str:
    """Fetched-source block for critic prompts (T-07 / AD-2).

    Lists the URLs actually fetched + extracted this session. Critics must NOT
    challenge whether these were retrieved (the ledger settles that); they should
    scrutinize whether the content substantiates the claims. Returns "" when empty.
    """
    ok = [s for s in (fetched_sources or []) if s.get("extraction_ok") and s.get("url")]
    if not ok:
        return ""
    lines = [
        "## Sources Fetched In-Session (authoritative retrieval record)",
        "",
        "These URLs were actually fetched and their content extracted this session.",
        "Do NOT challenge whether they were retrieved or call them 'not live-fetched' —",
        "that is settled. Instead scrutinize whether their content genuinely supports",
        "the draft's claims (accuracy, over-reach, misread sources).",
        "",
    ]
    for src in ok[:max_entries]:
        url = src.get("url", "")
        title = _truncate(src.get("title", ""), 120)
        excerpt = _truncate(src.get("text", ""), 200)
        suffix = f" ({title})" if title else ""
        lines.append(f'- {url}{suffix}\n  excerpt: "{excerpt}"')
    return "\n".join(lines)
