"""Provenance ledger graph nodes.

- ``provenance_extraction_node`` (T-04): claim→quote extraction from fetched
  sources, with the anti-fabrication quote-presence guard.
- ``provenance_validation_node`` (T-05): quote→claim entailment via the existing
  NLI / haiku_classify engine, writing a verdict per entry.

Both write into ``ResearchState.provenance_ledger`` (the merge_provenance reducer
dedups by claim_hash). They are no-ops when provenance is disabled or there is
nothing to process, so they are safe to wire unconditionally into the graph.
"""

from __future__ import annotations

import re

import structlog

from aido.nodes.common import _retry_claude_call
from aido.prompts import load_prompt
from aido.research.backends import make_backend
from aido.research.provenance_extract import (
    build_sources_block,
    parse_extraction_response,
    sources_by_url,
)
from aido.research.provenance_haiku import make_haiku_classifier
from aido.research.provenance_sidecar import current_commit, load_sidecar, reconcile
from aido.research.provenance_validate import (
    MODEL_UNAVAILABLE,
    validate_entry,
)
from aido.research_config import ResearchConfig

log = structlog.get_logger("aido.nodes.provenance")

_URL_RE = re.compile(r"https?://[^\s)\]>\"']+")


class _RobertaErrorResult:
    """Duck-typed NLI result that always reports ERROR.

    Used as the ``classify_fn`` when the local roberta engine is entirely
    unavailable because its dependencies are absent, so
    ``validate_entry`` falls through to the backend-routed haiku fallback instead
    of crashing on a ``None`` classifier.
    """

    label = "ERROR"
    score = 0.0


def _roberta_unavailable(_premise: str, _hypothesis: str) -> _RobertaErrorResult:
    return _RobertaErrorResult()


def _surfaced_urls(state: dict) -> list[str]:
    """URLs surfaced by retrieval, order-preserving.

    Two sources: (1) URLs mentioned inline in worker findings/draft, and
    (2) TASK-0: URLs harvested from native server-side web_search results
    (``surfaced_search_urls``), which never appear as inline text in the draft —
    so without (2) a native-mode run surfaces 0 URLs despite N searches.
    """
    text = "\n".join(
        state.get(k) or ""
        for k in ("researcher_draft", "claude_findings", "gemini_findings", "merged_report")
    )
    seen: set[str] = set()
    urls = [u for u in _URL_RE.findall(text) if not (u in seen or seen.add(u))]
    for entry in state.get("surfaced_search_urls", []) or []:
        u = entry.get("url") if isinstance(entry, dict) else entry
        if isinstance(u, str) and u and not (u in seen or seen.add(u)):
            urls.append(u)
    return urls


def provenance_fetch_node(state: dict) -> dict:
    """T-3 / D3 (b): fetch search-surfaced sources into provenance + live-validate.

    The OQ1 root cause was *fetch coverage* — the synthesizer cited sources that
    were search-surfaced but never ``web_fetch``'d into the ledger. This node, the
    layer that owns retrieval I/O, fetches every surfaced URL not already captured
    and live-validates each URL (TASK-0 D7), recording the result in
    ``validated_urls`` so a URL-less / dead source can never back a
    ``[VERIFIABLE]``. No-op in smoke mode, when provenance is disabled, or
    when there is nothing surfaced. Bounded by ``provenance.max_claims``.
    """
    if state.get("smoke_mode"):
        return {}
    config = ResearchConfig.from_dict(state.get("research_config", {}))
    pcfg = config.provenance
    cecfg = config.citation_enforcement
    if not pcfg.enabled:
        return {}

    fetched = state.get("fetched_sources", []) or []
    already = {s.get("url", "") for s in fetched if s.get("url")}
    surfaced = _surfaced_urls(state)
    # TASK-0 T-04: back-fill ALL surfaced URLs (native + decoupled). max_backfill_urls
    # is an extreme-runaway ceiling, not the everyday cap max_claims — when it bites we
    # warn loudly (never silently truncate) so the truncation is followed up.
    candidates = [u for u in surfaced if u not in already]
    cap = pcfg.max_backfill_urls
    if len(candidates) > cap:
        log.warning(
            "provenance_backfill_cap_exceeded",
            surfaced=len(candidates),
            cap=cap,
            dropped=len(candidates) - cap,
            msg=(
                "surfaced URL count exceeds the extreme-runaway back-fill ceiling — "
                "capping; some cited sources will not reach the ledger this run (follow up)"
            ),
        )
    to_fetch = candidates[:cap]

    new_sources: list = []
    validated: dict = {}
    if to_fetch:
        from aido.research.web_fetch import fetch_and_extract_doc

        for url in to_fetch:
            try:
                result = fetch_and_extract_doc(url, config.web_fetch.__dict__)
            except Exception as exc:  # noqa: BLE001 — recorded, never crashes the run
                log.warning("provenance_fetch_error", url=url, error=str(exc))
                continue
            text = (result.text or "")[:50_000]
            new_sources.append(
                {
                    "url": url,
                    "title": result.title,
                    "char_count": len(text),
                    "extractor_name": result.extractor_name,
                    "text": text,
                    "extraction_ok": result.extraction_ok,
                    "failure_reason": result.failure_reason,
                }
            )
            log.info(
                "retrieval_fetch_captured",
                url=url,
                extraction_ok=result.extraction_ok,
                chars=len(text),
            )

    # Live-validate every URL we know about this run (surfaced + already-fetched).
    if cecfg.validate_urls:
        from aido.research.provenance_validate_url import validate_url_live

        for url in {*already, *surfaced}:
            validated[url] = validate_url_live(url, timeout_s=cecfg.url_validate_timeout_s)

    live_count = sum(1 for v in validated.values() if v.get("validated_live"))
    log.info(
        "retrieval_coverage_summary",
        surfaced=len(surfaced),
        already_fetched=len(already),
        newly_fetched=len(new_sources),
        validated=len(validated),
        validated_live=live_count,
    )
    out: dict = {}
    if new_sources:
        out["fetched_sources"] = new_sources
    if validated:
        out["validated_urls"] = validated
    return out


def _load_nli():
    """Load the packaged NLI functions, degrading when their dependencies are absent."""
    try:
        from aido.citation_validator.nli import classify, haiku_classify

        return classify, haiku_classify
    except Exception as exc:  # noqa: BLE001
        log.warning("provenance_nli_unavailable", error=str(exc))
        return None, None


def _findings_text(state: dict) -> str:
    """Combined worker findings the claims are extracted from."""
    parts = [
        state.get("researcher_draft") or state.get("claude_findings") or "",
        state.get("gemini_findings") or "",
    ]
    return "\n\n".join(p for p in parts if p.strip())


def provenance_extraction_node(state: dict) -> dict:
    """T-04: extract claim→quote provenance entries from fetched sources.

    Reads ``fetched_sources`` (T-02) + worker findings; produces guarded
    ``{claim, source_url, verbatim_quote, claim_hash}`` entries. Returns them
    under ``provenance_ledger`` (reducer merges). No-op when disabled / empty.
    """
    config = ResearchConfig.from_dict(state.get("research_config", {}))
    pcfg = config.provenance
    if not pcfg.enabled:
        return {}

    fetched_sources = state.get("fetched_sources", []) or []
    url_text = sources_by_url(fetched_sources)
    findings = _findings_text(state)
    if not url_text or not findings.strip():
        log.info(
            "provenance_extraction_skipped", sources=len(url_text), has_findings=bool(findings)
        )
        return {}

    prompt = load_prompt(
        "provenance_extract",
        findings=findings[:16000],
        sources=build_sources_block(fetched_sources),
        max_claims=pcfg.max_claims,
    )

    response = _retry_claude_call(
        pcfg.extraction_model,
        prompt,
        node_name="provenance_extraction",
        retries=1,
        timeout_s=120,
        max_turns=1,
        effort="low",
        backend=make_backend(config.backend),
    )

    if not (response.success and response.content):
        log.warning("provenance_extraction_no_output")
        return {}

    entries = parse_extraction_response(
        response.content,
        url_text,
        min_quote_chars=pcfg.min_quote_chars,
    )[: pcfg.max_claims]
    # T-1: per-source coverage — which fetched URLs reached the ledger.
    ledger_urls = {e.get("source_url", "") for e in entries if e.get("source_url")}
    for url in url_text:
        log.info("retrieval_in_provenance", url=url, reached_provenance=url in ledger_urls)
    log.info(
        "provenance_extraction_complete",
        extracted=len(entries),
        fetched_sources=len(url_text),
        distinct_ledger_urls=len(ledger_urls),
    )
    return {"provenance_ledger": entries}


def provenance_reconcile_node(state: dict) -> dict:
    """T-08 / D7: reconcile freshly-extracted entries against the sidecar.

    Runs after extraction (T-04), before validation (T-05). Loads the prior
    ``<doc>.provenance.jsonl``; carries forward verdicts for unchanged claims
    (no re-validation — the token saving), stamps new claims for validation, and
    marks dropped prior claims (kept for history). Returns the reconciled entries
    under ``provenance_ledger`` (the reducer field-merges carried verdicts onto
    the matching extracted entries; dropped entries are appended). No-op when
    disabled, when there's no ``report_path`` (no sidecar to reconcile against),
    or when nothing was extracted.
    """
    config = ResearchConfig.from_dict(state.get("research_config", {}))
    if not config.provenance.enabled:
        return {}

    report_path = state.get("report_path", "")
    active = state.get("provenance_ledger", []) or []
    if not report_path or not active:
        return {}

    prior = load_sidecar(report_path)
    commit = current_commit(report_path)
    result = reconcile(prior, active, commit=commit)
    merged = result["carried"] + result["to_validate"] + result["dropped"]
    log.info(
        "provenance_reconcile_complete",
        carried=len(result["carried"]),
        to_validate=len(result["to_validate"]),
        dropped=len(result["dropped"]),
    )
    return {"provenance_ledger": merged}


def provenance_validation_node(state: dict) -> dict:
    """T-05 / D6: validate ledger entries by quote→claim entailment.

    Runs the existing NLI engine (haiku fallback) on each entry that lacks a
    verdict and writes ``verdict`` + ``model``. Returns the validated entries
    under ``provenance_ledger`` (the merge_provenance reducer fills the verdict
    into the matching claim_hash). No-op when disabled / nothing to validate.

    If the NLI engine is unavailable, entries default to UNVERIFIABLE (a
    conservative verdict that never promotes to ``[VERIFIABLE]``) — logged,
    not silent.
    """
    config = ResearchConfig.from_dict(state.get("research_config", {}))
    pcfg = config.provenance
    if not pcfg.enabled:
        return {}

    ledger = state.get("provenance_ledger", []) or []
    pending = [e for e in ledger if not e.get("verdict")]
    if not pending:
        return {}

    # Local roberta NLI is the preferred engine; when it is unimportable (deps
    # absent, e.g. a host without transformers), fall through to the backend-routed haiku
    # fallback via an ERROR-reporting stub instead of giving up.
    classify_fn, _legacy_haiku = _load_nli()
    if classify_fn is None:
        log.warning("provenance_nli_classify_stub", reason="roberta_unimportable")
        classify_fn = _roberta_unavailable

    # TASK-0: the haiku fallback routes through aido's backend abstraction
    # (Foundry serves Haiku where there is no direct Anthropic key), NOT the
    # script's direct-API haiku_classify. A backend failure raises (surfaced),
    # and validate_entry records it honestly as model=nli-unavailable.
    haiku_fn = (
        make_haiku_classifier(make_backend(config.backend), pcfg.nli_haiku_model)
        if pcfg.haiku_fallback
        else None
    )

    validated = [
        validate_entry(
            entry,
            classify_fn=classify_fn,
            haiku_fn=haiku_fn,
            pass_threshold=pcfg.nli_pass_threshold,
            haiku_fallback=pcfg.haiku_fallback,
        )
        for entry in pending
    ]
    verdicts: dict = {}
    for entry in validated:
        verdicts[entry["verdict"]] = verdicts.get(entry["verdict"], 0) + 1
    degraded = sum(1 for e in validated if e.get("model") == MODEL_UNAVAILABLE)
    log.info(
        "provenance_validation_complete",
        validated=len(validated),
        verdicts=verdicts,
        degraded=degraded,
    )
    return {"provenance_ledger": validated}
