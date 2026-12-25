"""Regression tests for TASK-0 defects 2 and 3 on the --refine path."""

from __future__ import annotations

import httpx

from aido.doc_contract import merge_region_bodies
from aido.nodes.citation_enforcement import (
    ISSUE_NOT_IN_PROVENANCE,
    check_citations,
    classify_and_tag_node,
)
from aido.research.citation_classify import (
    CLASS_DEAD,
    CLASS_FETCH_ERROR,
    CLASS_HALLUCINATED,
    CLASS_TRANSIENT,
    TAG_DEAD,
    TAG_HALLUCINATED,
    TAG_TRANSIENT,
    classify_cited_unfetched,
    classify_url,
)
from aido.research.provenance_validate_url import (
    ERR_CONNECT,
    ERR_DNS,
    _classify_exception,
)


def test_refine_merge_remaps_colliding_new_footnote_numbers_and_preserves_prior_sources():
    existing = (
        "## Prior Findings\n"
        "- Academic finding A [VERIFIABLE][^1].\n"
        "- Shared finding B [VERIFIABLE][^2].\n\n"
        "## Sources\n"
        "[^1]: Old Academic Paper A (2025). https://old-a.example/paper. Accessed 2026-07-01.\n"
        "[^2]: Shared Paper B (2025). https://shared-b.example/paper. Accessed 2026-07-01.\n"
    )
    new = (
        "## Refine Findings\n"
        "- Brand new finding X [VERIFIABLE][^1].\n"
        "- Refined shared finding B [VERIFIABLE][^2].\n\n"
        "## Sources\n"
        "[^1]: New Source X (2026). https://new-x.example/post. Accessed 2026-07-09.\n"
        "[^2]: Shared Paper B (2025). https://shared-b.example/paper. Accessed 2026-07-09.\n"
    )

    merged = merge_region_bodies(existing, new)

    assert "- Academic finding A [VERIFIABLE][^1]." in merged
    assert "- Brand new finding X [VERIFIABLE][^3]." in merged
    assert "- Refined shared finding B [VERIFIABLE][^2]." in merged
    assert "[^1]: Old Academic Paper A (2025). https://old-a.example/paper." in merged
    assert "[^2]: Shared Paper B (2025). https://shared-b.example/paper." in merged
    assert "[^3]: New Source X (2026). https://new-x.example/post." in merged
    assert merged.count("[^1]:") == 1
    assert merged.count("[^2]:") == 1
    assert merged.count("[^3]:") == 1


def test_refine_merge_reuses_existing_label_and_avoids_chained_double_remap():
    existing = (
        "## Section One\n"
        "- Claim A [^1] and claim B [^2].\n\n"
        "## Sources\n"
        "[^1]: Paper A. https://a.example/1\n"
        "[^2]: Paper B. https://b.example/2\n"
    )
    new = (
        "## Section Two\n"
        "- Re-cited B [^1] and brand new C [^2].\n\n"
        "## Sources\n"
        "[^1]: Paper B. https://b.example/2\n"
        "[^2]: Paper C. https://c.example/3\n"
    )

    merged = merge_region_bodies(existing, new)

    assert "- Claim A [^1] and claim B [^2]." in merged
    assert "- Re-cited B [^2] and brand new C [^3]." in merged
    assert "[^1]: Paper A. https://a.example/1" in merged
    assert "[^2]: Paper B. https://b.example/2" in merged
    assert "[^3]: Paper C. https://c.example/3" in merged
    assert merged.count("[^1]:") == 1
    assert merged.count("[^2]:") == 1
    assert merged.count("[^3]:") == 1


def test_refine_merge_does_not_remap_code_spans_or_fenced_blocks():
    existing = (
        "## Prior\n- Prior claim [^1].\n\n## Sources\n[^1]: Prior Source. https://prior.example/1\n"
    )
    new = (
        "## Added\n"
        "- Real claim [^1] and literal syntax `[^1]`.\n\n"
        "```markdown\n"
        "Example [^1]\n"
        "[^1]: Example def\n"
        "```\n\n"
        "## Sources\n"
        "[^1]: Added Source. https://added.example/2\n"
    )

    merged = merge_region_bodies(existing, new)

    assert "- Real claim [^2] and literal syntax `[^1]`." in merged
    assert "Example [^1]\n[^1]: Example def" in merged
    assert "[^1]: Prior Source. https://prior.example/1" in merged
    assert "[^2]: Added Source. https://added.example/2" in merged


def test_temporary_dns_resolution_failure_is_transient_not_hallucinated():
    temp_err = httpx.ConnectError("[Errno -3] Temporary failure in name resolution")
    assert _classify_exception(temp_err) == ERR_CONNECT

    gai_temp = RuntimeError("getaddrinfo failed: Temporary failure in name resolution")
    assert _classify_exception(gai_temp) == ERR_CONNECT

    nxdomain = httpx.ConnectError("[Errno -2] Name or service not known")
    assert _classify_exception(nxdomain) == ERR_DNS

    url_verdict = classify_url(0, _classify_exception(temp_err))
    assert url_verdict["classification"] == CLASS_TRANSIENT
    assert url_verdict["downgrade"] is False

    unfetched_verdict = classify_cited_unfetched(0, _classify_exception(temp_err))
    assert unfetched_verdict["classification"] == CLASS_FETCH_ERROR
    assert unfetched_verdict["tag"] != TAG_HALLUCINATED


def test_apa_footnote_trailing_period_stripped_for_ledger_and_validation():
    url = "https://arxiv.org/abs/2501.12345"
    body = (
        "## Findings\n"
        "- Verified benchmark claim [VERIFIABLE][^1].\n\n"
        "## Sources\n"
        f"[^1]: Smith et al. (2025). Paper title. {url}. Accessed 2026-07-08.\n"
    )
    ledger = [{"source_url": url, "verdict": "SUPPORTED", "claim": "benchmark"}]
    validated = {url: {"http_status": 200, "validated_live": True, "error_kind": ""}}

    assert check_citations(body, ledger, validated) == []


def test_refine_prior_verified_citation_unreachable_in_session_is_not_stamped_fabricated():
    prior_url = "https://journal.example/verified-paper"
    dead_url = "https://journal.example/removed-paper"
    fresh_fake_url = "https://nonexistent.invalid/made-up"

    prior_claim = "- Prior verified claim [VERIFIABLE][^1]."
    dead_claim = "- Actually deleted source [VERIFIABLE][^2]."
    fresh_claim = "- Newly invented claim [VERIFIABLE][^3]."

    body = (
        "## Findings\n"
        f"{prior_claim}\n"
        f"{dead_claim}\n"
        f"{fresh_claim}\n\n"
        "## Sources\n"
        f'[^1]: Author (2025). Real study. {prior_url}. Accessed 2026-07-08. "Exact quote."\n'
        f"[^2]: Author (2024). Deleted page. {dead_url}. Accessed 2026-07-01.\n"
        f"[^3]: Unverified link. {fresh_fake_url}\n"
    )
    state = {
        "refine_mode": True,
        "merged_report": body,
        "citation_violations": [
            {
                "claim": prior_claim,
                "footnote": "[^1]",
                "issue_type": ISSUE_NOT_IN_PROVENANCE,
                "url": prior_url,
            },
            {
                "claim": dead_claim,
                "footnote": "[^2]",
                "issue_type": ISSUE_NOT_IN_PROVENANCE,
                "url": dead_url,
            },
            {
                "claim": fresh_claim,
                "footnote": "[^3]",
                "issue_type": ISSUE_NOT_IN_PROVENANCE,
                "url": fresh_fake_url,
            },
        ],
        "validated_urls": {
            prior_url: {"http_status": 0, "error_kind": ERR_DNS, "validated_live": False},
            dead_url: {"http_status": 404, "error_kind": "", "validated_live": False},
            fresh_fake_url: {"http_status": 0, "error_kind": ERR_DNS, "validated_live": False},
        },
        "research_config": {},
    }

    out = classify_and_tag_node(state)
    updated = out["merged_report"]
    by_url = {d["url"]: d for d in out["citation_downgrades"]}

    assert by_url[prior_url]["classification"] == CLASS_TRANSIENT
    assert by_url[prior_url]["downgrade"] is False
    assert f"{prior_claim} {TAG_TRANSIENT}" in updated
    assert f"- Prior verified claim {TAG_HALLUCINATED}" not in updated

    assert by_url[dead_url]["classification"] == CLASS_DEAD
    assert by_url[dead_url]["downgrade"] is True
    assert f"- Actually deleted source {TAG_DEAD}[^2]." in updated

    assert by_url[fresh_fake_url]["classification"] == CLASS_HALLUCINATED
    assert by_url[fresh_fake_url]["downgrade"] is True
    assert f"- Newly invented claim {TAG_HALLUCINATED}[^3]." in updated
