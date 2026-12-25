"""Research doc schema, version 1.2.0 (TASK-0 citation-formatting standard).

The region *schema* is identical to research-1.1.0 — the TASK-0 change is a
*content* convention inside the existing ``body`` region (the ``## Sources``
section moves from a bullet list to APA GFM footnote definitions ``[^N]:`` that
are referenced inline from claims via ``[VERIFIABLE][^N]``, with short confidence
tiers). No region was added, removed, or had its kind changed, so a 1.1.0 doc
remains structurally valid; ``aido citations reformat`` migrates the Sources
*content* in place.

All regions unchanged from 1.1.0 (see ``_1_1_0.py``).
"""

from __future__ import annotations

from aido.doc_contract.region_registry import ModeDependentKind, RegionKind, RegionRegistry

REGISTRY = RegionRegistry(
    doc_kind="research",
    regions={
        "context": RegionKind.IMMUTABLE,
        "body": RegionKind.REPLACEABLE,
        "ambiguous_items": RegionKind.REPLACEABLE,
        "appendix_research_prompt": ModeDependentKind(
            default=RegionKind.IMMUTABLE,
            modes={"draft": RegionKind.REPLACEABLE},
        ),
        "prompt_draft": RegionKind.REPLACEABLE,
        "appendix_provenance": RegionKind.REPLACEABLE,  # TASK-0
        "run_history": RegionKind.APPEND_ONLY,
    },
)
