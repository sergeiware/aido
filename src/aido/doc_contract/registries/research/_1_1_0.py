"""Research doc schema, version 1.1.0 (TASK-0 provenance ledger).

Adds one region to research-1.0.0:
- appendix_provenance — REPLACEABLE. Holds the validated provenance ledger
  (claim → source_url → verbatim_quote → verdict/tag) plus a hyperlink to the
  ``<doc>.provenance.jsonl`` sidecar. Rendered fresh from the ledger at each
  commit (T-09), so REPLACEABLE — it reflects the current validated state.
  Positioned after appendix_research_prompt, before run_history.

All other regions are unchanged from 1.0.0. A 1.0.0 doc remains valid under its
own version; ``aido migrate-doc`` upgrades a 1.0.0 doc to 1.1.0 by inserting the
new region (see cli_doc_contract._upgrade_research_to_1_1_0).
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
