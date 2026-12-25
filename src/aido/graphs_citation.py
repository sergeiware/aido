"""Citation validation as a first-class LangGraph graph.

Standalone graph callable via `aido validate <path>` and composable into other
graphs via importable node wrappers.

Graph topology:
    START → precheck_node ──(has citations)──→ validation_node → resolution_node
                          └──(no citations)──→ END
    resolution_node → write_node (only when patch_mode=True) → END
    resolution_node → END (default: report only)

Importable node wrappers for parent graph composition:
    precheck_node, validation_node, resolution_node, write_node
"""

from __future__ import annotations

import structlog
from langgraph.graph import END, START, StateGraph

from aido.research.citation_precheck import has_research_citations
from aido.research.nodes.citation import citation_resolution_node, citation_validation_node
from aido.state import CitationValidationMixin

log = structlog.get_logger()


# ---------------------------------------------------------------------------
# Node wrappers — importable for composition into parent graphs
# ---------------------------------------------------------------------------


def precheck_node(state: CitationValidationMixin) -> dict:
    """Check whether the document contains any research citations.

    Sets citation_skipped=True and routes to END when no citations are found.
    Reads doc_text from state.
    """
    text = state.get("doc_text", "")
    if not text:
        doc_path = state.get("doc_path", "")
        if doc_path:
            try:
                with open(doc_path, encoding="utf-8") as f:
                    text = f.read()
            except OSError as exc:
                log.warning("citation_precheck", msg=f"Cannot read {doc_path}: {exc}")
    has_citations = has_research_citations(text)
    if not has_citations:
        log.info("citation_precheck", msg="No research citations found — skipping validation")
    return {"doc_text": text, "citation_skipped": not has_citations}


def _route_after_precheck(state: CitationValidationMixin) -> str:
    if state.get("citation_skipped"):
        return END
    return "validation_node"


def validation_node(state: CitationValidationMixin) -> dict:
    """Run citation validation on doc_text, write citation_report to state."""
    text = state.get("doc_text", "")
    no_llm = state.get("no_llm", False)
    log.info("citation_validation", msg=f"Validating {len(text)} chars of text...")
    report = citation_validation_node(text, no_llm=no_llm)
    passes = sum(1 for c in report.get("citations", []) if c.get("status") == "PASS")
    fails = sum(1 for c in report.get("citations", []) if c.get("status") == "FAIL")
    nli_issues = sum(1 for c in report.get("citations", []) if c.get("status") == "NLI")
    log.info(
        "citation_validation",
        msg=f"Validation complete: {passes}P {fails}F {nli_issues}NLI",
    )
    return {"citation_report": report}


def resolution_node(state: CitationValidationMixin) -> dict:
    """Patch FAIL/NLI citations in doc_text, write resolved_text to state."""
    text = state.get("doc_text", "")
    report = state.get("citation_report", {})
    model = state.get("resolution_model", "haiku")
    resolved = citation_resolution_node(text, report, model)
    return {"resolved_text": resolved}


def _route_after_resolution(state: CitationValidationMixin) -> str:
    if state.get("patch_mode"):
        return "write_node"
    return END


def write_node(state: CitationValidationMixin) -> dict:
    """Write resolved_text back to doc_path (only active in --patch mode)."""
    doc_path = state.get("doc_path", "")
    resolved = state.get("resolved_text", "")
    if not doc_path:
        log.warning("citation_write", msg="write_node active but doc_path not set — skipping write")
        return {}
    if not resolved:
        log.warning("citation_write", msg="resolved_text empty — skipping write")
        return {}
    try:
        with open(doc_path, "w", encoding="utf-8") as f:
            f.write(resolved)
        log.info("citation_write", msg=f"Patched document written to {doc_path}")
    except OSError as exc:
        log.error("citation_write", msg=f"Failed to write {doc_path}: {exc}")
    return {}


# ---------------------------------------------------------------------------
# Standalone graph
# ---------------------------------------------------------------------------


def build_citation_validation_graph():
    """Build and compile the citation validation graph.

    Input state keys:
        doc_path (str): Path to the document to validate.
        doc_text (str, optional): Pre-loaded text (skips file read if provided).
        patch_mode (bool, optional): When True, write_node patches doc_path in-place.
        output_path (str, optional): When set, write resolved_text to this path instead.
        no_llm (bool, optional): Disable Haiku LLM fallback for no-snippet citations.
        resolution_model (str, optional): Model hint for citation_resolution_node.

    Output state keys:
        citation_report (dict): Validation results from citation_validation_node.
        resolved_text (str): Patched document text (empty when no changes needed).
        citation_skipped (bool): True when no citations were found.
    """
    g = StateGraph(CitationValidationMixin)

    g.add_node("precheck_node", precheck_node)
    g.add_node("validation_node", validation_node)
    g.add_node("resolution_node", resolution_node)
    g.add_node("write_node", write_node)

    g.add_edge(START, "precheck_node")
    g.add_conditional_edges("precheck_node", _route_after_precheck, ["validation_node", END])
    g.add_edge("validation_node", "resolution_node")
    g.add_conditional_edges("resolution_node", _route_after_resolution, ["write_node", END])
    g.add_edge("write_node", END)

    return g.compile()
