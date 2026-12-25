"""TASK-0 — refine synthesis must structurally preserve the prior body.

Reproduction-first: under `--refine`, `round_synthesis_node` must AUGMENT the prior
body (deterministic base + deltas), not rewrite it. Given a synthesis model that
drops most of the prior body (the observed failure mode despite `<augment_only>`),
the node's output must still contain every prior section header AND its body
content, plus every prior footnote definition — because the prior body is the
base and is merged deterministically, never regenerated.

On `main` (pre-fix) `round_synthesis_node` returns the model's shrunk body verbatim
in refine mode, so these fail (dropped sections/footnotes).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from aido.nodes.round_synthesis import round_synthesis_node

RESEARCH_FRONTMATTER = """---
title: "Refine Doc"
category: research
status: complete
template_version: "research-1.0.0"
---

"""

# A mature prior body: 4 sections, 3 footnote definitions, real content per section.
PRIOR_BODY = """## Temporal Scope
Primary: 2026 and late-2025.

## Executive Summary
1. Finding one is well supported [^1].
2. Finding two follows from it [^2].

## Findings by Question
Detailed multi-paragraph analysis with a citation [^3].
This is the load-bearing section a refine must never drop.

## Sources
[^1]: Source one. https://a.example
[^2]: Source two. https://b.example
[^3]: Source three. https://c.example
"""

# What the synthesis model emits on refine: a fresh, shrunk Q&A layer that DROPS
# the Executive Summary + Findings by Question sections and all 3 footnote defs.
SHRUNK_SYNTHESIS = """## Temporal Scope
Primary: 2026.

## Composition Q&A
Q1. How do the pieces fit? They compose cleanly.
"""


def _make_doc(tmp_path: Path, body: str) -> Path:
    raw = (
        RESEARCH_FRONTMATTER
        + '<!-- doc:region name="body" kind="replaceable" -->\n'
        + body
        + '<!-- /doc:region name="body" -->\n'
    )
    p = tmp_path / "doc.md"
    p.write_text(raw, encoding="utf-8")
    return p


def _text_response(text: str) -> SimpleNamespace:
    block = SimpleNamespace(type="text", text=text)
    return SimpleNamespace(content=[block], usage=SimpleNamespace(input_tokens=0, output_tokens=0))


def _refine_state(report_path: Path) -> dict:
    return {
        "refine_mode": True,
        "report_path": str(report_path),
        "researcher_draft": "draft",
        "critic_outputs": [],
        "deliberation_dialogue": [],
        "provenance_ledger": [],
        "validated_urls": {},
        "research_config": {"researcher": {"model": ["opus"]}, "backend": {}},
    }


def _run_refine_synthesis(tmp_path: Path):
    p = _make_doc(tmp_path, PRIOR_BODY)
    mock_backend = MagicMock()
    mock_backend.create.return_value = _text_response(SHRUNK_SYNTHESIS)
    with patch("aido.nodes.round_synthesis.make_backend", return_value=mock_backend):
        result = round_synthesis_node(_refine_state(p))
    return result["merged_report"]


def test_refine_preserves_dropped_section_headers(tmp_path):
    body = _run_refine_synthesis(tmp_path)
    assert "## Executive Summary" in body
    assert "## Findings by Question" in body


def test_refine_preserves_dropped_section_bodies(tmp_path):
    body = _run_refine_synthesis(tmp_path)
    # Not just the header — the actual content survives (lossless augment).
    assert "Detailed multi-paragraph analysis with a citation [^3]." in body
    assert "This is the load-bearing section a refine must never drop." in body


def test_refine_carries_all_footnote_definitions_forward(tmp_path):
    body = _run_refine_synthesis(tmp_path)
    for label in ("[^1]:", "[^2]:", "[^3]:"):
        assert label in body


def test_refine_keeps_new_synthesis_content(tmp_path):
    body = _run_refine_synthesis(tmp_path)
    # The net-new section the model added must also be present (augment, not revert).
    assert "## Composition Q&A" in body


def test_non_refine_synthesis_is_not_merged(tmp_path):
    """Parity: a non-refine run returns the model body verbatim (no merge step)."""
    p = _make_doc(tmp_path, PRIOR_BODY)
    state = _refine_state(p)
    state["refine_mode"] = False
    mock_backend = MagicMock()
    mock_backend.create.return_value = _text_response(SHRUNK_SYNTHESIS)
    with patch("aido.nodes.round_synthesis.make_backend", return_value=mock_backend):
        result = round_synthesis_node(state)
    assert result["merged_report"] == SHRUNK_SYNTHESIS
