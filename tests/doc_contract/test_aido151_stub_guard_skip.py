"""TASK-0: the D17 RefineGuard must NOT fire on a fresh run's first write over a
stub, but MUST still fire on a refine/re-run over a real (non-stub) doc.

The exemption keys off the authoritative `status: stub` / `stub: true` frontmatter
signals (is_stub), never body-text pattern matching.
"""

from pathlib import Path

import pytest

from aido.doc_contract import is_stub, write_region
from aido.doc_contract.exceptions import RefineGuardBlocked

# A research-shaped body region with real section headings but placeholder content —
# exactly the structured stub the prior `_is_placeholder_body` heuristic could not
# recognize (it does not start with "(synthesis will populate").
_STUB_BODY = """## Temporal Scope
(populated by the run)

## Comparison

| # | Criterion | A | B |
|---|-----------|---|---|

## Recommendation
(populated by the run)

## Open Questions
1. (populated by the run)
"""

# The synthesized report: real content that does NOT carry the stub's placeholder
# headings (Comparison/Recommendation/Open Questions) — the shape that crashed the
# eval-frameworks run.
_REAL_REPORT = """## Temporal Scope
2026 primary.

## Executive Summary
Real synthesized findings with substance and detail across the survey.

## Sources
[^1]: Org. (2026). [Title](https://example.com). Verified 2026-06-05.
"""


def _doc(tmp_path: Path, *, status: str, stub: str | None) -> Path:
    fm = [f"status: {status}"]
    if stub is not None:
        fm.append(f"stub: {stub}")
    frontmatter = "\n".join(fm)
    text = (
        f"---\n"
        f"title: Test\n"
        f"category: research\n"
        f"{frontmatter}\n"
        f"template_version: research-1.2.0\n"
        f"---\n\n"
        f'<!-- doc:region name="body" kind="replaceable" -->\n'
        f"{_STUB_BODY}"
        f'<!-- /doc:region name="body" -->\n'
    )
    p = tmp_path / "doc.md"
    p.write_text(text, encoding="utf-8")
    return p


def test_fresh_stub_first_write_skips_guard(tmp_path):
    """status: stub → the first real write is exempt even though it 'drops' the
    stub's placeholder headings. This is the TASK-0 reproduction (was RED)."""
    p = _doc(tmp_path, status="stub", stub="true")
    assert is_stub(p) is True
    # Must NOT raise — fresh run's initial commit over a stub.
    write_region(p, "body", _REAL_REPORT, mode="update", doc_kind="research")
    assert "Executive Summary" in p.read_text()
    # write_region clears the legacy stub: true sentinel but does NOT touch status
    # (commit_report flips status→complete). So is_stub stays True here via status:stub.
    assert "stub: false" in p.read_text()
    assert is_stub(p) is True


def test_status_stub_holds_even_if_sentinel_absent(tmp_path):
    """The robust gate is `status: stub` alone — no `stub:` sentinel needed."""
    p = _doc(tmp_path, status="stub", stub=None)
    assert is_stub(p) is True
    write_region(p, "body", _REAL_REPORT, mode="update", doc_kind="research")
    assert "Executive Summary" in p.read_text()


def test_real_doc_refine_still_guards(tmp_path):
    """status: complete + real content → a write that drops sections MUST raise."""
    p = _doc(tmp_path, status="complete", stub="false")
    assert is_stub(p) is False
    # The body currently holds the (real, for this test) sectioned content; a new
    # body that drops Comparison/Recommendation/Open Questions must be blocked.
    with pytest.raises(RefineGuardBlocked):
        write_region(p, "body", _REAL_REPORT, mode="update", doc_kind="research")


def test_is_stub_signals(tmp_path):
    assert is_stub(_doc(tmp_path, status="stub", stub="true")) is True
    assert is_stub(_doc(tmp_path, status="stub", stub=None)) is True
    assert is_stub(_doc(tmp_path, status="complete", stub="true")) is True  # sentinel
    assert is_stub(_doc(tmp_path, status="complete", stub="false")) is False
    assert is_stub(_doc(tmp_path, status="complete", stub=None)) is False
