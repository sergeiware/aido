"""TASK-0 T-03: deterministic demotion guard + surfacing (Defects B/C).

Tests derive from the T-03 ACs in
``docs/plans/aido-176-refine-cutoff-skepticism-demotions.md``. The guard is
symmetric to ``citation_enforcement_gate``: the LLM flags a ``tag_downgrade``
ambiguous; the deterministic layer makes the keep-vs-restore decision the LLM got
wrong, gated on the verifier-supplied ``downgrade_basis`` (per D-3(c), all tiers),
and surfaces every restore three ways (structured log + fix_log + a DEMOTION-GUARD
``ambiguous_items`` entry rendered additively).
"""

from __future__ import annotations

from typing import Any, ClassVar

from aido.nodes.verify_and_remediate import (
    DEMOTION_GUARD_MARKER,
    apply_edits,
    enforce_demotion_guard,
    render_ambiguous_block,
)


def _flag_op(basis, prior="[VERIFIABLE]", post="[HEURISTIC]", default="kept_new"):
    return {
        "type": "flag_ambiguous",
        "class": "tag_downgrade",
        "section": "Findings",
        "claim_excerpt": "the stop_reason refusal mechanism is documented",
        "prior_tag": prior,
        "post_tag": post,
        "downgrade_basis": basis,
        "default_action": default,
    }


def _parsed(*ops):
    return {"edits": list(ops), "fix_log": [], "ambiguous_items": [], "summary": ""}


class TestEnforceDemotionGuard:
    """T-03 AC #1/#2/#5: basis-gated restore/allow decision + no-op parity."""

    def test_source_skepticism_restores(self):
        # AC #1: source_skepticism → restore (flip default_action + synthesize restore_tag).
        parsed = _parsed(_flag_op("source_skepticism"))
        out, restores = enforce_demotion_guard(parsed, "", "")
        assert out["edits"][0]["default_action"] == "restored_prior"
        synthesized = [e for e in out["edits"] if e.get("type") == "restore_tag"]
        assert len(synthesized) == 1
        assert synthesized[0]["old_tag"] == "[HEURISTIC]"
        assert synthesized[0]["new_tag"] == "[VERIFIABLE]"
        assert len(restores) == 1

    def test_none_basis_restores(self):
        # AC #1: "none" basis → restore.
        parsed = _parsed(_flag_op("none"))
        out, restores = enforce_demotion_guard(parsed, "", "")
        assert len(restores) == 1
        assert any(e.get("type") == "restore_tag" for e in out["edits"])

    def test_absent_basis_restores(self):
        # AC #1: absent downgrade_basis → restore (bare-skepticism default).
        op = _flag_op("source_skepticism")
        del op["downgrade_basis"]
        parsed = _parsed(op)
        _out, restores = enforce_demotion_guard(parsed, "", "")
        assert len(restores) == 1

    def test_new_source_cited_allows(self):
        # AC #2: legitimate downgrade (new_source_cited) left as kept_new — no false restore.
        parsed = _parsed(_flag_op("new_source_cited"))
        out, restores = enforce_demotion_guard(parsed, "", "")
        assert out["edits"][0]["default_action"] == "kept_new"
        assert not [e for e in out["edits"] if e.get("type") == "restore_tag"]
        assert restores == []

    def test_refetch_contradicts_allows(self):
        # AC #2: refetch_contradicts → allow.
        parsed = _parsed(_flag_op("refetch_contradicts"))
        _out, restores = enforce_demotion_guard(parsed, "", "")
        assert restores == []

    def test_epistemic_recalibration_lower_tier_allows(self):
        # AC #1/#2: recalibration ALLOWED for a lower-tier downgrade.
        parsed = _parsed(
            _flag_op("epistemic_recalibration", prior="[HEURISTIC]", post="[INFERENCE]")
        )
        _out, restores = enforce_demotion_guard(parsed, "", "")
        assert restores == []

    def test_epistemic_recalibration_verifiable_restores(self):
        # AC #1: recalibration is INSUFFICIENT for [VERIFIABLE] (fetched-URL contract) → restore.
        parsed = _parsed(
            _flag_op("epistemic_recalibration", prior="[VERIFIABLE]", post="[HEURISTIC]")
        )
        _out, restores = enforce_demotion_guard(parsed, "", "")
        assert len(restores) == 1

    def test_noop_when_no_tag_downgrade(self):
        # AC #5: no tag_downgrade ambiguous items → guard is a no-op (no edits/logs).
        parsed = {
            "edits": [{"type": "flag_ambiguous", "class": "tone_shift", "section": "X"}],
            "fix_log": [],
            "ambiguous_items": [],
            "summary": "",
        }
        out, restores = enforce_demotion_guard(parsed, "", "")
        assert restores == []
        assert out["edits"] == parsed["edits"]
        assert out["fix_log"] == []
        assert out["ambiguous_items"] == []

    def test_marker_uses_module_constant(self):
        # AC #3: the surfaced marker is the module constant, not a string literal.
        assert DEMOTION_GUARD_MARKER == "DEMOTION-GUARD"
        parsed = _parsed(_flag_op("source_skepticism"))
        out, _restores = enforce_demotion_guard(parsed, "", "")
        marked = [it for it in out["ambiguous_items"] if it.get("marker")]
        assert len(marked) == 1
        assert marked[0]["marker"] == DEMOTION_GUARD_MARKER
        assert marked[0]["prior_tag"] == "[VERIFIABLE]"
        assert marked[0]["post_tag"] == "[HEURISTIC]"

    def test_triple_surfacing_records_fix_log(self):
        # AC #3 (2): every restore also lands a fix_log entry naming the demotion guard.
        parsed = _parsed(_flag_op("source_skepticism"))
        out, _restores = enforce_demotion_guard(parsed, "", "")
        guard_fixes = [f for f in out["fix_log"] if DEMOTION_GUARD_MARKER in f.get("action", "")]
        assert len(guard_fixes) == 1
        assert guard_fixes[0]["class"] == "tag_downgrade"


class TestNodeIntegration:
    """T-03 AC #4: after the guard runs, apply_edits restores the prior tag in the body."""

    def test_apply_edits_restores_tag_in_body(self):
        post_body = "## Findings\n[HEURISTIC] the stop_reason refusal mechanism is documented\n"
        parsed = _parsed(_flag_op("source_skepticism"))
        out, _restores = enforce_demotion_guard(parsed, "", post_body)
        reconciled, errors = apply_edits(post_body, out["edits"], prior_body="")
        assert "[VERIFIABLE] the stop_reason refusal mechanism is documented" in reconciled
        assert "[HEURISTIC] the stop_reason" not in reconciled
        assert errors == []


class TestRenderAmbiguousBlockParity:
    """T-03 AC #3 (i)/(ii): additive renderer — marked line present; unmarked byte-identical."""

    _COMMON: ClassVar[dict[str, Any]] = {
        "run_number": 2,
        "timestamp": "2026-07-12T00:00:00Z",
        "mode": "refine",
        "model": "sonnet",
    }

    def test_no_marker_renders_identically_to_pre_change(self):
        # Golden: an item WITHOUT the marker fields renders exactly the pre-change 3-line shape.
        item = {
            "class": "tag_downgrade",
            "location": "§Q1F",
            "default_action": "kept_new",
            "concern": "c",
            "recommended_action": "a",
        }
        rendered = render_ambiguous_block([item], **self._COMMON)
        expected = (
            "### 2026-07-12T00:00:00Z (Run 2, refine, sonnet)\n"
            "\n"
            "- **AMBIGUOUS [tag_downgrade]** § §Q1F. Default applied: kept_new.\n"
            "  - **Concern:** c\n"
            "  - **Recommended action:** a\n"
        )
        assert rendered == expected

    def test_marker_renders_extra_line(self):
        item = {
            "class": "tag_downgrade",
            "location": "§Q1F",
            "default_action": "restored_prior",
            "concern": "c",
            "recommended_action": "a",
            "marker": DEMOTION_GUARD_MARKER,
            "prior_tag": "[VERIFIABLE]",
            "post_tag": "[HEURISTIC]",
        }
        rendered = render_ambiguous_block([item], **self._COMMON)
        assert "DEMOTION-GUARD" in rendered
        assert "restored [VERIFIABLE] → [HEURISTIC]" in rendered
