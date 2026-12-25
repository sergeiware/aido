"""TASK-0 — restore_from_prior must be deterministic + lossless.

Reproduction-first: these assert that `apply_edits` reconstructs a dropped section
from the ACTUAL prior body (source of truth), never from an LLM-regurgitated
`pre_content_excerpt`, and that a restore which would land body-less (header only)
or whose section is absent from the prior body fails LOUD (error recorded) rather
than silently shipping an empty section.

On `main` (pre-fix) `apply_edits` has no `prior_body` parameter and trusts the
LLM excerpt — so these fail (TypeError / empty-header restore).
"""

from __future__ import annotations

from aido.nodes.verify_and_remediate import apply_edits

# A prior body whose "Governance" section carries real content the synthesis dropped.
PRIOR_BODY = """## Executive Summary
1. Finding one [^1].

## Governance: content-egress posture (the DMTA crux) — NET-NEW
Egress is governed by a deny-by-default policy [^2].
Retention defaults to 30 days and is configurable per workspace.
Audit logs capture every cross-tenant read.

## Sources
[^1]: Source one. https://a.example
[^2]: Source two. https://b.example
"""


def test_restore_slices_full_section_from_prior_not_excerpt():
    """The dropped section returns with its FULL prior body, not a 1-2 line excerpt."""
    # Post body dropped the Governance section entirely; only the header anchor remains.
    post = "## Executive Summary\n1. Finding one [^1].\n\n## Sources\n[^1]: Source one. https://a.example\n"
    edits = [
        {
            "type": "restore_from_prior",
            "section": "Governance: content-egress posture (the DMTA crux) — NET-NEW",
            "anchor_text": "## Executive Summary",
            "position": "after",
            # LLM supplied only a header-ish excerpt — must NOT be the restore source.
            "pre_content_excerpt": "## Governance: content-egress posture (the DMTA crux) — NET-NEW",
            "class": "dropped_content",
        }
    ]
    reconciled, errors = apply_edits(post, edits, prior_body=PRIOR_BODY)
    assert errors == []
    # Every line of the real prior section body is restored (lossless).
    assert "Egress is governed by a deny-by-default policy [^2]." in reconciled
    assert "Retention defaults to 30 days and is configurable per workspace." in reconciled
    assert "Audit logs capture every cross-tenant read." in reconciled


def test_restore_section_absent_from_prior_fails_loud():
    """A queued section not present in the prior body records an error (no silent skip)."""
    post = "## Executive Summary\n1. Finding one [^1].\n"
    edits = [
        {
            "type": "restore_from_prior",
            "section": "A Section That Never Existed",
            "anchor_text": "## Executive Summary",
            "position": "after",
            "pre_content_excerpt": "",
            "class": "dropped_content",
        }
    ]
    reconciled, errors = apply_edits(post, edits, prior_body=PRIOR_BODY)
    assert len(errors) == 1
    assert "A Section That Never Existed" in errors[0]
    # No empty section was inserted.
    assert "A Section That Never Existed" not in reconciled


def test_restore_body_less_is_rejected_no_empty_restore():
    """A restore that would land header-only (no body) is rejected, not shipped empty."""
    prior_with_empty = "## Empty Header Only\n\n## Other\nreal content here.\n"
    post = "## Other\nreal content here.\n"
    edits = [
        {
            "type": "restore_from_prior",
            "section": "Empty Header Only",
            "anchor_text": "## Other",
            "position": "before",
            "pre_content_excerpt": "## Empty Header Only",  # header-only excerpt too
            "class": "dropped_content",
        }
    ]
    reconciled, errors = apply_edits(post, edits, prior_body=prior_with_empty)
    assert len(errors) == 1
    assert "body-less" in errors[0] or "no empty restore" in errors[0].lower()
    # The empty header was NOT inserted.
    assert "## Empty Header Only" not in reconciled


def test_restore_falls_back_to_excerpt_when_no_prior():
    """With no prior body, a non-empty excerpt is still used (backward-compatible)."""
    post = "## Q3\nNew content.\n"
    edits = [
        {
            "type": "restore_from_prior",
            "section": "Q3",
            "anchor_text": "## Q3",
            "position": "after",
            "pre_content_excerpt": "[VERIFIABLE] gVisor adds 15-25% latency overhead [^1].",
            "class": "dropped_content",
        }
    ]
    reconciled, errors = apply_edits(post, edits, prior_body="")
    assert errors == []
    assert "gVisor adds 15-25% latency overhead" in reconciled
