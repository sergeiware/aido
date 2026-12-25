"""TASK-0 T-02: verifier no-demotion prompt rules (Defects B/C).

Bound failure-path test for the edited public artifact
(``src/aido/prompts/verify_and_remediate.md``). Derived from the T-02 ACs in
``docs/plans/aido-176-refine-cutoff-skepticism-demotions.md``: the tag_downgrade
rule must default correctly (independence + in-session re-fetch), the in-context
ambiguous example must default to ``restored_prior``, and the flag_ambiguous
schema must carry ``prior_tag`` / ``post_tag`` / ``downgrade_basis`` (the fields
the T-03 deterministic guard reads).
"""

from __future__ import annotations

from aido.prompts import load_prompt


def _prompt_text() -> str:
    # Read the shipped prompt verbatim. load_prompt().format() would choke on the
    # {{ }} JSON examples, so read the raw file via the package prompts dir.
    from aido.prompts import _PROMPTS_DIR

    return (_PROMPTS_DIR / "verify_and_remediate.md").read_text()


class TestVerifierPromptRules:
    """T-02 ACs: the shipped verify_and_remediate.md carries the strengthened rules + schema."""

    def test_tag_downgrade_rule_requires_in_session_refetch(self):
        # AC #1: a prior [VERIFIABLE] may be downgraded ONLY if post cites a NEW
        # in-session source contradicting the claim.
        text = _prompt_text()
        assert "in-session" in text
        assert "re-fetch" in text or "refetch" in text

    def test_tag_downgrade_rule_states_independence(self):
        # AC #1: an unverifiable adjacent detail (esp. a model-name) must NOT demote
        # an otherwise-supported independent claim from the same page.
        text = _prompt_text()
        assert "independent" in text
        assert "model-name" in text or "model name" in text

    def test_ambiguous_example_defaults_to_restored_prior(self):
        # AC #2: the in-context ambiguous_items example shows a tag_downgrade with
        # "default_action": "restored_prior" (not kept_new).
        text = _prompt_text()
        assert '"default_action": "restored_prior"' in text

    def test_flag_ambiguous_schema_has_prior_and_post_tag_keys(self):
        # AC #3: the flag_ambiguous schema requires prior_tag AND post_tag.
        text = _prompt_text()
        assert "prior_tag" in text
        assert "post_tag" in text

    def test_flag_ambiguous_schema_has_downgrade_basis_enum(self):
        # AC #3: downgrade_basis enum with all five values, for class: tag_downgrade.
        text = _prompt_text()
        assert "downgrade_basis" in text
        for value in (
            "new_source_cited",
            "refetch_contradicts",
            "epistemic_recalibration",
            "source_skepticism",
            "none",
        ):
            assert value in text

    def test_load_prompt_still_renders(self):
        # Failure-path / regression: the edited prompt must still format cleanly
        # (no stray single-brace slot introduced by the edit).
        rendered = load_prompt(
            "verify_and_remediate",
            merge_prompt_used="x",
            old_bytes=1,
            new_bytes=1,
            delta_pct="+0.0%",
            old_tag_count=0,
            new_tag_count=0,
            old_url_count=0,
            new_url_count=0,
            old_headers="",
            new_headers="",
            refs_in_new="",
            old_region_content="",
            new_region_content="",
        )
        assert "downgrade_basis" in rendered
