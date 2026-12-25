"""TASK-0 T-01: current-world grounding block (Defect A).

Tests derive from the plan ACs (docs/plans/aido-176-refine-cutoff-skepticism-demotions.md,
T-01). The grounding block tells every reasoning node the real run date + the current
Claude model roster + the literal post-cutoff principle, so post-cutoff model names are
not mistaken for evidence of a simulated / forward-dated retrieval surface.
"""

from __future__ import annotations

import datetime as _dt

from aido.nodes.common import build_world_context_block


class TestBuildWorldContextBlock:
    """T-01 ACs #1-#3: the helper builds the grounding block from state aido already holds."""

    def test_contains_run_date_from_run_start_time(self):
        # AC #1 part 1: run date derived from state["run_start_time"] (epoch float) as YYYY-MM-DD UTC.
        # 1700000000 == 2023-11-14 UTC (computed independently of the impl).
        block = build_world_context_block({"run_start_time": 1700000000})
        assert "2023-11-14" in block

    def test_contains_current_model_roster_frontier(self):
        # AC #1 part 2 / AC #2: the roster (from MODEL_BACKEND_REGISTRY) includes the
        # frontier claude-opus-4-8 and the current sonnet — proving real post-cutoff names
        # are advertised, not the stale opus->4-7 alias default alone (AD-2).
        block = build_world_context_block(
            {"run_start_time": 1700000000, "research_config": {"researcher": {"model": ["opus"]}}}
        )
        assert "claude-opus-4-8" in block
        assert "claude-sonnet-4-6" in block

    def test_roster_sourced_from_registry_not_hardcoded(self, monkeypatch):
        # AC #2: the roster is sourced from MODEL_BACKEND_REGISTRY, not a hardcoded literal —
        # a sentinel model added to the registry must appear in the block.
        import aido.model_registry as mr

        patched = dict(mr.MODEL_BACKEND_REGISTRY)
        patched["claude-sentinel-9-9"] = ["vertex"]
        monkeypatch.setattr(mr, "MODEL_BACKEND_REGISTRY", patched)
        block = build_world_context_block({"run_start_time": 1700000000})
        assert "claude-sentinel-9-9" in block

    def test_contains_post_cutoff_principle(self):
        # AC #1 part 3: the literal principle that post-cutoff model names are real current
        # products, NOT evidence of a simulated/forward-dated retrieval surface.
        block = build_world_context_block({"run_start_time": 1700000000})
        low = block.lower()
        assert "training cutoff" in low
        assert "simulated" in low

    def test_contains_roster_scope_note(self):
        # AC #2 (DV-2/I-05): note that the roster covers only the Claude models aido dispatches
        # (not arbitrary third-party names, which the principle covers).
        block = build_world_context_block({"run_start_time": 1700000000})
        assert "aido" in block.lower()

    def test_missing_state_fallback_does_not_raise(self):
        # AC #3 (failure path): empty state -> safe fallbacks (current UTC date, generic roster),
        # non-empty block, no raise.
        block = build_world_context_block({})
        assert isinstance(block, str)
        assert block.strip()
        # falls back to *some* current UTC date
        today = _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%d")
        assert today in block
        # principle still present on the fallback path
        assert "training cutoff" in block.lower()

    def test_missing_run_start_time_only(self):
        # AC #3 failure path variant: research_config present but run_start_time absent -> no raise,
        # still includes the roster.
        block = build_world_context_block({"research_config": {"researcher": {"model": ["opus"]}}})
        assert "claude-opus-4-8" in block

    def test_malformed_research_config_does_not_raise(self):
        # AC #3 failure path: a malformed research_config (wrong types) must not raise.
        block = build_world_context_block(
            {"run_start_time": 1700000000, "research_config": "garbage"}
        )
        assert isinstance(block, str)
        assert block.strip()

    def test_no_model_identity_line(self):
        # Round-2 N-1 + prompt-engineering research (2026-07-12): the block must NOT tell the
        # model which model it is at all. Naming a specific id re-resolved the opus alias to the
        # stale claude-opus-4-7 (re-arming the wrong-prior failure), and research shows LLMs do
        # not reliably reason from their own identity — grounding value is the date + roster +
        # principle, not self-identification. So no "the model running this analysis is ..." line.
        block = build_world_context_block(
            {"run_start_time": 1700000000, "research_config": {"researcher": {"model": ["opus"]}}}
        )
        low = block.lower()
        assert "dispatched to run this analysis" not in low
        assert "the model running this analysis" not in low
        assert "one of these current claude models" not in low
        # but the grounding that DOES have value is still present: date + roster + principle
        assert "claude-opus-4-8" in block  # roster
        assert "training cutoff" in low  # principle

    def test_roster_reflects_harvested_latest(self, monkeypatch):
        # TASK-0 harvest augmentation: a newer id present in the model_currency cache must
        # surface in the roster, so the block tracks the real latest per family (not a static
        # registry list that goes stale one version later).
        import aido.tracking.model_currency as mc

        monkeypatch.setattr(mc, "latest_by_family", lambda: {"sonnet": "claude-sonnet-5"})
        block = build_world_context_block({"run_start_time": 1700000000})
        assert "claude-sonnet-5" in block

    def test_frames_roster_as_latest_not_pinned(self):
        # User directive: communicate "latest version", never a hardcoded frontier literal that
        # would itself go stale (the same class of bug as the removed dispatched-line).
        block = build_world_context_block({"run_start_time": 1700000000})
        assert "latest version" in block

    def test_harvest_cache_failure_falls_back_to_registry(self, monkeypatch):
        # Fail-open: a raising harvest cache must not break grounding — roster still comes
        # from the registry (frontier present).
        import aido.tracking.model_currency as mc

        def _boom():
            raise RuntimeError("cache corrupt")

        monkeypatch.setattr(mc, "latest_by_family", _boom)
        block = build_world_context_block({"run_start_time": 1700000000})
        assert "claude-opus-4-8" in block


_SENTINEL = "<<WORLD-CONTEXT-SENTINEL-176>>"


class TestInjection:
    """T-01 ACs #4-#5: the grounding block is wired into every reasoning prompt.

    Asserted at the prompt-builder / template (`load_prompt`) layer with a sentinel, NOT
    via node smoke runs — every implicated node returns its smoke stub before prompt
    assembly (audit I-03/F-04/F-05), so a node-level smoke test cannot reach the slot.
    """

    def test_critic_template_renders_world_context(self):
        # AC #4: _render_critic_prompt renders the world_context slot (builder layer, no API call).
        from aido.nodes.critics import _render_critic_prompt

        prompt = _render_critic_prompt(
            perspective="skeptic",
            query="q",
            draft="d",
            remaining_gaps="",
            web_search=False,
            max_searches=0,
            world_context=_SENTINEL,
        )
        assert _SENTINEL in prompt

    def test_round_synthesis_prompt_has_world_context_slot(self):
        # AC #5: the round_synthesis.md template carries the {world_context} slot.
        from aido.prompts import load_prompt

        prompt = load_prompt(
            "round_synthesis",
            draft="d",
            critic_summaries="c",
            deliberation_section="",
            provenance_block="",
            existing_inventory="",
            world_context=_SENTINEL,
        )
        assert _SENTINEL in prompt

    def test_deliberation_prompt_has_world_context_slot(self):
        # AC #5: deliberation_researcher_reply.md carries the {world_context} slot.
        from aido.prompts import load_prompt

        prompt = load_prompt(
            "deliberation_researcher_reply",
            draft="d",
            critic_summaries="c",
            world_context=_SENTINEL,
        )
        assert _SENTINEL in prompt

    def test_refine_analysis_prompts_have_world_context_slot(self):
        # AC #5: all three refine_analysis_* prompts carry the {world_context} slot.
        from aido.prompts import load_prompt

        claims_prompt = load_prompt(
            "refine_analysis_claims", claims="x", report="r", world_context=_SENTINEL
        )
        steered_prompt = load_prompt(
            "refine_analysis_steered", query="q", report="r", world_context=_SENTINEL
        )
        auto_prompt = load_prompt("refine_analysis_auto", report="r", world_context=_SENTINEL)
        assert _SENTINEL in claims_prompt
        assert _SENTINEL in steered_prompt
        assert _SENTINEL in auto_prompt

    def test_real_block_flows_into_a_prompt_end_to_end(self):
        # End-to-end at the template layer: the real helper output lands in a rendered prompt
        # (proves the wired prompt carries the actual post-cutoff principle, not just a slot).
        from aido.prompts import load_prompt

        block = build_world_context_block({"run_start_time": 1700000000})
        prompt = load_prompt("refine_analysis_auto", report="r", world_context=block)
        assert "training cutoff" in prompt.lower()
        assert "claude-opus-4-8" in prompt
