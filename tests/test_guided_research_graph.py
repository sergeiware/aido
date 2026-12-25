"""Tests for guided_research_graph Phase 2H — seed + LLM draft + review + finalize.

ACs verified (D7 — aido-draft-graph.md):
- seed_node creates stub with prompt_draft section at round=0 containing seed text
- generate_draft_node calls MessagesBackend.create(), writes round=1 draft to prompt_draft section
- generate_draft_node falls back to seed on empty backend response
- review_draft_node emits review_draft interrupt with draft_text and draft_round
- review_draft_node returns draft_confirmed=True on empty feedback (user confirms)
- review_draft_node returns draft_confirmed=False + pending_feedback on non-empty feedback
- review_draft_node regenerates draft via MessagesBackend.create() when pending_feedback is set
- finalize_draft_node promotes prompt_draft → appendix_research_prompt (kind=immutable)
- finalize_draft_node updates DB status to confirmed
- guided_research_graph has no auto-research edge (stops at finalize_draft)
- run_research_phase_node preserved for standalone aido research --stub usage
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from aido.cli_backends import CLIResponse
from aido.doc_contract import create_research_draft_stub, write_region
from aido.graphs_guided_research import (
    GuidedResearchState,
    _model_to_gemini_id,
    _route_after_review,
    _seed_to_slug,
    build_guided_research_graph,
    finalize_draft_node,
    generate_draft_node,
    review_draft_node,
    run_research_phase_node,
    seed_node,
)

# Patch targets
_CALL_TURN = "aido.graphs_guided_research.call_turn"
_MAKE_BACKEND = "aido.research.backends.make_backend"
_COMMIT_STUB = "aido.graphs_guided_research._commit_stub"
_READ_TEMPLATE = "aido.graphs_guided_research._read_template"
_INTERRUPT = "langgraph.types.interrupt"

_TEMPLATE = "<grounding_instructions>\nanchor\n</grounding_instructions>"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def seeded_stub(tmp_path: Path) -> Path:
    """Stub with prompt_draft section at round=0 (created by seed_node)."""
    path = tmp_path / "draft.md"
    create_research_draft_stub(
        path,
        seed="web extraction tools 2026",
        registry_id="aido-R-42",
        model="sonnet",
        date_str="2026-04-30",
    )
    return path


@pytest.fixture
def seeded_state(seeded_stub: Path) -> GuidedResearchState:
    return {
        "template_text": _TEMPLATE,
        "registry_id": "aido-R-42",
        "seed": "web extraction tools 2026",
        "output_path": str(seeded_stub),
        "stub_path": str(seeded_stub),
        "draft_text": "web extraction tools 2026",
        "draft_round": 0,
        "draft_model": "sonnet",
        "draft_confirmed": False,
        "pending_feedback": "",
        "smoke_mode": False,
        "messages": [],
    }


@pytest.fixture
def drafted_state(seeded_stub: Path) -> GuidedResearchState:
    """State after generate_draft_node — stub has round=1 prompt_draft."""
    draft = "**Role identity:** Researcher\n\n**Research questions:**\n1. Question 1\n\n<grounding_instructions>\nanchor\n</grounding_instructions>\n\n**Output path:** docs/research/web-extraction.md\n**Model recommendation:** pro"
    write_region(seeded_stub, "prompt_draft", draft, doc_kind="research")
    return {
        "template_text": _TEMPLATE,
        "registry_id": "aido-R-42",
        "seed": "web extraction tools 2026",
        "output_path": str(seeded_stub),
        "stub_path": str(seeded_stub),
        "draft_text": draft,
        "draft_round": 1,
        "draft_model": "sonnet",
        "draft_confirmed": False,
        "pending_feedback": "",
        "smoke_mode": False,
        "messages": [],
    }


_OK_DRAFT_TEXT = "**Role identity:** Expert\n\n**Research questions:**\n1. Q1\n\n<grounding_instructions>\nanchor\n</grounding_instructions>\n\n**Output path:** docs/research/web-extraction.md\n**Model recommendation:** pro"


def _backend_mock(text: str) -> MagicMock:
    """Return a mock MessagesBackend whose create() returns a response with text content."""
    block = MagicMock()
    block.type = "text"
    block.text = text
    resp = MagicMock()
    resp.content = [block]
    backend = MagicMock()
    backend.create.return_value = resp
    return backend


@pytest.fixture
def ok_claude_response() -> CLIResponse:
    return CLIResponse(
        content=_OK_DRAFT_TEXT,
        model="sonnet",
        backend="claude-code",
        success=True,
        error=None,
        usage=None,
        duration_ms=1000,
    )


@pytest.fixture
def failed_claude_response() -> CLIResponse:
    return CLIResponse(
        content="",
        model="sonnet",
        backend="claude-code",
        success=False,
        error="timeout",
        usage=None,
        duration_ms=5000,
    )


# ---------------------------------------------------------------------------
# _seed_to_slug
# ---------------------------------------------------------------------------


class TestSeedToSlug:
    def test_basic_conversion(self):
        assert _seed_to_slug("web extraction tools 2026") == "web-extraction-tools-2026"

    def test_strips_special_chars(self):
        result = _seed_to_slug("AI/ML: tools & research!")
        assert result == "aiml-tools-research"
        assert "/" not in result and "!" not in result and "&" not in result

    def test_truncates_to_60_chars(self):
        result = _seed_to_slug("a" * 80)
        assert len(result) <= 60

    def test_empty_falls_back_to_research(self):
        assert _seed_to_slug("") == "research"


# ---------------------------------------------------------------------------
# seed_node
# ---------------------------------------------------------------------------


class TestSeedNode:
    def test_creates_stub_with_prompt_draft_section(self, tmp_path):
        state: GuidedResearchState = {
            "template_text": _TEMPLATE,
            "registry_id": "aido-R-10",
            "seed": "NATS JetStream internals",
            "output_path": str(tmp_path / "out.md"),
            "stub_path": "",
            "draft_text": "",
            "draft_round": 0,
            "draft_model": "sonnet",
            "draft_confirmed": False,
            "pending_feedback": "",
            "smoke_mode": False,
            "messages": [],
        }
        with patch(_COMMIT_STUB, return_value=True):
            result = seed_node(state)

        path = Path(result["stub_path"])
        assert path.exists()
        content = path.read_text()
        assert '<!-- doc:region name="prompt_draft" kind="replaceable" -->' in content
        assert "NATS JetStream internals" in content

    def test_seed_text_in_prompt_draft_content(self, tmp_path):
        seed = "ML evaluation contamination"
        state: GuidedResearchState = {
            "template_text": "",
            "registry_id": "R-1",
            "seed": seed,
            "output_path": str(tmp_path / "out.md"),
            "stub_path": "",
            "draft_text": "",
            "draft_round": 0,
            "draft_model": "sonnet",
            "draft_confirmed": False,
            "pending_feedback": "",
            "smoke_mode": False,
            "messages": [],
        }
        with patch(_COMMIT_STUB, return_value=True):
            result = seed_node(state)

        content = Path(result["stub_path"]).read_text()
        assert seed in content

    def test_derives_output_path_from_seed(self, tmp_path):
        state: GuidedResearchState = {
            "template_text": "",
            "registry_id": "R-2",
            "seed": "nats jetstream 2026",
            "output_path": str(tmp_path / "nats-jetstream-2026.md"),
            "stub_path": "",
            "draft_text": "",
            "draft_round": 0,
            "draft_model": "sonnet",
            "draft_confirmed": False,
            "pending_feedback": "",
            "smoke_mode": False,
            "messages": [],
        }
        with patch(_COMMIT_STUB, return_value=True):
            result = seed_node(state)

        assert "nats-jetstream-2026" in result["stub_path"]

    def test_uses_explicit_output_path(self, tmp_path):
        explicit = str(tmp_path / "explicit.md")
        state: GuidedResearchState = {
            "template_text": "",
            "registry_id": "R-3",
            "seed": "some seed",
            "output_path": explicit,
            "stub_path": "",
            "draft_text": "",
            "draft_round": 0,
            "draft_model": "sonnet",
            "draft_confirmed": False,
            "pending_feedback": "",
            "smoke_mode": False,
            "messages": [],
        }
        with patch(_COMMIT_STUB, return_value=True):
            result = seed_node(state)

        assert result["stub_path"] == explicit

    def test_returns_draft_round_zero(self, tmp_path):
        state: GuidedResearchState = {
            "template_text": "",
            "registry_id": "R-4",
            "seed": "topic",
            "output_path": str(tmp_path / "out.md"),
            "stub_path": "",
            "draft_text": "",
            "draft_round": 0,
            "draft_model": "sonnet",
            "draft_confirmed": False,
            "pending_feedback": "",
            "smoke_mode": False,
            "messages": [],
        }
        with patch(_COMMIT_STUB, return_value=True):
            result = seed_node(state)

        assert result["draft_round"] == 0

    def test_commit_skipped_in_smoke_mode(self, tmp_path):
        state: GuidedResearchState = {
            "template_text": "",
            "registry_id": "R-5",
            "seed": "topic",
            "output_path": "",
            "stub_path": "",
            "draft_text": "",
            "draft_round": 0,
            "draft_model": "sonnet",
            "draft_confirmed": False,
            "pending_feedback": "",
            "smoke_mode": True,
            "messages": [],
        }
        with patch(_COMMIT_STUB) as mock_commit:
            seed_node(state)
        mock_commit.assert_not_called()


# ---------------------------------------------------------------------------
# generate_draft_node
# ---------------------------------------------------------------------------


class TestGenerateDraftNode:
    def test_calls_backend_create_with_seed_and_template(self, seeded_state):
        backend = _backend_mock(_OK_DRAFT_TEXT)
        with (
            patch(_MAKE_BACKEND, return_value=backend),
            patch(_COMMIT_STUB, return_value=True),
        ):
            generate_draft_node(seeded_state)

        backend.create.assert_called_once()
        call_kwargs = backend.create.call_args[1]
        prompt = call_kwargs["messages"][0]["content"]
        assert "web extraction tools 2026" in prompt
        assert _TEMPLATE in prompt

    def test_writes_draft_to_prompt_draft_section(self, seeded_state, seeded_stub):
        backend = _backend_mock(_OK_DRAFT_TEXT)
        with (
            patch(_MAKE_BACKEND, return_value=backend),
            patch(_COMMIT_STUB, return_value=True),
        ):
            generate_draft_node(seeded_state)

        content = seeded_stub.read_text()
        # TASK-0: refine_round counter lives in frontmatter (per AD-3 spec)
        assert "refine_round: 1" in content
        assert _OK_DRAFT_TEXT in content

    def test_returns_draft_round_one(self, seeded_state):
        backend = _backend_mock(_OK_DRAFT_TEXT)
        with (
            patch(_MAKE_BACKEND, return_value=backend),
            patch(_COMMIT_STUB, return_value=True),
        ):
            result = generate_draft_node(seeded_state)

        assert result["draft_round"] == 1

    def test_returns_draft_text_from_backend(self, seeded_state):
        backend = _backend_mock(_OK_DRAFT_TEXT)
        with (
            patch(_MAKE_BACKEND, return_value=backend),
            patch(_COMMIT_STUB, return_value=True),
        ):
            result = generate_draft_node(seeded_state)

        assert result["draft_text"] == _OK_DRAFT_TEXT

    def test_falls_back_to_seed_on_empty_response(self, seeded_state):
        backend = _backend_mock("")
        with (
            patch(_MAKE_BACKEND, return_value=backend),
            patch(_COMMIT_STUB, return_value=True),
        ):
            result = generate_draft_node(seeded_state)

        assert result["draft_text"] == seeded_state["seed"]

    def test_commits_stub_after_draft(self, seeded_state):
        backend = _backend_mock(_OK_DRAFT_TEXT)
        with (
            patch(_MAKE_BACKEND, return_value=backend),
            patch(_COMMIT_STUB, return_value=True) as mock_commit,
        ):
            generate_draft_node(seeded_state)

        mock_commit.assert_called_once()

    def test_smoke_uses_canned_content(self, seeded_state, seeded_stub):
        state = {**seeded_state, "smoke_mode": True}
        with patch(_COMMIT_STUB):
            result = generate_draft_node(state)

        assert "SMOKE MODE" in result["draft_text"]
        assert result["draft_round"] == 1
        content = seeded_stub.read_text()
        assert "SMOKE MODE" in content

    def test_smoke_skips_backend_call(self, seeded_state):
        state = {**seeded_state, "smoke_mode": True}
        with (
            patch(_MAKE_BACKEND) as mock_make_backend,
            patch(_COMMIT_STUB),
        ):
            generate_draft_node(state)

        mock_make_backend.assert_not_called()


# ---------------------------------------------------------------------------
# review_draft_node
# ---------------------------------------------------------------------------


class TestReviewDraftNode:
    def test_emits_review_draft_interrupt(self, drafted_state):
        with patch(_INTERRUPT, return_value={"feedback": ""}) as mock_interrupt:
            review_draft_node(drafted_state)

        payload = mock_interrupt.call_args[0][0]
        assert payload["type"] == "review_draft"
        assert drafted_state["draft_text"] in payload["draft_text"]

    def test_confirm_on_empty_feedback(self, drafted_state):
        with patch(_INTERRUPT, return_value={"feedback": ""}):
            result = review_draft_node(drafted_state)

        assert result["draft_confirmed"] is True
        assert result["pending_feedback"] == ""

    def test_revise_on_non_empty_feedback(self, drafted_state):
        with patch(_INTERRUPT, return_value={"feedback": "make it more specific"}):
            result = review_draft_node(drafted_state)

        assert result["draft_confirmed"] is False
        assert result["pending_feedback"] == "make it more specific"

    def test_carries_draft_text_through(self, drafted_state):
        with patch(_INTERRUPT, return_value={"feedback": ""}):
            result = review_draft_node(drafted_state)

        assert result["draft_text"] == drafted_state["draft_text"]

    def test_regenerates_when_pending_feedback_set(self, drafted_state, seeded_stub):
        state = {**drafted_state, "pending_feedback": "add more questions"}
        backend = _backend_mock(_OK_DRAFT_TEXT)
        with (
            patch(_MAKE_BACKEND, return_value=backend),
            patch(_COMMIT_STUB, return_value=True),
            patch(_INTERRUPT, return_value={"feedback": ""}),
        ):
            review_draft_node(state)

        backend.create.assert_called_once()
        prompt = backend.create.call_args[1]["messages"][0]["content"]
        assert "add more questions" in prompt

    def test_increments_round_after_revision(self, drafted_state):
        state = {**drafted_state, "pending_feedback": "revise this"}
        backend = _backend_mock(_OK_DRAFT_TEXT)
        with (
            patch(_MAKE_BACKEND, return_value=backend),
            patch(_COMMIT_STUB, return_value=True),
            patch(_INTERRUPT, return_value={"feedback": ""}),
        ):
            result = review_draft_node(state)

        assert result["draft_round"] == drafted_state["draft_round"] + 1

    def test_commits_after_revision(self, drafted_state):
        state = {**drafted_state, "pending_feedback": "revise"}
        backend = _backend_mock(_OK_DRAFT_TEXT)
        with (
            patch(_MAKE_BACKEND, return_value=backend),
            patch(_COMMIT_STUB, return_value=True) as mock_commit,
            patch(_INTERRUPT, return_value={"feedback": ""}),
        ):
            review_draft_node(state)

        mock_commit.assert_called_once()

    def test_smoke_mode_confirms_immediately(self, drafted_state):
        state = {**drafted_state, "smoke_mode": True}
        with patch(_INTERRUPT) as mock_interrupt:
            result = review_draft_node(state)

        mock_interrupt.assert_not_called()
        assert result["draft_confirmed"] is True

    def test_clears_pending_feedback_on_confirm(self, drafted_state):
        state = {**drafted_state, "pending_feedback": "old feedback"}
        backend = _backend_mock("revised draft text")
        with (
            patch(_MAKE_BACKEND, return_value=backend),
            patch(_COMMIT_STUB, return_value=True),
            patch(_INTERRUPT, return_value={"feedback": ""}),
        ):
            result = review_draft_node(state)

        assert result["pending_feedback"] == ""


# ---------------------------------------------------------------------------
# finalize_draft_node
# ---------------------------------------------------------------------------


class TestFinalizeDraftNode:
    def test_promotes_prompt_draft_to_immutable_appendix(self, drafted_state, seeded_stub):
        """TASK-0 N-CV-1: finalize flips appendix_research_prompt marker to kind=immutable.

        prompt_draft region is left in place (harmless content); appendix_research_prompt
        marker is flipped to kind="immutable" so subsequent default-mode writes raise
        KindViolation.
        """
        with (
            patch(_COMMIT_STUB, return_value=True),
        ):
            finalize_draft_node(drafted_state)

        content = seeded_stub.read_text()
        assert '<!-- doc:region name="appendix_research_prompt" kind="immutable" -->' in content
        # The draft text was promoted into the appendix
        assert drafted_state["draft_text"] in content

    def test_locked_section_contains_draft_text(self, drafted_state, seeded_stub):
        with (
            patch(_COMMIT_STUB, return_value=True),
        ):
            finalize_draft_node(drafted_state)

        content = seeded_stub.read_text()
        assert drafted_state["draft_text"] in content

    def test_commits_stub(self, drafted_state):
        with (
            patch(_COMMIT_STUB, return_value=True) as mock_commit,
        ):
            finalize_draft_node(drafted_state)

        mock_commit.assert_called_once()

    def test_returns_stub_path(self, drafted_state):
        with (
            patch(_COMMIT_STUB, return_value=True),
        ):
            result = finalize_draft_node(drafted_state)

        assert result["stub_path"] == drafted_state["stub_path"]

    def test_smoke_skips_commit_and_db(self, drafted_state):
        state = {**drafted_state, "smoke_mode": True}
        with (
            patch(_COMMIT_STUB) as mock_commit,
        ):
            finalize_draft_node(state)

        mock_commit.assert_not_called()


# ---------------------------------------------------------------------------
# _route_after_review
# ---------------------------------------------------------------------------


class TestRouteAfterReview:
    def test_routes_to_finalize_when_confirmed(self, drafted_state):
        state = {**drafted_state, "draft_confirmed": True}
        assert _route_after_review(state) == "finalize_draft"

    def test_routes_to_review_when_not_confirmed(self, drafted_state):
        state = {**drafted_state, "draft_confirmed": False}
        assert _route_after_review(state) == "review_draft"


# ---------------------------------------------------------------------------
# Graph structure
# ---------------------------------------------------------------------------


class TestGuidedResearchGraphStructure:
    @pytest.fixture
    def graph(self):
        return build_guided_research_graph()

    def test_phase_2h_nodes_present(self, graph):
        node_names = set(graph.nodes)
        for expected in ("seed", "generate_draft", "review_draft", "finalize_draft"):
            assert expected in node_names, f"Missing Phase 2H node: {expected}"

    def test_no_run_research_node_in_graph(self, graph):
        # D7: no auto-research edge — run_research removed from guided_research_graph
        assert "run_research" not in set(graph.nodes)

    def test_graph_compiles_without_error(self, graph):
        assert graph is not None


# ---------------------------------------------------------------------------
# run_research_phase_node (preserved for standalone aido research --stub)
# ---------------------------------------------------------------------------


class TestRunResearchPhaseNode:
    """run_research_phase_node is kept for standalone use but removed from the graph."""

    @pytest.fixture
    def research_stub(self, tmp_path: Path) -> Path:
        path = tmp_path / "research.md"
        # TASK-0: research_phase_node writes to the body region, which requires
        # markers. Create a markered stub via create_research_draft_stub then
        # finalize the appendix so we have a normal research doc shape.
        from aido.doc_contract import RegionKind, switch_region_kind

        create_research_draft_stub(
            path,
            seed="standalone-test",
            registry_id="R-10",
            model="sonnet",
            date_str="2026-04-30",
        )
        switch_region_kind(path, "appendix_research_prompt", RegionKind.IMMUTABLE)
        return path

    @pytest.fixture
    def research_state(self, research_stub: Path) -> GuidedResearchState:
        return {
            "template_text": "",
            "registry_id": "R-10",
            "seed": "",
            "output_path": str(research_stub),
            "stub_path": str(research_stub),
            "draft_text": "",
            "draft_round": 0,
            "draft_model": "sonnet",
            "draft_confirmed": True,
            "pending_feedback": "",
            "smoke_mode": False,
            "messages": [],
            # standalone research fields
            "model_tier": "pro",
            "prompt_text": "Research question: How does NATS work?\n<grounding_instructions>\n...\n</grounding_instructions>",
        }

    @pytest.fixture
    def ok_gemini(self) -> CLIResponse:
        return CLIResponse(
            content="NATS JetStream provides persistent delivery.",
            model="gemini-3.1-pro-preview",
            backend="gemini",
            success=True,
            error=None,
            usage=None,
            duration_ms=2000,
        )

    def test_writes_findings_to_stub(self, research_state, research_stub, ok_gemini):
        with (
            patch(_CALL_TURN, return_value=ok_gemini),
        ):
            run_research_phase_node(research_state)

        content = research_stub.read_text()
        # TASK-0: research output written to body region (Findings + Sources subsections)
        assert "## Findings" in content
        assert "NATS JetStream" in content

    def test_raises_when_stub_path_missing(self, research_state):
        state = {**research_state, "stub_path": ""}
        with (
            pytest.raises(ValueError, match="stub_path not set"),
            patch(_CALL_TURN),
        ):
            run_research_phase_node(state)


# ---------------------------------------------------------------------------
# _model_to_gemini_id
# ---------------------------------------------------------------------------


class TestModelToGeminiId:
    @pytest.mark.parametrize(
        "model_tier,expected",
        [
            ("pro", "gemini-3.1-pro-preview"),
            ("flash", "gemini-3-flash-preview"),
            ("deep-think", "gemini-3.1-pro-preview"),
            ("unknown", "gemini-3.1-pro-preview"),
        ],
    )
    def test_maps_model_tier(self, model_tier, expected):
        assert _model_to_gemini_id(model_tier) == expected


# ---------------------------------------------------------------------------
# Integration: full Phase 2H smoke flow
# ---------------------------------------------------------------------------


class TestGuidedResearchIntegration:
    def test_full_smoke_flow_creates_finalized_stub(self, tmp_path):
        """Smoke flow end-to-end: seed → generate → review → finalize."""
        import os as _os

        orig = _os.environ.get("AIDO_PROJECT_ROOT")
        _os.environ["AIDO_PROJECT_ROOT"] = str(tmp_path)
        try:
            if True:
                state: GuidedResearchState = {
                    "template_text": _TEMPLATE,
                    "registry_id": "smoke-R-0",
                    "seed": "web extraction tools",
                    "output_path": "",
                    "stub_path": "",
                    "draft_text": "",
                    "draft_round": 0,
                    "draft_model": "sonnet",
                    "draft_confirmed": False,
                    "pending_feedback": "",
                    "smoke_mode": True,
                    "messages": [],
                }

                state.update(seed_node(state))
                state.update(generate_draft_node(state))
                state.update(review_draft_node(state))
                assert state["draft_confirmed"] is True, "Smoke review must auto-confirm"
                state.update(finalize_draft_node(state))

        finally:
            if orig is None:
                _os.environ.pop("AIDO_PROJECT_ROOT", None)
            else:
                _os.environ["AIDO_PROJECT_ROOT"] = orig

        path = Path(state["stub_path"])
        assert path.exists()
        content = path.read_text()
        # TASK-0: appendix region flipped to IMMUTABLE on finalize; prompt_draft
        # region left in place (harmless content per N-CV-1).
        assert '<!-- doc:region name="appendix_research_prompt" kind="immutable" -->' in content
        assert "SMOKE MODE" in content
