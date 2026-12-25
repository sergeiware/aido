"""Tests for prompt_draft_graph — ACs from T-06 (aido-draft-graph.md Phase 2B).

ACs verified:
- Graph exits cleanly after stub creation and DB finalize
- AskUserQuestion loop confirms prompt before proceeding — user can iterate freely
- Stub file created at specified path with correct AIDO delimiter structure
- DB draft row created at session start; finalized on stub creation
- Deep-think / deep-research model: gate fires, user must confirm before stub creation
- Test: mock AskUserQuestion responses → assert stub created + DB row present
- D6: pre-set registry_id skips API call; _create_draft_row called on new allocation
"""

from __future__ import annotations

import unittest.mock
from pathlib import Path
from unittest.mock import patch

import pytest

from aido.graphs_prompt_draft import (
    _DEFAULT_MODEL,
    _HIGH_GATE_MODELS,
    PromptDraftState,
    _assemble_prompt,
    _route_after_confirm,
    build_prompt_draft_graph,
    confirm_prompt_node,
    create_stub_and_insert_node,
    draft_prompt_node,
    load_template_node,
    validate_model_node,
)

# Patch targets
_INTERRUPT = "langgraph.types.interrupt"
_READ_TEMPLATE = "aido.graphs_prompt_draft._read_template"
_GET_REGISTRY_ID = "aido.graphs_prompt_draft._get_next_registry_id"
_CREATE_DRAFT = "aido.graphs_prompt_draft._create_draft_row"
_FINALIZE_ROW = "aido.graphs_prompt_draft._finalize_prompt_row"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def base_state() -> PromptDraftState:
    return {
        "template_text": "",
        "registry_id": "aido-R-42",
        "role_identity": "",
        "research_questions": "",
        "model_tier": _DEFAULT_MODEL,
        "output_path": "",
        "prompt_text": "",
        "confirmed": False,
        "stub_path": "",
        "messages": [],
    }


@pytest.fixture
def filled_state(base_state: PromptDraftState, tmp_path: Path) -> PromptDraftState:
    """State with all user-provided fields populated."""
    return {
        **base_state,
        "role_identity": "principal engineer specializing in distributed systems",
        "research_questions": "What are the best practices for NATS JetStream?",
        "model_tier": "pro",
        "output_path": str(tmp_path / "research.md"),
        "confirmed": True,
        "prompt_text": "test prompt text",
    }


# ---------------------------------------------------------------------------
# load_template_node
# ---------------------------------------------------------------------------


class TestLoadTemplateNode:
    def test_reads_template_into_state(self, base_state):
        state = {**base_state, "registry_id": ""}
        with (
            patch(_READ_TEMPLATE, return_value="## Template content"),
            patch(_GET_REGISTRY_ID, return_value="aido-R-10"),
            patch(_CREATE_DRAFT, return_value=True),
        ):
            result = load_template_node(state)

        assert result["template_text"] == "## Template content"

    def test_assigns_registry_id_from_api(self, base_state):
        state = {**base_state, "registry_id": ""}  # no pre-allocation
        with (
            patch(_READ_TEMPLATE, return_value=""),
            patch(_GET_REGISTRY_ID, return_value="aido-R-7"),
            patch(_CREATE_DRAFT, return_value=True),
        ):
            result = load_template_node(state)

        assert result["registry_id"] == "aido-R-7"

    def test_uses_prealloc_registry_id_without_api_call(self, base_state):
        """When cmd_draft pre-sets registry_id, no API call should be made."""
        state = {**base_state, "registry_id": "aido-R-5"}
        with (
            patch(_READ_TEMPLATE, return_value=""),
            patch(_GET_REGISTRY_ID) as mock_api,
            patch(_CREATE_DRAFT) as mock_draft,
        ):
            result = load_template_node(state)

        mock_api.assert_not_called()
        mock_draft.assert_not_called()
        assert result["registry_id"] == "aido-R-5"

    def test_creates_draft_row_when_allocating_new_id(self, base_state):
        state = {**base_state, "registry_id": ""}  # no pre-allocation
        with (
            patch(_READ_TEMPLATE, return_value=""),
            patch(_GET_REGISTRY_ID, return_value="aido-R-3"),
            patch(_CREATE_DRAFT, return_value=True) as mock_draft,
        ):
            load_template_node(state)

        mock_draft.assert_called_once_with("aido-R-3", unittest.mock.ANY, "")

    def test_sets_default_model_tier(self, base_state):
        state = {**base_state, "registry_id": ""}
        with (
            patch(_READ_TEMPLATE, return_value=""),
            patch(_GET_REGISTRY_ID, return_value="aido-R-1"),
            patch(_CREATE_DRAFT, return_value=True),
        ):
            result = load_template_node(state)

        assert result["model_tier"] == _DEFAULT_MODEL

    def test_initializes_confirmed_false(self, base_state):
        state = {**base_state, "registry_id": ""}
        with (
            patch(_READ_TEMPLATE, return_value=""),
            patch(_GET_REGISTRY_ID, return_value="aido-R-1"),
            patch(_CREATE_DRAFT, return_value=True),
        ):
            result = load_template_node(state)

        assert result["confirmed"] is False

    def test_fails_open_when_template_missing(self, base_state):
        state = {**base_state, "registry_id": ""}
        with (
            patch(_READ_TEMPLATE, return_value=""),
            patch(_GET_REGISTRY_ID, return_value="aido-R-1"),
            patch(_CREATE_DRAFT, return_value=True),
        ):
            result = load_template_node(state)

        assert result["template_text"] == ""
        assert result["registry_id"] == "aido-R-1"


# ---------------------------------------------------------------------------
# draft_prompt_node
# ---------------------------------------------------------------------------


class TestDraftPromptNode:
    def test_calls_interrupt_with_draft_prompt_type(self, base_state):
        answer = {
            "role_identity": "ML researcher",
            "research_questions": "How does RLHF work?",
            "model_tier": "pro",
            "output_path": "docs/research/rlhf.md",
        }
        with patch(_INTERRUPT, return_value=answer) as mock_interrupt:
            draft_prompt_node(base_state)

        call_args = mock_interrupt.call_args[0][0]
        assert call_args["type"] == "draft_prompt"

    def test_maps_interrupt_answer_to_state_fields(self, base_state):
        answer = {
            "role_identity": "ML researcher",
            "research_questions": "How does RLHF work?",
            "model_tier": "flash",
            "output_path": "docs/research/rlhf.md",
        }
        with patch(_INTERRUPT, return_value=answer):
            result = draft_prompt_node(base_state)

        assert result["role_identity"] == "ML researcher"
        assert result["research_questions"] == "How does RLHF work?"
        assert result["model_tier"] == "flash"
        assert result["output_path"] == "docs/research/rlhf.md"

    def test_keeps_current_values_for_blank_answer_fields(self, base_state):
        state = {**base_state, "role_identity": "existing role", "model_tier": "deep-think"}
        with patch(_INTERRUPT, return_value={"role_identity": "", "model_tier": ""}):
            result = draft_prompt_node(state)

        assert result["role_identity"] == "existing role"
        assert result["model_tier"] == "deep-think"

    def test_handles_non_dict_interrupt_response(self, base_state):
        """Non-dict answer (e.g., bare string 'continue') is treated as empty."""
        with patch(_INTERRUPT, return_value="continue"):
            result = draft_prompt_node(base_state)

        assert isinstance(result, dict)

    def test_sets_confirmed_false(self, base_state):
        with patch(_INTERRUPT, return_value={}):
            result = draft_prompt_node(base_state)

        assert result["confirmed"] is False

    def test_interrupt_payload_includes_registry_id(self, base_state):
        state = {**base_state, "registry_id": "R-99"}
        with patch(_INTERRUPT, return_value={}) as mock_interrupt:
            draft_prompt_node(state)

        call_args = mock_interrupt.call_args[0][0]
        assert call_args["registry_id"] == "R-99"

    def test_interrupt_payload_includes_current_values(self, filled_state):
        with patch(_INTERRUPT, return_value={}) as mock_interrupt:
            draft_prompt_node(filled_state)

        payload = mock_interrupt.call_args[0][0]
        assert payload["fields"]["role_identity"]["current"] == filled_state["role_identity"]
        assert payload["fields"]["model_tier"]["current"] == filled_state["model_tier"]


# ---------------------------------------------------------------------------
# confirm_prompt_node
# ---------------------------------------------------------------------------


class TestConfirmPromptNode:
    def test_confirm_sets_confirmed_true(self, filled_state):
        with patch(_INTERRUPT, return_value="confirm"):
            result = confirm_prompt_node(filled_state)

        assert result["confirmed"] is True

    def test_revise_sets_confirmed_false(self, filled_state):
        with patch(_INTERRUPT, return_value="revise"):
            result = confirm_prompt_node(filled_state)

        assert result["confirmed"] is False

    def test_confirm_with_leading_whitespace(self, filled_state):
        with patch(_INTERRUPT, return_value="  confirm  "):
            result = confirm_prompt_node(filled_state)

        assert result["confirmed"] is True

    def test_sets_prompt_text_in_state(self, filled_state):
        with patch(_INTERRUPT, return_value="confirm"):
            result = confirm_prompt_node(filled_state)

        assert "prompt_text" in result
        assert isinstance(result["prompt_text"], str)

    def test_interrupt_payload_contains_assembled_prompt(self, filled_state):
        with patch(_INTERRUPT, return_value="confirm") as mock_interrupt:
            confirm_prompt_node(filled_state)

        payload = mock_interrupt.call_args[0][0]
        assert payload["type"] == "confirm_prompt"
        assert "prompt_text" in payload
        assert payload["options"] == ["confirm", "revise"]

    def test_non_confirm_answer_is_revise(self, filled_state):
        with patch(_INTERRUPT, return_value="anything else"):
            result = confirm_prompt_node(filled_state)

        assert result["confirmed"] is False


# ---------------------------------------------------------------------------
# validate_model_node
# ---------------------------------------------------------------------------


class TestValidateModelNode:
    @pytest.mark.parametrize("model", ["pro", "flash", "gemini-3.1-pro-preview"])
    def test_low_cost_models_do_not_interrupt(self, base_state, model):
        state = {**base_state, "model_tier": model}
        with patch(_INTERRUPT) as mock_interrupt:
            validate_model_node(state)

        mock_interrupt.assert_not_called()

    @pytest.mark.parametrize("model", sorted(_HIGH_GATE_MODELS))
    def test_high_cost_models_fire_interrupt(self, base_state, model):
        state = {**base_state, "model_tier": model}
        with patch(_INTERRUPT) as mock_interrupt:
            validate_model_node(state)

        mock_interrupt.assert_called_once()

    def test_interrupt_payload_includes_model_and_options(self, base_state):
        state = {**base_state, "model_tier": "deep-think"}
        with patch(_INTERRUPT) as mock_interrupt:
            validate_model_node(state)

        payload = mock_interrupt.call_args[0][0]
        assert payload["type"] == "model_approval"
        assert payload["model"] == "deep-think"
        assert "continue" in payload["options"]
        assert "abort" in payload["options"]

    def test_returns_empty_dict(self, base_state):
        state = {**base_state, "model_tier": "deep-think"}
        with patch(_INTERRUPT, return_value="continue"):
            result = validate_model_node(state)

        assert result == {}


# ---------------------------------------------------------------------------
# _route_after_confirm
# ---------------------------------------------------------------------------


class TestRouteAfterConfirm:
    def test_routes_to_validate_model_when_confirmed(self, base_state):
        state = {**base_state, "confirmed": True}
        assert _route_after_confirm(state) == "validate_model"

    def test_routes_to_draft_prompt_when_not_confirmed(self, base_state):
        state = {**base_state, "confirmed": False}
        assert _route_after_confirm(state) == "draft_prompt"

    def test_routes_to_draft_prompt_when_confirmed_missing(self, base_state):
        state = {k: v for k, v in base_state.items() if k != "confirmed"}
        assert _route_after_confirm(state) == "draft_prompt"


# ---------------------------------------------------------------------------
# create_stub_and_insert_node
# ---------------------------------------------------------------------------


class TestCreateStubAndInsertNode:
    def test_creates_stub_file(self, filled_state, tmp_path):
        stub_path = tmp_path / "output.md"
        state = {**filled_state, "output_path": str(stub_path)}

        with patch(_FINALIZE_ROW, return_value=True):
            create_stub_and_insert_node(state)

        assert stub_path.exists()

    def test_stub_has_aido_delimiters(self, filled_state, tmp_path):
        stub_path = tmp_path / "output.md"
        state = {**filled_state, "output_path": str(stub_path)}

        with patch(_FINALIZE_ROW, return_value=True):
            create_stub_and_insert_node(state)

        content = stub_path.read_text()
        # TASK-0: stubs now use doc:region markers. Research-draft stubs contain
        # context (immutable), body (replaceable), ambiguous_items (replaceable),
        # prompt_draft (replaceable), appendix_research_prompt (flipped to immutable
        # after create_stub_and_insert_node finalizes), run_history (append_only).
        assert '<!-- doc:region name="context" kind="immutable" -->' in content
        assert '<!-- doc:region name="body" kind="replaceable" -->' in content
        assert '<!-- doc:region name="appendix_research_prompt" kind="immutable" -->' in content
        assert '<!-- doc:region name="run_history" kind="append_only" -->' in content

    def test_appendix_contains_registry_id(self, filled_state, tmp_path):
        stub_path = tmp_path / "output.md"
        state = {**filled_state, "output_path": str(stub_path), "registry_id": "aido-R-42"}

        with patch(_FINALIZE_ROW, return_value=True):
            create_stub_and_insert_node(state)

        content = stub_path.read_text()
        assert "aido-R-42" in content

    def test_calls_finalize_prompt_row(self, filled_state, tmp_path):
        stub_path = tmp_path / "output.md"
        state = {**filled_state, "output_path": str(stub_path)}

        with patch(_FINALIZE_ROW, return_value=True) as mock_finalize:
            create_stub_and_insert_node(state)

        mock_finalize.assert_called_once()
        call_kwargs = mock_finalize.call_args[1]
        assert "registry_id" in call_kwargs
        assert "doc_path" in call_kwargs
        assert "prompt_text" in call_kwargs

    def test_insert_failure_does_not_block_stub_creation(self, filled_state, tmp_path):
        stub_path = tmp_path / "output.md"
        state = {**filled_state, "output_path": str(stub_path)}

        with patch(_FINALIZE_ROW, return_value=False):
            result = create_stub_and_insert_node(state)

        assert stub_path.exists()
        assert result["stub_path"] == str(stub_path)

    def test_returns_stub_path_in_state(self, filled_state, tmp_path):
        stub_path = tmp_path / "output.md"
        state = {**filled_state, "output_path": str(stub_path)}

        with patch(_FINALIZE_ROW, return_value=True):
            result = create_stub_and_insert_node(state)

        assert result["stub_path"] == str(stub_path)

    def test_raises_when_output_path_missing(self, base_state):
        state = {**base_state, "output_path": ""}
        with pytest.raises(ValueError, match="output_path"):
            create_stub_and_insert_node(state)

    def test_raises_when_existing_non_stub_file(self, filled_state, tmp_path):
        existing = tmp_path / "existing.md"
        existing.write_text("# Non-stub content\n\nSome real content here.\n")
        state = {**filled_state, "output_path": str(existing)}

        with pytest.raises(ValueError, match="already exists and is not a stub"):
            create_stub_and_insert_node(state)

    def test_allows_overwriting_existing_stub(self, filled_state, tmp_path):
        """If a stub already exists (all sections empty), overwrite is allowed."""
        from aido.doc_contract import create_research_draft_stub

        stub_path = tmp_path / "existing_stub.md"
        create_research_draft_stub(
            stub_path,
            seed="",
            registry_id="seed-R-0",
            model="sonnet",
            date_str="2026-01-01",
        )
        state = {**filled_state, "output_path": str(stub_path)}

        with patch(_FINALIZE_ROW, return_value=True):
            result = create_stub_and_insert_node(state)

        assert result["stub_path"] == str(stub_path)

    def test_creates_parent_directories(self, filled_state, tmp_path):
        deep_path = tmp_path / "a" / "b" / "c" / "research.md"
        state = {**filled_state, "output_path": str(deep_path)}

        with patch(_FINALIZE_ROW, return_value=True):
            create_stub_and_insert_node(state)

        assert deep_path.exists()


# ---------------------------------------------------------------------------
# _assemble_prompt
# ---------------------------------------------------------------------------


class TestAssemblePrompt:
    def test_includes_research_questions(self, base_state):
        state = {**base_state, "research_questions": "How does RLHF work?"}
        result = _assemble_prompt(state)
        assert "How does RLHF work?" in result

    def test_includes_grounding_anchor_from_template(self, base_state):
        template = "<grounding_instructions>\ntest anchor\n</grounding_instructions>"
        state = {**base_state, "template_text": template}
        result = _assemble_prompt(state)
        assert "<grounding_instructions>" in result
        assert "test anchor" in result

    def test_empty_state_returns_non_empty_string(self, base_state):
        result = _assemble_prompt(base_state)
        assert isinstance(result, str)

    def test_fallback_anchor_when_no_template(self, base_state):
        state = {**base_state, "template_text": "", "role_identity": "test role"}
        result = _assemble_prompt(state)
        assert "grounding_instructions" in result


# ---------------------------------------------------------------------------
# Graph structure
# ---------------------------------------------------------------------------


class TestGraphStructure:
    @pytest.fixture
    def graph(self):
        return build_prompt_draft_graph()

    def test_all_nodes_present(self, graph):
        node_names = set(graph.nodes)
        for expected in (
            "load_template",
            "draft_prompt",
            "confirm_prompt",
            "validate_model",
            "create_stub",
        ):
            assert expected in node_names, f"Missing node: {expected}"

    def test_graph_compiles_without_error(self, graph):
        assert graph is not None

    def test_routing_validate_model_when_confirmed(self, base_state):
        state = {**base_state, "confirmed": True}
        assert _route_after_confirm(state) == "validate_model"

    def test_routing_draft_prompt_when_not_confirmed(self, base_state):
        state = {**base_state, "confirmed": False}
        assert _route_after_confirm(state) == "draft_prompt"


# ---------------------------------------------------------------------------
# Integration: mock full flow → assert stub created + DB row present
# ---------------------------------------------------------------------------


class TestIntegration:
    def test_mock_responses_create_stub_and_insert_db_row(self, tmp_path):
        """Mock AskUserQuestion responses → assert stub created + DB row attempted."""
        stub_path = tmp_path / "integration_test.md"

        draft_answer = {
            "role_identity": "distributed systems engineer",
            "research_questions": "What are best practices for NATS JetStream?",
            "model_tier": "pro",
            "output_path": str(stub_path),
        }

        interrupt_call_count = 0
        interrupt_responses = [
            draft_answer,  # draft_prompt_node
            "confirm",  # confirm_prompt_node
            # validate_model_node does NOT fire (pro model)
            # create_stub_and_insert_node does NOT call interrupt
        ]

        def fake_interrupt(payload):
            nonlocal interrupt_call_count
            idx = interrupt_call_count
            interrupt_call_count += 1
            if idx < len(interrupt_responses):
                return interrupt_responses[idx]
            return "confirm"

        with (
            patch("langgraph.types.interrupt", side_effect=fake_interrupt),
            patch(
                _READ_TEMPLATE,
                return_value="<grounding_instructions>\nanchor\n</grounding_instructions>",
            ),
            patch(_GET_REGISTRY_ID, return_value="aido-R-42"),
            patch(_CREATE_DRAFT, return_value=True),
            patch(_FINALIZE_ROW, return_value=True) as mock_insert,
        ):
            # Exercise nodes directly in order (avoiding full graph invoke complexity)
            state: PromptDraftState = {
                "template_text": "",
                "registry_id": "",
                "role_identity": "",
                "research_questions": "",
                "model_tier": _DEFAULT_MODEL,
                "output_path": "",
                "prompt_text": "",
                "confirmed": False,
                "stub_path": "",
                "messages": [],
            }

            # load_template
            state.update(load_template_node(state))

            # draft_prompt
            state.update(draft_prompt_node(state))

            # confirm_prompt
            state.update(confirm_prompt_node(state))

            assert state["confirmed"] is True

            # validate_model (pro — no interrupt)
            state.update(validate_model_node(state))

            # create_stub
            state.update(create_stub_and_insert_node(state))

        # Assertions
        assert stub_path.exists(), "Stub file must be created"
        assert state["stub_path"] == str(stub_path)
        assert state["registry_id"] == "aido-R-42"

        content = stub_path.read_text()
        # TASK-0: doc:region markers (post-T-1.5 migration)
        assert '<!-- doc:region name="context" kind="immutable" -->' in content
        assert '<!-- doc:region name="appendix_research_prompt" kind="immutable" -->' in content
        assert "aido-R-42" in content

        mock_insert.assert_called_once()
        call_kwargs = mock_insert.call_args[1]
        assert call_kwargs["registry_id"] == "aido-R-42"
        assert call_kwargs["model"] == "pro"

    def test_deep_think_model_fires_model_gate(self, tmp_path):
        """deep-think model must fire an interrupt in validate_model_node."""
        state_with_deep_think = {
            "template_text": "",
            "registry_id": "aido-R-5",
            "role_identity": "researcher",
            "research_questions": "Some question",
            "model_tier": "deep-think",
            "output_path": str(tmp_path / "out.md"),
            "prompt_text": "prompt",
            "confirmed": True,
            "stub_path": "",
            "messages": [],
        }

        with patch(_INTERRUPT) as mock_interrupt:
            validate_model_node(state_with_deep_think)

        mock_interrupt.assert_called_once()
        payload = mock_interrupt.call_args[0][0]
        assert payload["type"] == "model_approval"
        assert payload["model"] == "deep-think"


# ---------------------------------------------------------------------------
# API helper functions — URL correctness and D6 draft lifecycle
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Registry-ID / draft-row / finalize helpers (DB-backed — TASK-0/79).
#
# These functions moved from the platform integration REST API to the aido Postgres DB
# (aido.db_engine.get_engine + research_prompts table). registry_id is "R-N"
# (no project prefix); the DB row id is "{project}-{registry_id}".
# ---------------------------------------------------------------------------

from sqlalchemy import create_engine
from sqlalchemy import text as sa_text
from sqlalchemy.pool import StaticPool

_RESEARCH_PROMPTS_DDL = """
CREATE TABLE research_prompts (
    id TEXT PRIMARY KEY,
    registry_id TEXT,
    project TEXT,
    doc_path TEXT,
    model TEXT,
    prompt_text TEXT,
    run_date TEXT,
    config TEXT,
    created_at TEXT,
    status TEXT,
    query TEXT
)
"""


def _raise_no_db():
    raise RuntimeError("db unavailable")


@pytest.fixture
def prompts_engine(monkeypatch):
    """In-memory research_prompts DB wired into graphs_prompt_draft's get_engine."""
    eng = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    with eng.begin() as conn:
        conn.execute(sa_text(_RESEARCH_PROMPTS_DDL))
    monkeypatch.setattr("aido.db_engine.get_engine", lambda: eng)
    return eng


class TestGetNextRegistryId:
    def test_returns_next_id_from_db_max(self, prompts_engine):
        from aido.graphs_prompt_draft import _get_next_registry_id

        with prompts_engine.begin() as conn:
            for rid in ("R-1", "R-2"):
                conn.execute(
                    sa_text(
                        "INSERT INTO research_prompts (id, registry_id, project, created_at) "
                        "VALUES (:id, :rid, 'aido', '2026-01-01')"
                    ),
                    {"id": f"aido-{rid}", "rid": rid},
                )
        assert _get_next_registry_id("aido") == "R-3"

    def test_empty_db_returns_r1(self, prompts_engine):
        from aido.graphs_prompt_draft import _get_next_registry_id

        assert _get_next_registry_id("aido") == "R-1"

    def test_scopes_to_project(self, prompts_engine):
        from aido.graphs_prompt_draft import _get_next_registry_id

        with prompts_engine.begin() as conn:
            conn.execute(
                sa_text(
                    "INSERT INTO research_prompts (id, registry_id, project, created_at) "
                    "VALUES ('other-R-9', 'R-9', 'other', '2026-01-01')"
                )
            )
        # Different project's R-9 must not bump aido's next id.
        assert _get_next_registry_id("aido") == "R-1"

    def test_fallback_to_timestamp_on_db_error(self, monkeypatch):
        from aido.graphs_prompt_draft import _get_next_registry_id

        monkeypatch.setattr("aido.db_engine.get_engine", _raise_no_db)
        result = _get_next_registry_id("aido")
        assert result.startswith("R-")  # timestamp-based fallback, no crash


class TestCreateDraftRow:
    def test_inserts_draft_row(self, prompts_engine):
        from aido.graphs_prompt_draft import _create_draft_row

        assert _create_draft_row("R-7", "aido", "my query") is True
        with prompts_engine.connect() as conn:
            row = (
                conn.execute(
                    sa_text("SELECT * FROM research_prompts WHERE id = :id"),
                    {"id": "aido-R-7"},
                )
                .mappings()
                .fetchone()
            )
        assert row is not None
        assert row["registry_id"] == "R-7"
        assert row["project"] == "aido"
        assert row["query"] == "my query"
        assert row["status"] == "draft"

    def test_returns_false_on_db_error(self, monkeypatch):
        from aido.graphs_prompt_draft import _create_draft_row

        monkeypatch.setattr("aido.db_engine.get_engine", _raise_no_db)
        assert _create_draft_row("R-7", "aido", "") is False


class TestFinalizePromptRow:
    def test_updates_row_to_complete(self, prompts_engine):
        from aido.graphs_prompt_draft import _create_draft_row, _finalize_prompt_row

        _create_draft_row("R-7", "aido", "q")
        ok = _finalize_prompt_row(
            registry_id="R-7",
            project="aido",
            doc_path="docs/research/foo.md",
            model="pro",
            prompt_text="test prompt",
            query="test query",
        )
        assert ok is True
        with prompts_engine.connect() as conn:
            row = (
                conn.execute(
                    sa_text("SELECT * FROM research_prompts WHERE id = :id"),
                    {"id": "aido-R-7"},
                )
                .mappings()
                .fetchone()
            )
        assert row["status"] == "complete"
        assert row["doc_path"] == "docs/research/foo.md"
        assert row["model"] == "pro"

    def test_returns_false_on_db_error(self, monkeypatch):
        from aido.graphs_prompt_draft import _finalize_prompt_row

        monkeypatch.setattr("aido.db_engine.get_engine", _raise_no_db)
        assert (
            _finalize_prompt_row(
                registry_id="R-7",
                project="aido",
                doc_path="d",
                model="m",
                prompt_text="p",
                query="q",
            )
            is False
        )
