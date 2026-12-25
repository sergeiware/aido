"""Tests for the aido editor FastAPI server skeleton (Phases 3B, 3C, 3D, 3E, 3F, 3G, 3H)."""

import os
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from aido.editor.db import get_feedback_for_doc, insert_feedback
from aido.editor.server import app
from aido.reflection_db import _ensure_schema


@pytest.fixture
def test_db():
    """In-memory SQLite engine shared across threads for TestClient."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    _ensure_schema(engine)
    return engine


@pytest.fixture
def client(test_db):
    with (
        patch("aido.editor.db.get_connection", return_value=test_db),
        patch("aido.editor.server.get_research_prompts", return_value=[]),
    ):
        yield TestClient(app, raise_server_exceptions=True)


@pytest.fixture
def docs_dir(tmp_path):
    (tmp_path / "docs" / "designs").mkdir(parents=True)
    (tmp_path / "docs" / "research").mkdir(parents=True)
    (tmp_path / "docs" / "plans").mkdir(parents=True)
    (tmp_path / "docs" / "designs" / "my-design.md").write_text("# Design\n")
    (tmp_path / "docs" / "research" / "my-research.md").write_text("# Research\n")
    (tmp_path / "docs" / "plans" / "my-plan.md").write_text("# Plan\n")
    return tmp_path


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


class TestHealthEndpoint:
    def test_returns_200(self, client):
        response = client.get("/api/health")
        assert response.status_code == 200

    def test_returns_ok_status(self, client):
        response = client.get("/api/health")
        assert response.json() == {"status": "ok"}


# ---------------------------------------------------------------------------
# GET /api/docs
# ---------------------------------------------------------------------------


class TestListDocs:
    def test_returns_200(self, client, docs_dir):
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(docs_dir)}):
            response = client.get("/api/docs")
        assert response.status_code == 200

    def test_returns_plan_and_design_docs_only(self, client, docs_dir):
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(docs_dir)}):
            response = client.get("/api/docs")
        items = response.json()
        filenames = {item["filename"] for item in items}
        assert filenames == {"my-design.md", "my-plan.md"}
        assert "my-research.md" not in filenames

    def test_research_dir_excluded_from_filesystem(self, client, docs_dir):
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(docs_dir)}):
            response = client.get("/api/docs")
        types = {item["doc_type"] for item in response.json()}
        assert "research" not in types

    def test_doc_type_inferred_from_path(self, client, docs_dir):
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(docs_dir)}):
            response = client.get("/api/docs")
        items = {item["filename"]: item for item in response.json()}
        assert items["my-design.md"]["doc_type"] == "design"
        assert items["my-plan.md"]["doc_type"] == "plan"

    def test_research_prompts_from_db_included(self, client, docs_dir, tmp_path):
        stub = tmp_path / "docs" / "research" / "r1.md"
        stub.parent.mkdir(parents=True, exist_ok=True)
        stub.write_text("# Prompt\n")
        prompt_row = {
            "registry_id": "aido-R-1",
            "doc_path": str(stub.relative_to(tmp_path)),
            "run_date": "2026-04-28T00:00:00+00:00",
            "created_at": "2026-04-28T00:00:00",
        }
        with (
            patch("aido.editor.server.get_research_prompts", return_value=[prompt_row]),
            patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}),
        ):
            response = client.get("/api/docs")
        types = {item["doc_type"] for item in response.json()}
        assert "research" in types
        rp = next(i for i in response.json() if i["doc_type"] == "research")
        assert rp["filename"] == "r1.md"

    def test_response_includes_required_fields(self, client, docs_dir):
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(docs_dir)}):
            response = client.get("/api/docs")
        item = response.json()[0]
        assert all(
            k in item
            for k in ("id", "path", "filename", "doc_type", "modified_at", "feedback_count")
        )

    def test_feedback_count_for_doc_with_pending_row(self, client, docs_dir, test_db):
        rel_path = str(next((docs_dir / "docs" / "designs").glob("*.md")).relative_to(docs_dir))
        insert_feedback(rel_path, "A comment", conn=test_db)
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(docs_dir)}):
            response = client.get("/api/docs")
        items = {item["path"]: item for item in response.json()}
        assert items[rel_path]["feedback_count"] == 1

    def test_readme_and_template_excluded(self, client, tmp_path):
        (tmp_path / "docs" / "plans").mkdir(parents=True)
        (tmp_path / "docs" / "plans" / "README.md").write_text("# Index\n")
        (tmp_path / "docs" / "plans" / "TEMPLATE.md").write_text("# Template\n")
        (tmp_path / "docs" / "plans" / "real-plan.md").write_text("# Plan\n")
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            response = client.get("/api/docs")
        filenames = {item["filename"] for item in response.json()}
        assert "README.md" not in filenames
        assert "TEMPLATE.md" not in filenames
        assert "real-plan.md" in filenames

    def test_hidden_dirs_excluded(self, client, docs_dir):
        (docs_dir / ".hidden").mkdir()
        (docs_dir / ".hidden" / "secret.md").write_text("# Secret\n")
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(docs_dir)}):
            response = client.get("/api/docs")
        filenames = {item["filename"] for item in response.json()}
        assert "secret.md" not in filenames

    def test_empty_dir_returns_empty_list(self, client, tmp_path):
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            response = client.get("/api/docs")
        assert response.json() == []


# ---------------------------------------------------------------------------
# GET /api/feedback
# ---------------------------------------------------------------------------


class TestListFeedback:
    def test_returns_200(self, client):
        response = client.get("/api/feedback")
        assert response.status_code == 200

    def test_empty_when_no_feedback(self, client):
        assert client.get("/api/feedback").json() == []

    def test_returns_pending_rows(self, client, test_db):
        insert_feedback("docs/a.md", "comment 1", conn=test_db)
        insert_feedback("docs/b.md", "comment 2", conn=test_db)
        response = client.get("/api/feedback")
        assert len(response.json()) == 2
        paths = {r["doc_path"] for r in response.json()}
        assert "docs/a.md" in paths
        assert "docs/b.md" in paths

    def test_excludes_addressed_feedback(self, client, test_db):
        insert_feedback("docs/a.md", "addressed", conn=test_db)
        row_id = get_feedback_for_doc("docs/a.md", conn=test_db)[0]["id"]
        from aido.editor.db import update_feedback_status

        update_feedback_status(row_id, "addressed", conn=test_db)
        assert client.get("/api/feedback").json() == []


# ---------------------------------------------------------------------------
# PATCH /api/feedback/:id
# ---------------------------------------------------------------------------


class TestPatchFeedback:
    def test_returns_200_on_valid_update(self, client, test_db):
        insert_feedback("docs/a.md", "fix this", conn=test_db)
        fid = get_feedback_for_doc("docs/a.md", conn=test_db)[0]["id"]
        response = client.patch(f"/api/feedback/{fid}", json={"status": "addressed"})
        assert response.status_code == 200
        assert response.json()["status"] == "addressed"

    def test_returns_404_for_nonexistent_id(self, client):
        response = client.patch("/api/feedback/9999", json={"status": "addressed"})
        assert response.status_code == 404


# ---------------------------------------------------------------------------
# GET /api/docs/:id  (Phase 3D)
# ---------------------------------------------------------------------------


DOC_PLAIN = "# Hello\nNo delimiters here.\n"
DOC_WITH_SECTIONS = (
    "# Intro\n"
    "Intro text.\n"
    '<!-- doc:region name="section_a" kind="replaceable" -->\n'
    "Editable content.\n"
    '<!-- /doc:region name="section_a" -->\n'
    "Footer text.\n"
)


class TestGetDocContent:
    def test_returns_200_for_existing_doc(self, client, tmp_path):
        md = tmp_path / "doc.md"
        md.write_text(DOC_PLAIN)
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            response = client.get("/api/docs/doc.md")
        assert response.status_code == 200

    def test_returns_raw_string(self, client, tmp_path):
        md = tmp_path / "doc.md"
        md.write_text(DOC_PLAIN)
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            response = client.get("/api/docs/doc.md")
        assert response.json()["raw_string"] == DOC_PLAIN

    def test_returns_etag(self, client, tmp_path):
        md = tmp_path / "doc.md"
        md.write_text(DOC_PLAIN)
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            response = client.get("/api/docs/doc.md")
        assert len(response.json()["etag"]) == 64  # SHA-256 hex

    def test_no_delimiters_returns_full_range(self, client, tmp_path):
        md = tmp_path / "doc.md"
        md.write_text(DOC_PLAIN)
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            response = client.get("/api/docs/doc.md")
        ranges = response.json()["metadata_ranges"]
        assert len(ranges) == 1
        assert ranges[0]["editable"] is True
        assert ranges[0]["start_line"] == 1

    def test_with_aido_sections_returns_named_ranges(self, client, tmp_path):
        md = tmp_path / "doc.md"
        md.write_text(DOC_WITH_SECTIONS)
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            response = client.get("/api/docs/doc.md")
        ranges = response.json()["metadata_ranges"]
        assert len(ranges) == 1
        assert ranges[0]["name"] == "section_a"
        assert ranges[0]["editable"] is True

    def test_immutable_region_marked_non_editable(self, client, tmp_path):
        """TASK-0 T-4.1: IMMUTABLE-kind regions surface as editable=False so
        the editor UI can gate writes."""
        md = tmp_path / "mixed.md"
        md.write_text(
            "# Intro\n"
            '<!-- doc:region name="body" kind="replaceable" -->\n'
            "editable\n"
            '<!-- /doc:region name="body" -->\n'
            '<!-- doc:region name="prompt" kind="immutable" -->\n'
            "frozen\n"
            '<!-- /doc:region name="prompt" -->\n'
        )
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            response = client.get("/api/docs/mixed.md")
        ranges = response.json()["metadata_ranges"]
        assert len(ranges) == 2
        by_name = {r["name"]: r for r in ranges}
        assert by_name["body"]["editable"] is True
        assert by_name["prompt"]["editable"] is False

    def test_generated_region_marked_non_editable(self):
        """Machine-generated regions are read-only to preserve their renderer ownership."""
        from aido.editor.server import _parse_metadata_ranges

        ranges = _parse_metadata_ranges(
            '<!-- doc:region name="loop_receipt" kind="generated" -->\n'
            "machine output\n"
            '<!-- /doc:region name="loop_receipt" -->\n',
        )

        assert [(r.name, r.start_line, r.end_line, r.editable) for r in ranges] == [
            ("loop_receipt", 1, 3, False)
        ]

    def test_returns_404_for_missing_doc(self, client, tmp_path):
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            response = client.get("/api/docs/nonexistent.md")
        assert response.status_code == 404

    def test_path_traversal_rejected(self, client, tmp_path):
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            response = client.get("/api/docs/../../etc/passwd")
        assert response.status_code in (403, 404)


# ---------------------------------------------------------------------------
# PUT /api/docs/:id  (Phase 3D)
# ---------------------------------------------------------------------------


class TestSaveDoc:
    def test_returns_200_on_valid_save(self, client, tmp_path):
        md = tmp_path / "doc.md"
        md.write_text(DOC_PLAIN)
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            get_resp = client.get("/api/docs/doc.md")
            etag = get_resp.json()["etag"]
            response = client.put(
                "/api/docs/doc.md",
                json={"content": "# Updated\n"},
                headers={"If-Match": etag},
            )
        assert response.status_code == 200
        assert "etag" in response.json()

    def test_content_written_to_disk(self, client, tmp_path):
        md = tmp_path / "doc.md"
        md.write_text(DOC_PLAIN)
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            etag = client.get("/api/docs/doc.md").json()["etag"]
            client.put(
                "/api/docs/doc.md", json={"content": "# Updated\n"}, headers={"If-Match": etag}
            )
        assert md.read_text() == "# Updated\n"

    def test_save_without_if_match_succeeds(self, client, tmp_path):
        md = tmp_path / "doc.md"
        md.write_text(DOC_PLAIN)
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            response = client.put("/api/docs/doc.md", json={"content": "# New\n"})
        assert response.status_code == 200

    def test_stale_etag_returns_409(self, client, tmp_path):
        md = tmp_path / "doc.md"
        md.write_text(DOC_PLAIN)
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            response = client.put(
                "/api/docs/doc.md",
                json={"content": "# New\n"},
                headers={"If-Match": "stale-etag-value"},
            )
        assert response.status_code == 409

    def test_new_etag_reflects_new_content(self, client, tmp_path):
        md = tmp_path / "doc.md"
        md.write_text(DOC_PLAIN)
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            etag = client.get("/api/docs/doc.md").json()["etag"]
            new_etag = client.put(
                "/api/docs/doc.md", json={"content": "# New\n"}, headers={"If-Match": etag}
            ).json()["etag"]
        assert new_etag != etag


# ---------------------------------------------------------------------------
# GET /api/docs/:id/events  (Phase 3G)
# ---------------------------------------------------------------------------

import asyncio


class _OneShotHandler:
    """Fake FileWatcher handler: fires once (if fire=True), then raises CancelledError
    to terminate the generator cleanly without blocking."""

    def __init__(self, fire: bool = True):
        self._fired = False
        self._fire = fire

    async def wait(self):
        if self._fire and not self._fired:
            self._fired = True
            return
        raise asyncio.CancelledError


class _FakeWatcher:
    def __init__(self, path: str, loop, fire: bool = True):
        self.handler = _OneShotHandler(fire=fire)

    def start(self):
        pass

    def stop(self):
        pass


class TestDocEventsSSE:
    def test_returns_404_for_missing_doc(self, client, tmp_path):
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            response = client.get("/api/docs/nonexistent.md/events")
        assert response.status_code == 404

    def test_path_traversal_rejected(self, client, tmp_path):
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            response = client.get("/api/docs/../../etc/passwd/events")
        assert response.status_code in (403, 404)

    def test_sse_content_type(self, client, tmp_path):
        """SSE endpoint advertises text/event-stream."""
        md = tmp_path / "doc.md"
        md.write_text(DOC_PLAIN)

        def no_fire(path, loop):
            return _FakeWatcher(path, loop, fire=False)

        with patch("aido.editor.watcher.FileWatcher", no_fire):
            with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
                with client.stream("GET", "/api/docs/doc.md/events") as resp:
                    assert resp.status_code == 200
                    assert "text/event-stream" in resp.headers.get("content-type", "")

    def test_sse_pushes_modified_event(self, client, tmp_path):
        """When watcher fires, the stream yields an SSE event named 'modified'."""
        md = tmp_path / "doc.md"
        md.write_text(DOC_PLAIN)

        def one_shot(path, loop):
            return _FakeWatcher(path, loop, fire=True)

        lines: list[str] = []
        with patch("aido.editor.watcher.FileWatcher", one_shot):
            with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
                with client.stream("GET", "/api/docs/doc.md/events") as resp:
                    assert resp.status_code == 200
                    for raw in resp.iter_lines():
                        line = raw.strip()
                        if line:
                            lines.append(line)
                        if any(ln.startswith("data:") for ln in lines):
                            break

        assert any(ln == "event: modified" for ln in lines)
        data_lines = [ln for ln in lines if ln.startswith("data:")]
        assert data_lines, "Expected at least one data: line"
        etag_value = data_lines[0].removeprefix("data:").strip()
        assert len(etag_value) == 64, f"Expected SHA-256 hex, got: {etag_value!r}"

    def test_sse_no_cache_header(self, client, tmp_path):
        """SSE response must include Cache-Control: no-cache."""
        md = tmp_path / "doc.md"
        md.write_text(DOC_PLAIN)

        def no_fire(path, loop):
            return _FakeWatcher(path, loop, fire=False)

        with patch("aido.editor.watcher.FileWatcher", no_fire):
            with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
                with client.stream("GET", "/api/docs/doc.md/events") as resp:
                    assert "no-cache" in resp.headers.get("cache-control", "")


# ---------------------------------------------------------------------------
# Suggestions (Phase 3E)
# ---------------------------------------------------------------------------

_SUGGESTION_PAYLOAD = {
    "original_text": "old",
    "suggested_text": "new",
    "char_start": 2,
    "char_end": 5,
}


class TestListSuggestions:
    def test_returns_empty_list_when_no_suggestions(self, client, tmp_path):
        md = tmp_path / "doc.md"
        md.write_text(DOC_PLAIN)
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            response = client.get("/api/docs/doc.md/suggestions")
        assert response.status_code == 200
        assert response.json() == []

    def test_path_traversal_rejected(self, client, tmp_path):
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            response = client.get("/api/docs/../../etc/passwd/suggestions")
        assert response.status_code in (403, 404)

    def test_returns_pending_suggestions(self, client, tmp_path, test_db):
        md = tmp_path / "doc.md"
        md.write_text(DOC_PLAIN)
        from aido.editor.db import insert_suggestion

        insert_suggestion("doc.md", "old", "new", 2, 5, conn=test_db)
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            response = client.get("/api/docs/doc.md/suggestions")
        assert len(response.json()) == 1
        row = response.json()[0]
        assert row["original_text"] == "old"
        assert row["suggested_text"] == "new"
        assert row["char_start"] == 2
        assert row["char_end"] == 5

    def test_excludes_resolved_suggestions(self, client, tmp_path, test_db):
        md = tmp_path / "doc.md"
        md.write_text(DOC_PLAIN)
        from aido.editor.db import insert_suggestion, update_suggestion_status

        sid = insert_suggestion("doc.md", "old", "new", 2, 5, conn=test_db)
        update_suggestion_status(sid, "accepted", conn=test_db)
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            response = client.get("/api/docs/doc.md/suggestions")
        assert response.json() == []


class TestCreateSuggestion:
    def test_returns_201_with_id(self, client, tmp_path):
        md = tmp_path / "doc.md"
        md.write_text(DOC_PLAIN)
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            response = client.post("/api/docs/doc.md/suggestions", json=_SUGGESTION_PAYLOAD)
        assert response.status_code == 201
        assert "id" in response.json()
        assert isinstance(response.json()["id"], int)

    def test_persists_to_db(self, client, tmp_path, test_db):
        md = tmp_path / "doc.md"
        md.write_text(DOC_PLAIN)
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            client.post("/api/docs/doc.md/suggestions", json=_SUGGESTION_PAYLOAD)
            rows = client.get("/api/docs/doc.md/suggestions").json()
        assert len(rows) == 1
        assert rows[0]["suggested_text"] == "new"

    def test_returns_404_for_missing_doc(self, client, tmp_path):
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            response = client.post("/api/docs/nonexistent.md/suggestions", json=_SUGGESTION_PAYLOAD)
        assert response.status_code == 404


class TestPatchSuggestion:
    def test_returns_200_on_accept(self, client, tmp_path, test_db):
        md = tmp_path / "doc.md"
        md.write_text(DOC_PLAIN)
        from aido.editor.db import insert_suggestion

        sid = insert_suggestion("doc.md", "old", "new", 2, 5, conn=test_db)
        response = client.patch(f"/api/suggestions/{sid}", json={"status": "accepted"})
        assert response.status_code == 200
        assert response.json()["status"] == "accepted"

    def test_returns_200_on_reject(self, client, tmp_path, test_db):
        md = tmp_path / "doc.md"
        md.write_text(DOC_PLAIN)
        from aido.editor.db import insert_suggestion

        sid = insert_suggestion("doc.md", "old", "new", 2, 5, conn=test_db)
        response = client.patch(f"/api/suggestions/{sid}", json={"status": "rejected"})
        assert response.status_code == 200
        assert response.json()["status"] == "rejected"

    def test_returns_404_for_nonexistent_id(self, client):
        response = client.patch("/api/suggestions/9999", json={"status": "accepted"})
        assert response.status_code == 404

    def test_accepted_suggestion_removed_from_pending(self, client, tmp_path, test_db):
        md = tmp_path / "doc.md"
        md.write_text(DOC_PLAIN)
        from aido.editor.db import insert_suggestion

        sid = insert_suggestion("doc.md", "old", "new", 2, 5, conn=test_db)
        client.patch(f"/api/suggestions/{sid}", json={"status": "accepted"})
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            rows = client.get("/api/docs/doc.md/suggestions").json()
        assert rows == []


# ---------------------------------------------------------------------------
# GET /api/docs/:id/comments  (Phase 3F)
# ---------------------------------------------------------------------------


class TestListDocComments:
    def test_returns_empty_list_when_no_comments(self, client, tmp_path):
        md = tmp_path / "doc.md"
        md.write_text(DOC_PLAIN)
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            response = client.get("/api/docs/doc.md/comments")
        assert response.status_code == 200
        assert response.json() == []

    def test_path_traversal_rejected(self, client, tmp_path):
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            response = client.get("/api/docs/../../etc/passwd/comments")
        assert response.status_code in (403, 404)

    def test_returns_pending_comments(self, client, tmp_path, test_db):
        md = tmp_path / "doc.md"
        md.write_text(DOC_PLAIN)
        insert_feedback("doc.md", "nice point", line_start=3, conn=test_db)
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            rows = client.get("/api/docs/doc.md/comments").json()
        assert len(rows) == 1
        assert rows[0]["comment"] == "nice point"
        assert rows[0]["line_start"] == 3

    def test_excludes_addressed_comments(self, client, tmp_path, test_db):
        md = tmp_path / "doc.md"
        md.write_text(DOC_PLAIN)
        from aido.editor.db import update_feedback_status

        fid = insert_feedback("doc.md", "resolved", line_start=1, conn=test_db)
        update_feedback_status(fid, "addressed", conn=test_db)
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            rows = client.get("/api/docs/doc.md/comments").json()
        assert rows == []


# ---------------------------------------------------------------------------
# POST /api/docs/:id/comments  (Phase 3F)
# ---------------------------------------------------------------------------


class TestCreateDocComment:
    def test_returns_201_with_id(self, client, tmp_path):
        md = tmp_path / "doc.md"
        md.write_text(DOC_PLAIN)
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            response = client.post(
                "/api/docs/doc.md/comments",
                json={"comment": "looks good", "line_start": 2, "line_end": 2},
            )
        assert response.status_code == 201
        assert "id" in response.json()

    def test_persists_to_db(self, client, tmp_path, test_db):
        md = tmp_path / "doc.md"
        md.write_text(DOC_PLAIN)
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            client.post(
                "/api/docs/doc.md/comments",
                json={"comment": "fix this", "line_start": 5},
            )
            rows = client.get("/api/docs/doc.md/comments").json()
        assert len(rows) == 1
        assert rows[0]["comment"] == "fix this"

    def test_general_comment_has_null_line_start(self, client, tmp_path, test_db):
        md = tmp_path / "doc.md"
        md.write_text(DOC_PLAIN)
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            client.post("/api/docs/doc.md/comments", json={"comment": "overall thoughts"})
            rows = client.get("/api/docs/doc.md/comments").json()
        assert rows[0]["line_start"] is None

    def test_returns_404_for_missing_doc(self, client, tmp_path):
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            response = client.post("/api/docs/missing.md/comments", json={"comment": "test"})
        assert response.status_code == 404


# ---------------------------------------------------------------------------
# POST /api/docs/:id/comments — blockquote injection (Phase 3F AC)
# ---------------------------------------------------------------------------


class TestCreateDocCommentFileInjection:
    def test_injects_blockquote_above_target_line(self, client, tmp_path):
        md = tmp_path / "doc.md"
        md.write_text("line 1\nline 2\nline 3\n")
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            response = client.post(
                "/api/docs/doc.md/comments",
                json={"comment": "fix this", "line_start": 2},
            )
        assert response.status_code == 201
        content = md.read_text()
        assert "> [!COMMENT]" in content
        assert "> fix this" in content

    def test_blockquote_inserted_before_target_line(self, client, tmp_path):
        md = tmp_path / "doc.md"
        md.write_text("line 1\nline 2\nline 3\n")
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            client.post("/api/docs/doc.md/comments", json={"comment": "note", "line_start": 2})
        lines = md.read_text().splitlines()
        comment_idx = next(i for i, ln in enumerate(lines) if "[!COMMENT]" in ln)
        # The original "line 2" is now after the comment block
        assert "line 2" in lines[comment_idx + 2] or "line 2" in "\n".join(lines[comment_idx:])

    def test_general_comment_does_not_modify_file(self, client, tmp_path):
        md = tmp_path / "doc.md"
        original = "line 1\nline 2\n"
        md.write_text(original)
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            client.post("/api/docs/doc.md/comments", json={"comment": "general thought"})
        assert md.read_text() == original

    def test_comment_still_persisted_to_db(self, client, tmp_path, test_db):
        md = tmp_path / "doc.md"
        md.write_text("line 1\nline 2\n")
        with patch.dict(os.environ, {"AIDO_PROJECT_ROOT": str(tmp_path)}):
            client.post(
                "/api/docs/doc.md/comments",
                json={"comment": "persisted", "line_start": 1},
            )
            rows = client.get("/api/docs/doc.md/comments").json()
        assert len(rows) == 1
        assert rows[0]["comment"] == "persisted"


# ---------------------------------------------------------------------------
# _infer_doc_type — "other" path
# ---------------------------------------------------------------------------


class TestInferDocType:
    def test_other_type_for_unrecognized_path(self):
        from aido.editor.server import _infer_doc_type

        assert _infer_doc_type("misc/notes.md") == "other"


# ---------------------------------------------------------------------------
# _is_dev_mode
# ---------------------------------------------------------------------------


class TestIsDevMode:
    def test_false_when_unset(self):
        from aido.editor.server import _is_dev_mode

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AIDO_DEV", None)
            assert _is_dev_mode() is False

    def test_false_when_zero(self):
        from aido.editor.server import _is_dev_mode

        with patch.dict(os.environ, {"AIDO_DEV": "0"}):
            assert _is_dev_mode() is False

    def test_true_when_one(self):
        from aido.editor.server import _is_dev_mode

        with patch.dict(os.environ, {"AIDO_DEV": "1"}):
            assert _is_dev_mode() is True


# ---------------------------------------------------------------------------
# _dev_proxy — 502 when Vite not running
# ---------------------------------------------------------------------------


class TestDevProxy:
    def test_returns_502_when_vite_not_running(self, client, tmp_path):
        with patch.dict(os.environ, {"AIDO_DEV": "1"}):
            response = client.get("/non-api-path")
        assert response.status_code == 502
        assert b"Vite dev server not running" in response.content
