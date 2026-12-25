"""FastAPI server for the aido editor.

In production: serves pre-compiled React assets from editor/static/.
In dev mode (AIDO_DEV=1): reverse-proxies non-API requests to Vite dev server on localhost:5173.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
from importlib.resources import files
from pathlib import Path

import httpx
from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from aido.editor.db import (
    get_all_pending_feedback,
    get_feedback_for_doc,
    get_research_prompts,
    get_suggestions_for_doc,
    insert_feedback,
    insert_suggestion,
    update_feedback_status,
    update_suggestion_status,
)
from aido.editor.models import (
    DocContent,
    DocListItem,
    DocSaveRequest,
    FeedbackCreateRequest,
    FeedbackRow,
    FeedbackStatusUpdate,
    HealthResponse,
    MetadataRange,
    SuggestionCreateRequest,
    SuggestionRow,
    SuggestionStatusUpdate,
)

_STATIC_DIR = files("aido.editor").joinpath("static")
_DEV_VITE_URL = "http://localhost:5173"

app = FastAPI(title="aido editor", docs_url=None, redoc_url=None)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok")


def _infer_doc_type(path: str) -> str:
    """Infer document type from path prefix."""
    p = path.replace("\\", "/")
    if "/research/" in p:
        return "research"
    if "/designs/" in p:
        return "design"
    if "/plans/" in p:
        return "plan"
    return "other"


@app.get("/api/docs", response_model=list[DocListItem])
async def list_docs() -> list[DocListItem]:
    """Return plan/design docs from the filesystem and research prompts from the DB."""
    from datetime import datetime

    project_root = os.environ.get("AIDO_PROJECT_ROOT", os.getcwd())
    root = Path(project_root)
    items: list[DocListItem] = []

    for subdir in ("docs/plans", "docs/designs"):
        subroot = root / subdir
        if not subroot.exists():
            continue
        for md_path in sorted(subroot.rglob("*.md")):
            parts = md_path.relative_to(root).parts
            if any(p.startswith(".") for p in parts):
                continue
            if md_path.name in ("README.md", "TEMPLATE.md"):
                continue
            rel = str(md_path.relative_to(root))
            stat = md_path.stat()
            feedback = get_feedback_for_doc(rel, status="pending")
            items.append(
                DocListItem(
                    id=rel,
                    path=rel,
                    filename=md_path.name,
                    doc_type=_infer_doc_type(rel),
                    modified_at=stat.st_mtime,
                    feedback_count=len(feedback),
                )
            )

    for row in get_research_prompts():
        doc_path = row.get("doc_path") or ""
        registry_id = row.get("registry_id") or str(row.get("id", ""))
        raw_ts = row.get("run_date") or row.get("created_at") or ""
        try:
            ts = datetime.fromisoformat(raw_ts).timestamp()
        except Exception:  # noqa: BLE001 — timestamp parse failure falls back to 0.0 (epoch)
            ts = 0.0
        feedback = get_feedback_for_doc(doc_path, status="pending") if doc_path else []
        items.append(
            DocListItem(
                id=doc_path or f"__research__/{registry_id}",
                path=doc_path,
                filename=Path(doc_path).name if doc_path else registry_id,
                doc_type="research",
                modified_at=ts,
                feedback_count=len(feedback),
            )
        )

    return items


@app.get("/api/feedback", response_model=list[FeedbackRow])
async def list_feedback() -> list[FeedbackRow]:
    """Return all pending feedback rows across all docs."""
    rows = get_all_pending_feedback()
    return [FeedbackRow(**r) for r in rows]


@app.patch("/api/feedback/{feedback_id}", status_code=200)
async def patch_feedback(feedback_id: int, body: FeedbackStatusUpdate) -> dict:
    """Update the status of a feedback row."""
    ok = update_feedback_status(feedback_id, body.status)
    if not ok:
        raise HTTPException(status_code=404, detail="Feedback item not found")
    return {"id": feedback_id, "status": body.status}


# ---------------------------------------------------------------------------
# Doc content (Phase 3D)
# ---------------------------------------------------------------------------


def _compute_etag(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _resolve_doc_path(doc_id: str) -> Path:
    project_root = os.environ.get("AIDO_PROJECT_ROOT", os.getcwd())
    doc_path = (Path(project_root) / doc_id).resolve()
    root = Path(project_root).resolve()
    if not str(doc_path).startswith(str(root)):
        raise HTTPException(status_code=403, detail="Path traversal not allowed")
    return doc_path


def _parse_metadata_ranges(raw: str) -> list[MetadataRange]:
    """Parse doc:region delimiters and return editable line ranges.

    TASK-0 T-4.1: replaced the legacy regex parser with a call to the shared
    RegionWriter parser. IMMUTABLE regions surface as editable=False so the
    editor UI can gate writes; everything else stays editable. F-05 fix:
    parse failures now produce a `__malformed__` range with an editable=True
    sentinel so the UI can banner the broken-marker case — silent fallback
    to "everything editable" would otherwise hide drift from the validator.
    """
    import structlog

    from aido.doc_contract import (
        RegionKind,
        parse_regions,
    )
    from aido.doc_contract.exceptions import DocContractError

    log = structlog.get_logger("aido.editor.server")
    try:
        regions = parse_regions(raw)
    except DocContractError as exc:
        log.warning(
            "editor_parse_failed",
            error_type=type(exc).__name__,
            error_msg=str(exc),
        )
        return [
            MetadataRange(
                name="__malformed__",
                start_line=1,
                end_line=len(raw.splitlines()) or 1,
                editable=True,
            )
        ]
    if not regions:
        # Marker-less doc — render whole-file editable but log a warning so
        # post-cutover drift is observable in the editor server's stream.
        log.warning(
            "editor_marker_less_doc_opened",
            length=len(raw),
        )
        return [
            MetadataRange(
                name="__all__",
                start_line=1,
                end_line=len(raw.splitlines()) or 1,
                editable=True,
            )
        ]
    return [
        MetadataRange(
            name=r.name,
            start_line=r.open_line,
            end_line=r.close_line,
            editable=(r.kind not in {RegionKind.IMMUTABLE, RegionKind.GENERATED}),
        )
        for r in regions
    ]


# ---------------------------------------------------------------------------
# Doc-scoped feedback (Phase 3F)
# Must be registered before the generic {doc_id:path} routes.
# ---------------------------------------------------------------------------


@app.get("/api/docs/{doc_id:path}/comments", response_model=list[FeedbackRow])
async def list_doc_feedback(doc_id: str) -> list[FeedbackRow]:
    """Return all pending feedback rows for a specific document."""
    _resolve_doc_path(doc_id)
    rows = get_feedback_for_doc(doc_id, status="pending")
    return [FeedbackRow(**r) for r in rows]


@app.post("/api/docs/{doc_id:path}/comments", status_code=201)
async def create_doc_feedback(doc_id: str, body: FeedbackCreateRequest) -> dict:
    """Persist a new comment/feedback for a document.

    If line_start is given, splices a > [!COMMENT] blockquote above that line in the file
    so the comment is visible in the markdown source and triggers watchdog/SSE reload.
    """
    doc_path = _resolve_doc_path(doc_id)
    if not doc_path.exists():
        raise HTTPException(status_code=404, detail="Document not found")

    if body.line_start is not None:
        raw = doc_path.read_text(encoding="utf-8")
        lines = raw.splitlines(keepends=True)
        insert_idx = max(0, body.line_start - 1)  # line_start is 1-indexed
        comment_block = f"> [!COMMENT]\n> {body.comment}\n\n"
        lines.insert(insert_idx, comment_block)
        doc_path.write_text("".join(lines), encoding="utf-8")

    fid = insert_feedback(doc_id, body.comment, body.line_start, body.line_end, body.edited_text)
    return {"id": fid}


# ---------------------------------------------------------------------------
# Suggestions (Phase 3E)
# Must be registered before the generic {doc_id:path} routes.
# ---------------------------------------------------------------------------


@app.get("/api/docs/{doc_id:path}/suggestions", response_model=list[SuggestionRow])
async def list_suggestions(doc_id: str) -> list[SuggestionRow]:
    """Return all pending suggestions for a document."""
    _resolve_doc_path(doc_id)  # validates path (403 on traversal)
    rows = get_suggestions_for_doc(doc_id, status="pending")
    return [SuggestionRow(**r) for r in rows]


@app.post("/api/docs/{doc_id:path}/suggestions", status_code=201)
async def create_suggestion(doc_id: str, body: SuggestionCreateRequest) -> dict:
    """Persist a new suggestion for a document."""
    doc_path = _resolve_doc_path(doc_id)
    if not doc_path.exists():
        raise HTTPException(status_code=404, detail="Document not found")
    sid = insert_suggestion(
        doc_id,
        body.original_text,
        body.suggested_text,
        body.char_start,
        body.char_end,
        body.context_before,
        body.context_after,
    )
    return {"id": sid}


@app.patch("/api/suggestions/{suggestion_id}", status_code=200)
async def patch_suggestion(suggestion_id: int, body: SuggestionStatusUpdate) -> dict:
    """Update the status of a suggestion (accepted | rejected)."""
    ok = update_suggestion_status(suggestion_id, body.status)
    if not ok:
        raise HTTPException(status_code=404, detail="Suggestion not found")
    return {"id": suggestion_id, "status": body.status}


# ---------------------------------------------------------------------------
# File sync — SSE endpoint (Phase 3G)
# Must be registered before the generic GET /api/docs/{doc_id:path} route so
# that Starlette matches /events suffix before the greedy path converter.
# ---------------------------------------------------------------------------

_watchers: dict[str, object] = {}  # doc_id → FileWatcher


@app.get("/api/docs/{doc_id:path}/events")
async def doc_events(doc_id: str) -> StreamingResponse:
    """SSE stream: pushes a 'modified' event when the watched file changes on disk."""
    from aido.editor.watcher import FileWatcher

    doc_path = _resolve_doc_path(doc_id)
    if not doc_path.exists():
        raise HTTPException(status_code=404, detail="Document not found")

    loop = asyncio.get_event_loop()
    watcher = FileWatcher(str(doc_path), loop)
    watcher.start()

    async def event_generator():
        try:
            while True:
                await watcher.handler.wait()
                new_etag = _compute_etag(doc_path.read_text(encoding="utf-8"))
                yield f"event: modified\ndata: {new_etag}\n\n"
        except asyncio.CancelledError:
            pass
        finally:
            watcher.stop()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/docs/{doc_id:path}", response_model=DocContent)
async def get_doc(doc_id: str) -> DocContent:
    """Return raw file content, AIDO section metadata, and ETag.

    AD-4: when the doc has no doc:region markers, sets `needs_migration=True`
    and includes a `migration_hint` with the repair command. The React UI should
    render a migration-prompt screen instead of the normal editor in this case.
    """
    doc_path = _resolve_doc_path(doc_id)
    if not doc_path.exists():
        raise HTTPException(status_code=404, detail="Document not found")

    raw = doc_path.read_text(encoding="utf-8")
    etag = _compute_etag(raw)
    metadata_ranges = _parse_metadata_ranges(raw)

    # AD-4: detect marker-less docs (sentinels returned by _parse_metadata_ranges).
    marker_less = len(metadata_ranges) == 1 and metadata_ranges[0].name in (
        "__all__",
        "__malformed__",
    )
    if marker_less:
        needs_migration = True
        migration_hint = (
            f"This document has no aido region markers. "
            f"Run `aido migrate-doc --apply {doc_id}` to add them, "
            f"then reload the editor."
        )
    else:
        needs_migration = False
        migration_hint = ""

    return DocContent(
        raw_string=raw,
        metadata_ranges=metadata_ranges,
        etag=etag,
        needs_migration=needs_migration,
        migration_hint=migration_hint,
    )


@app.put("/api/docs/{doc_id:path}", status_code=200)
async def save_doc(
    doc_id: str,
    body: DocSaveRequest,
    if_match: str | None = Header(default=None, alias="If-Match"),
) -> dict:
    """Save updated doc content with optimistic concurrency via ETag."""
    doc_path = _resolve_doc_path(doc_id)
    if not doc_path.exists():
        raise HTTPException(status_code=404, detail="Document not found")

    current = doc_path.read_text(encoding="utf-8")
    current_etag = _compute_etag(current)

    if if_match is not None and if_match != current_etag:
        raise HTTPException(status_code=409, detail="ETag mismatch — file modified externally")

    doc_path.write_text(body.content, encoding="utf-8")
    new_etag = _compute_etag(body.content)
    return {"etag": new_etag}


def _is_dev_mode() -> bool:
    return os.environ.get("AIDO_DEV", "").strip() not in ("", "0", "false")


def _mount_static() -> None:
    """Mount pre-compiled React assets. Only called when not in dev mode."""
    if _STATIC_DIR.is_dir():
        app.mount("/", StaticFiles(directory=str(_STATIC_DIR), html=True), name="static")


@app.middleware("http")
async def _dev_proxy(request: Request, call_next):
    """In AIDO_DEV mode, proxy non-API requests to Vite dev server."""
    if not _is_dev_mode() or request.url.path.startswith("/api"):
        return await call_next(request)

    vite_url = f"{_DEV_VITE_URL}{request.url.path}"
    if request.url.query:
        vite_url = f"{vite_url}?{request.url.query}"

    # Vite is always loopback: never route it through an ambient HTTP(S)_PROXY.
    async with httpx.AsyncClient(trust_env=False) as client:
        try:
            proxied = await client.request(
                method=request.method,
                url=vite_url,
                headers={k: v for k, v in request.headers.items() if k.lower() != "host"},
                content=await request.body(),
                follow_redirects=True,
            )
            return Response(
                content=proxied.content,
                status_code=proxied.status_code,
                headers=dict(proxied.headers),
                media_type=proxied.headers.get("content-type"),
            )
        except (httpx.ConnectError, httpx.ReadTimeout, httpx.ConnectTimeout):
            return Response(
                content=b"Vite dev server not running. Start it with: npm --prefix editor-ui run dev",
                status_code=502,
                media_type="text/plain",
            )


# Mount static files when not in dev mode (called at module load time so
# StaticFiles is registered before any request comes in).
if not _is_dev_mode():
    _mount_static()


def create_app(doc_path: str | None = None) -> FastAPI:
    """Return the configured FastAPI app. Accepts optional doc_path for future use."""
    return app
