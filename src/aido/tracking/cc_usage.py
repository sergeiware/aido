"""Claude Code usage event ingestion.

Scans CC conversation JSONL files for new message events and POSTs them
to the platform integration REST API for quota tracking.

Cursor: ~/.aido/cc-usage.cursor — tracks the last processed byte offset
per JSONL file (keyed by file path). Idempotent: replaying already-ingested
events is safe (server side-effects safe-upserts on event ID).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from aido.optional_deps import platform_env

_CURSOR_PATH = Path(os.environ.get("AIDO_DATA_DIR", Path.home() / ".aido")) / "cc-usage.cursor"
_PROJECTS_DIR = Path.home() / ".claude" / "projects"


def _load_cursor() -> dict[str, int]:
    """Load byte-offset cursor from disk. Returns empty dict if missing."""
    try:
        return json.loads(_CURSOR_PATH.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _save_cursor(cursor: dict[str, int]) -> None:
    """Persist cursor to disk atomically."""
    _CURSOR_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = _CURSOR_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(cursor))
    tmp.replace(_CURSOR_PATH)


def _scan_jsonl_events(
    jsonl_path: Path,
    offset: int,
    aido_run_id: str | None,
) -> tuple[list[dict[str, Any]], int]:
    """Read new events from a CC JSONL file starting at byte offset.

    Returns (events, new_offset). Events are raw dicts from the JSONL lines.
    Only lines parseable as JSON dicts are included.
    """
    events: list[dict[str, Any]] = []
    try:
        with open(jsonl_path, "rb") as f:
            f.seek(offset)
            while True:
                line = f.readline()
                if not line:
                    break
                try:
                    obj = json.loads(line.decode("utf-8", errors="replace"))
                    if isinstance(obj, dict):
                        if aido_run_id:
                            obj["aido_run_id"] = aido_run_id
                        events.append(obj)
                except json.JSONDecodeError:
                    pass
            new_offset = f.tell()
    except (FileNotFoundError, PermissionError, OSError):
        new_offset = offset
    return events, new_offset


def _cc_session_id_from_path(path: Path) -> str:
    """Extract the CC session UUID from the JSONL file path."""
    return path.stem


def push_cc_events_async(
    aido_run_id: str | None = None,
    tmux_session: str | None = None,
    timeout_s: float = 5.0,
) -> int:
    """Scan CC JSONL event files and POST new events to platform integration.

    Reads from ~/.claude/projects/*/*.jsonl starting at the cursor.
    POSTs batches to POST /api/v1/usage/cc/ingest.
    Advances cursor on success.

    Args:
        aido_run_id: Current aido run ID to annotate events with.
        tmux_session: Tmux session name for context.
        timeout_s: HTTP request timeout per batch.

    Returns:
        Number of events posted.
    """
    base = (platform_env("API_URL") or "").rstrip("/")
    api_key = platform_env("API_KEY") or ""
    if not base or not api_key:
        return 0

    try:
        import httpx
    except ImportError:
        return 0

    cursor = _load_cursor()
    all_events: list[dict[str, Any]] = []
    new_cursor: dict[str, int] = dict(cursor)

    if not _PROJECTS_DIR.exists():
        return 0

    for jsonl_path in sorted(_PROJECTS_DIR.rglob("*.jsonl")):
        key = str(jsonl_path)
        offset = cursor.get(key, 0)
        events, new_offset = _scan_jsonl_events(jsonl_path, offset, aido_run_id)

        cc_session_id = _cc_session_id_from_path(jsonl_path)
        for ev in events:
            ev["cc_session_id"] = cc_session_id
            if tmux_session:
                ev["tmux_session"] = tmux_session

        all_events.extend(events)
        new_cursor[key] = new_offset

    if not all_events:
        _save_cursor(new_cursor)
        return 0

    payload = {
        "events": all_events,
        "ingested_at": time.time(),
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    try:
        r = httpx.post(
            f"{base}/api/v1/usage/cc/ingest",
            json=payload,
            headers=headers,
            timeout=timeout_s,
        )
        if r.status_code in (200, 201, 204):
            _save_cursor(new_cursor)
            return len(all_events)
        # On server error: do not advance cursor (retry on next call)
        return 0
    except Exception:  # noqa: BLE001 — usage ingest failure returns 0 (no events recorded); cursor not advanced
        return 0
