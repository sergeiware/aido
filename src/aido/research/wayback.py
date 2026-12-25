"""URL live-validation stamping + Wayback archival fallback (TASK-0 T-05, D6/D7).

D7 is *mandatory + non-blocking*: every cited URL gets a recorded liveness result and
an in-line stamp, but a dead URL flags rather than fails. This module:

- **reuses** ``provenance_validate_url.validate_url_live`` (the TASK-0 live-check
  primitive) — it does NOT re-implement HTTP liveness;
- adds the **net-new** ``wayback_lookup`` (archive.org availability API) — there is no
  Wayback/archive.org code elsewhere in the tree — to find a snapshot for a dead URL;
- ``stamp_source_entry`` renders the D6 annotate-don't-replace policy: live → access
  stamp; dead + snapshot → keep the original URL and *append* the archival link; dead +
  no snapshot → flag dead inline + the ``[no online source located]`` marker (never drop).

``wayback_lookup`` mirrors ``validate_url_live``'s discipline: network-bounded, fully
mockable, and **never raises** (a lookup failure is recorded as a miss).
"""

from __future__ import annotations

import re

import structlog

log = structlog.get_logger("aido.research.wayback")

_WAYBACK_API = "https://archive.org/wayback/available"
_HEADERS = {"User-Agent": "aido-research/2.0 (TASK-0 archival-fallback)"}

# Suffixes a prior stamp may have left — stripped so stamping is idempotent.
_STAMP_RE = re.compile(
    r"\s*(?:Verified accessible \(HTTP \d+\)[^.]*\.|"
    r"\[source unreachable[^\]]*\][^.]*\.?|"
    r"\[no online source located\][^.]*\.?)\s*$"
)


def wayback_lookup(url: str, *, timeout_s: int = 10) -> dict:
    """Find the closest Wayback snapshot for ``url`` (never raises).

    Returns ``{url, available, snapshot_url, snapshot_timestamp}``. A network error,
    missing snapshot, or non-http URL yields ``available=False`` (a miss).
    """
    record = {"url": url, "available": False, "snapshot_url": "", "snapshot_timestamp": ""}
    if not url or not url.lower().startswith(("http://", "https://")):
        return record
    try:
        import httpx
    except Exception as exc:  # noqa: BLE001
        log.warning("wayback_httpx_unavailable", error=str(exc))
        return record
    try:
        with httpx.Client(follow_redirects=True, timeout=timeout_s, headers=_HEADERS) as client:
            resp = client.get(_WAYBACK_API, params={"url": url})
            data = resp.json()
        closest = (data.get("archived_snapshots") or {}).get("closest") or {}
        if closest.get("available") and closest.get("url"):
            record["available"] = True
            record["snapshot_url"] = closest["url"]
            record["snapshot_timestamp"] = closest.get("timestamp", "")
    except Exception as exc:  # noqa: BLE001 — recorded as a miss, never raised
        log.warning("wayback_lookup_failed", url=url, error=str(exc))
    log.info("wayback_lookup", url=url, available=record["available"])
    return record


def _fmt_wayback_ts(ts: str) -> str:
    """``20230615123456`` → ``2023-06-15`` (best-effort; returns input if unparsable)."""
    if len(ts) >= 8 and ts[:8].isdigit():
        return f"{ts[0:4]}-{ts[4:6]}-{ts[6:8]}"
    return ts


def _strip_stamp(entry: str) -> str:
    """Remove a prior access/archival stamp so re-stamping is idempotent."""
    prev = None
    out = entry
    while out != prev:
        prev = out
        out = _STAMP_RE.sub("", out).rstrip()
    return out


def stamp_source_entry(entry: str, live: dict, *, today: str, wayback: dict | None = None) -> str:
    """Annotate a source entry with its liveness result (D6/D7 annotate-don't-replace).

    ``live`` is a ``validate_url_live`` record (reused — no second fetch here). ``today``
    is passed in (deterministic). Idempotent: re-stamping replaces a prior stamp.
    """
    base = _strip_stamp(entry).rstrip()
    status = live.get("http_status", 0)
    if live.get("validated_live"):
        return f"{base} Verified accessible (HTTP {status}) {today}."
    if wayback and wayback.get("available"):
        snap_date = _fmt_wayback_ts(wayback.get("snapshot_timestamp", ""))
        return (
            f"{base} [source unreachable (HTTP {status}) {today}] "
            f"Archived: {wayback['snapshot_url']} ({snap_date})."
        )
    return f"{base} [no online source located] (unreachable HTTP {status} as of {today})."
