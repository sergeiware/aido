"""Cross-run persistence for the provenance ledger (TASK-0 T-08 / D7).

A research doc evolves across ``--refine`` runs; re-validating every claim each
run wastes tokens. The ledger persists to a git-tracked ``<doc>.provenance.jsonl``
sidecar and is reconciled incrementally by content hash:

    carry-forward = active ∩ prior   → reuse the prior verdict (no re-validation)
    validate      = active − prior   → new/changed claims hit the validator (T-05)
    mark-dropped  = prior − active   → kept for history, stamped dropped_commit

Identity is ``claim_hash`` (see provenance.make_claim_hash): a claim is "the same"
while its normalized text + URL + quote are unchanged; any of those changing mints
a new hash and triggers re-validation. No platform integration/DB dependency (avoids the
TASK-0 silent-degradation class).
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import structlog

from aido.research.provenance import ProvenanceEntry

log = structlog.get_logger("aido.research.provenance_sidecar")


def sidecar_path(doc_path: str) -> str:
    """Return the sidecar path for a research doc: ``<doc>.provenance.jsonl``.

    ``docs/research/foo.md`` → ``docs/research/foo.provenance.jsonl``.

    Always uses forward slashes (``as_posix``) so the path is stable across
    platforms — the sidecar path is written into docs / git-tracked and must not
    vary by OS (``str(Path(...))`` yields backslashes on Windows).
    """
    return Path(doc_path).with_suffix(".provenance.jsonl").as_posix()


def load_sidecar(doc_path: str) -> list[ProvenanceEntry]:
    """Load prior ledger entries from the sidecar (``[]`` if absent/empty/corrupt)."""
    path = sidecar_path(doc_path)
    if not os.path.exists(path):
        return []
    entries: list[ProvenanceEntry] = []
    try:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError:
                    log.warning("provenance_sidecar_bad_line", path=path)
                    continue
                if isinstance(obj, dict):
                    entries.append(obj)  # type: ignore[arg-type]
    except OSError as exc:
        log.warning("provenance_sidecar_read_failed", path=path, error=str(exc))
        return []
    return entries


def save_sidecar(doc_path: str, ledger: list[ProvenanceEntry]) -> str:
    """Write the ledger to the sidecar as JSONL (one entry per line). Returns the path."""
    path = sidecar_path(doc_path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.writelines(
            json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n" for entry in ledger
        )
    os.replace(tmp, path)
    return path


def current_commit(doc_path: str | None = None) -> str:
    """Best-effort short git commit SHA for version stamping ("" if unavailable)."""
    cwd = os.path.dirname(doc_path) if doc_path else None
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd or None,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:  # noqa: BLE001, S110 — git SHA fetch failure returns empty string; sidecar written without commit anchor
        pass
    return ""


def reconcile(
    prior: list[ProvenanceEntry],
    active: list[ProvenanceEntry],
    *,
    commit: str,
) -> dict:
    """Reconcile this run's active entries against the prior sidecar (D7).

    Returns ``{"carried": [...], "to_validate": [...], "dropped": [...]}``:
      - carried: active entries whose hash matched a *validated* prior entry — the
        prior verdict/model + first_seen_commit are carried forward, last_seen
        bumped to ``commit`` (these skip re-validation: the token saving).
      - to_validate: active entries with no validated prior match — stamped first/
        last_seen=commit, no verdict yet (the validator fills it).
      - dropped: prior entries no longer active — stamped dropped_commit (once),
        verdict retained for history.
    """
    prior_by_hash = {e["claim_hash"]: e for e in prior if e.get("claim_hash")}
    active_hashes: set[str] = set()
    carried: list[ProvenanceEntry] = []
    to_validate: list[ProvenanceEntry] = []

    for entry in active:
        digest = entry.get("claim_hash")
        if not digest:
            continue
        active_hashes.add(digest)
        match = prior_by_hash.get(digest)
        if match and match.get("verdict"):
            carried.append(
                {
                    **entry,
                    "verdict": match["verdict"],
                    "model": match.get("model", ""),
                    "first_seen_commit": match.get("first_seen_commit") or commit,
                    "last_seen_commit": commit,
                    "dropped_commit": "",
                }
            )
        else:
            to_validate.append(
                {
                    **entry,
                    "first_seen_commit": commit,
                    "last_seen_commit": commit,
                    "dropped_commit": "",
                }
            )

    dropped: list[ProvenanceEntry] = []
    for digest, prior_entry in prior_by_hash.items():
        if digest not in active_hashes:
            carried_drop = dict(prior_entry)
            if not carried_drop.get("dropped_commit"):
                carried_drop["dropped_commit"] = commit
            dropped.append(carried_drop)  # type: ignore[arg-type]

    return {"carried": carried, "to_validate": to_validate, "dropped": dropped}
