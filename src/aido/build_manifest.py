"""Build manifest — cross-run state persistence for aido go.

Stores phase outputs (research, plan, implement, etc.) between separate
aido go invocations so that --from implement can pick up the plan from
a prior --to plan run.

TASK-0 T-03: manifests persist to the ``aido.build_manifests`` Postgres table
(was human-readable JSON files at ~/.aido/builds/{task-id}.json). The full
``asdict(manifest)`` is stored in the ``detail`` JSONB column (verbatim, so the
tz-aware UTC ISO ``created_at``/``updated_at`` strings round-trip without drift);
typed columns are mirrored alongside for analyzer queryability.
"""

from __future__ import annotations

import datetime
import os
from dataclasses import dataclass, field

# Legacy on-disk location — retained for the one-shot file→Postgres backfill (T-05).
BUILDS_DIR = os.path.join(os.path.expanduser("~"), ".aido", "builds")

# Phase output keys in pipeline order — used for injection logic
_PHASE_OUTPUT_KEYS = [
    ("research", "research_output"),
    ("plan", "plan_output"),
    ("implement", "implement_output"),
    ("verify", "verify_output"),
    ("review", "review_output"),
    ("pr", "pr_url"),
]


def _now_iso() -> str:
    """Current instant as a tz-aware UTC ISO-8601 string.

    These strings are parsed by ``_parse_iso`` straight into the tz-aware
    ``created_at``/``updated_at`` DB columns. While they were naive local time
    the column silently received a wall-clock reading with no offset, so
    manifests written in different zones (or across a DST boundary) were not
    mutually orderable and could appear to move backwards (DTZ005).
    """
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


@dataclass
class BuildManifest:
    """Persistent state for an aido go task across multiple runs."""

    task_id: str
    spec: str
    project_root: str = ""
    base_branch: str = "main"
    created_at: str = field(default_factory=_now_iso)
    updated_at: str = field(default_factory=_now_iso)
    status: str = "new"
    go_config: dict = field(default_factory=dict)
    research_output: dict | None = None
    plan_output: dict | None = None
    implement_output: dict | None = None
    verify_output: dict | None = None
    review_output: dict | None = None
    pr_url: str = ""
    runs: list[dict] = field(default_factory=list)


def manifest_path(task_id: str) -> str:
    """Return the file path for a task's manifest."""
    return os.path.join(BUILDS_DIR, f"{task_id}.json")


def _manifest_from_data(task_id: str, data: dict) -> BuildManifest:
    return BuildManifest(
        task_id=data.get("task_id", task_id),
        spec=data.get("spec", ""),
        project_root=data.get("project_root", ""),
        base_branch=data.get("base_branch", "main"),
        created_at=data.get("created_at", ""),
        updated_at=data.get("updated_at", ""),
        status=data.get("status", "new"),
        go_config=data.get("go_config", {}),
        research_output=data.get("research_output"),
        plan_output=data.get("plan_output"),
        implement_output=data.get("implement_output"),
        verify_output=data.get("verify_output"),
        review_output=data.get("review_output"),
        pr_url=data.get("pr_url", ""),
        runs=data.get("runs", []),
    )


def _parse_iso(value: str):
    try:
        return datetime.datetime.fromisoformat(value) if value else None
    except (ValueError, TypeError):
        return None


def load_manifest(task_id: str) -> BuildManifest | None:
    """Load a manifest from ``aido.build_manifests``. Returns None if not found.

    Reconstructs from the ``detail`` JSONB tail (the verbatim ``asdict``), so the
    ISO timestamps round-trip exactly (TASK-0 T-03).
    """
    from sqlalchemy import select

    from aido.db_engine import get_engine
    from aido.store_backend import best_effort, store_table

    def _op() -> BuildManifest | None:
        table = store_table("build_manifests")
        with get_engine().connect() as conn:
            row = conn.execute(select(table.c.detail).where(table.c.task_id == task_id)).first()
        if not row or not row[0]:
            return None
        return _manifest_from_data(task_id, row[0])

    return best_effort(_op, what="build_manifests.load")


def save_manifest(manifest: BuildManifest) -> str:
    """Persist a manifest to ``aido.build_manifests``. Returns a store identifier.

    Stores the full ``asdict`` in the ``detail`` JSONB tail (authoritative, zero
    timestamp drift) plus mirrored typed columns for analyzer queryability
    (TASK-0 T-03).
    """
    from dataclasses import asdict

    from aido.db_engine import get_engine
    from aido.store_backend import best_effort, store_table, utcnow

    data = asdict(manifest)

    def _op() -> None:
        table = store_table("build_manifests")
        phase_outputs = {
            "research": manifest.research_output,
            "plan": manifest.plan_output,
            "implement": manifest.implement_output,
            "verify": manifest.verify_output,
            "review": manifest.review_output,
        }
        values = {
            "task_id": manifest.task_id,
            "spec": manifest.spec,
            "project_root": manifest.project_root,
            "base_branch": manifest.base_branch,
            "status": manifest.status,
            "pr_url": manifest.pr_url,
            "created_at": _parse_iso(manifest.created_at) or utcnow(),
            "updated_at": _parse_iso(manifest.updated_at) or utcnow(),
            "phase_outputs": phase_outputs,
            "go_config": manifest.go_config,
            "runs": manifest.runs,
            "detail": data,
        }
        update_cols = [c for c in values if c != "task_id"]
        with get_engine().begin() as conn:
            if conn.dialect.name == "postgresql":
                from sqlalchemy.dialects.postgresql import insert as _insert
            else:
                from sqlalchemy.dialects.sqlite import insert as _insert
            stmt = _insert(table).values(**values)
            stmt = stmt.on_conflict_do_update(
                index_elements=["task_id"],
                set_={c: stmt.excluded[c] for c in update_cols},
            )
            conn.execute(stmt)

    best_effort(_op, what="build_manifests.save")
    return f"aido.build_manifests[{manifest.task_id}]"


def compute_status(manifest: BuildManifest) -> str:
    """Derive status from which phase outputs are populated."""
    if manifest.pr_url:
        return "pr_created"
    if manifest.review_output:
        return "reviewed"
    if manifest.verify_output:
        return "verified"
    if manifest.implement_output:
        return "implemented"
    if manifest.plan_output:
        return "planned"
    if manifest.research_output:
        return "researched"
    return "new"


def update_manifest_from_state(
    manifest: BuildManifest,
    state: dict,
    thread_id: str,
    phases: list[str],
) -> BuildManifest:
    """Merge graph outputs from state into manifest.

    Only overwrites a phase output if state has a non-empty value for it.
    Appends a run entry and recomputes status. A run that ended with
    ``halt_reason`` set saves status ``"failed"`` and the reason on its run entry.
    """
    # Update phase outputs (only if state has non-empty values)
    for _phase, key in _PHASE_OUTPUT_KEYS:
        value = state.get(key)
        if key == "pr_url":
            if value:
                manifest.pr_url = value
        elif value and isinstance(value, dict) and len(value) > 0:
            setattr(manifest, key, value)

    # Update go_config if present
    go_config = state.get("go_config")
    if go_config and isinstance(go_config, dict):
        manifest.go_config = go_config

    halt_reason = state.get("halt_reason") or ""
    run_entry = {
        "thread_id": thread_id,
        "phases": phases,
        "started_at": manifest.updated_at,
        "completed_at": _now_iso(),
    }
    if halt_reason:
        run_entry["halt_reason"] = halt_reason
    manifest.runs.append(run_entry)

    manifest.updated_at = _now_iso()
    manifest.status = "failed" if halt_reason else compute_status(manifest)
    return manifest


def inject_manifest_into_state(
    manifest: BuildManifest,
    state: dict,
) -> dict:
    """Copy prior phase outputs from manifest into initial state.

    Only injects outputs for phases BEFORE the start_from phase.
    If no start_from in state, returns state unchanged.
    """
    start_from = state.get("start_from", "")
    if not start_from:
        return state

    # Find the index of start_from in phase order
    phase_names = [p for p, _k in _PHASE_OUTPUT_KEYS]
    if start_from not in phase_names:
        return state

    start_idx = phase_names.index(start_from)

    # Inject all phases before start_from
    for i, (_phase, key) in enumerate(_PHASE_OUTPUT_KEYS):
        if i >= start_idx:
            break
        value = getattr(manifest, key, None) if key != "pr_url" else manifest.pr_url
        if value is not None and value != "":
            state[key] = value

    return state
