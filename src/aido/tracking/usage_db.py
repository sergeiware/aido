"""SQLAlchemy-backed usage database for aido research runs.

Provides local tracking on machines without platform integration infrastructure and optional
REST forwarding when platform integration is available.

Backend selection via AIDO_USAGE_BACKEND env var:
  auto (default) | local | platform | disabled
"""

from __future__ import annotations

import json
import os
import time
import uuid
from abc import ABC, abstractmethod
from pathlib import Path

import structlog
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from aido.optional_deps import platform_env
from aido.provider_config import METERED_API_ROUTE, normalize_route_label

log = structlog.get_logger("aido.tracking.usage_db")

# ---------------------------------------------------------------------------
# Pricing table (per-million-token USD)
# ---------------------------------------------------------------------------

_PRICING: dict[str, dict[str, float]] = {
    "claude-opus-5": {
        "input": 5.00,
        "output": 25.00,
        "cache_read": 0.50,
        "cache_write": 6.25,
    },
    "claude-opus-4-8": {
        "input": 15.00,
        "output": 75.00,
        "cache_read": 1.50,
        "cache_write": 18.75,
    },
    "claude-opus-4-7": {
        "input": 15.00,
        "output": 75.00,
        "cache_read": 1.50,
        "cache_write": 18.75,
    },
    "claude-sonnet-5": {
        "input": 2.00,
        "output": 10.00,
        "cache_read": 0.20,
        "cache_write": 2.50,
    },
    "claude-sonnet-4-6": {
        "input": 3.00,
        "output": 15.00,
        "cache_read": 0.30,
        "cache_write": 3.75,
    },
    "claude-haiku-4-5-20251001": {
        "input": 0.80,
        "output": 4.00,
        "cache_read": 0.08,
        "cache_write": 1.00,
    },
    "claude-haiku-4-5": {
        "input": 0.80,
        "output": 4.00,
        "cache_read": 0.08,
        "cache_write": 1.00,
    },
}


def _load_pricing() -> dict[str, dict[str, float]]:
    """Return pricing table, optionally overridden by AIDO_MODEL_PRICING_JSON."""
    override = os.environ.get("AIDO_MODEL_PRICING_JSON")
    if override:
        try:
            return json.loads(override)
        except (json.JSONDecodeError, TypeError):
            log.warning("pricing_override_invalid", raw=override[:200] if override else "")
    return _PRICING


# ---------------------------------------------------------------------------
# Cost computation
# ---------------------------------------------------------------------------


def compute_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_creation_tokens: int = 0,
    *,
    pricing: dict[str, dict[str, float]] | None = None,
) -> float:
    """Compute cost in USD for a single API call. Returns 0.0 for unknown models."""
    table = pricing or _load_pricing()
    rates = table.get(model)
    if not rates:
        return 0.0
    return (
        input_tokens * rates.get("input", 0)
        + output_tokens * rates.get("output", 0)
        + cache_read_tokens * rates.get("cache_read", 0)
        + cache_creation_tokens * rates.get("cache_write", 0)
    ) / 1_000_000


def output_token_budget_cost(model: str, output_tokens: int) -> float | None:
    """Return the configured USD cap for output tokens, or None for an unknown model."""
    rates = _load_pricing().get(model)
    if not rates or "output" not in rates:
        return None
    return output_tokens * rates["output"] / 1_000_000


# ---------------------------------------------------------------------------
# Record builder
# ---------------------------------------------------------------------------


def build_run_record(
    *,
    run_id: str,
    prompt: str,
    depth: str,
    backend: str,
    jira_key: str | None,
    report_path: str,
    started_at: float,
    completed_at: float,
    token_log: list[dict],
    project_root: str | None = None,
) -> dict:
    """Build the canonical run record dict shared between backends."""
    now = time.time()
    pricing = _load_pricing()

    token_events = []
    total_input = 0
    total_output = 0
    total_cache_read = 0
    total_cache_creation = 0
    total_cost = 0.0

    for entry in token_log:
        inp = entry.get("input_tokens", 0)
        out = entry.get("output_tokens", 0)
        cr = entry.get("cache_read_tokens", entry.get("cache_read_input_tokens", 0))
        cc = entry.get("cache_creation_tokens", entry.get("cache_creation_input_tokens", 0))
        model = entry.get("model", "")
        cost = compute_cost(model, inp, out, cr, cc, pricing=pricing)

        total_input += inp
        total_output += out
        total_cache_read += cr
        total_cache_creation += cc
        total_cost += cost

        token_events.append(
            {
                "run_id": run_id,
                "node": entry.get("node", ""),
                "model": model,
                "input_tokens": inp,
                "output_tokens": out,
                "cache_read_tokens": cr,
                "cache_creation_tokens": cc,
                "cost_usd": cost,
                "recorded_at": now,
            }
        )

    return {
        "run_id": run_id,
        "started_at": started_at,
        "completed_at": completed_at,
        "prompt": prompt,
        "depth": depth,
        "backend": backend,
        "jira_key": jira_key,
        "report_path": report_path,
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "cache_read_tokens": total_cache_read,
        "cache_creation_tokens": total_cache_creation,
        "cost_usd": total_cost,
        "token_events": token_events,
        "project_root": project_root,
    }


# ---------------------------------------------------------------------------
# Backend ABC
# ---------------------------------------------------------------------------


class UsageBackend(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def record_run(self, record: dict) -> None: ...


# ---------------------------------------------------------------------------
# LocalDBBackend
# ---------------------------------------------------------------------------


def _make_usage_engine(db_path: str | Path | None = None) -> Engine:
    """Create a SQLAlchemy engine for usage data.

    Priority: explicit db_path arg > AIDO_USAGE_DB_PATH env (both test-isolation
    SQLite files) > the shared runtime app-role engine (TASK-0 T-07 — resolves
    ``AIDO_PLATFORM_DATABASE_URL`` / ``AIDO_DB_DSN`` / SQLite fallback via db_engine).
    """
    if db_path is not None:
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        return create_engine(f"sqlite:///{path}")

    sqlite_path = os.environ.get("AIDO_USAGE_DB_PATH")
    if sqlite_path:
        path = Path(sqlite_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        return create_engine(f"sqlite:///{path}")

    # Default: the single shared app-role engine (no module-private DSN logic).
    from aido.db_engine import get_engine

    return get_engine()


def _ensure_usage_schema(engine: Engine) -> None:
    """Ensure the usage tables exist (compat shim, TASK-0 T-09).

    The raw ``CREATE TABLE`` DDL that used to live here is retired — Alembic is
    the single owner of every aido table (``runs`` / ``token_events`` included).
    Delegates to the shared runtime helper: a full Alembic ``init_schema`` on
    SQLite, a no-op on Postgres (where the schema is admin-provisioned at
    bootstrap — the app role has no ``CREATE``).
    """
    from aido.db_engine import ensure_runtime_schema

    ensure_runtime_schema(engine)


class LocalDBBackend(UsageBackend):
    """Writes run records to a local database (SQLite or Postgres via SQLAlchemy)."""

    def __init__(self, db_path: str | Path | None = None, engine: Engine | None = None) -> None:
        self._db_path = db_path
        self._explicit_engine = engine
        self._engine: Engine | None = engine  # may be None until first record_run

    def _get_engine(self) -> Engine:
        if self._engine is not None:
            return self._engine
        self._engine = _make_usage_engine(self._db_path)
        _ensure_usage_schema(self._engine)
        return self._engine

    @property
    def name(self) -> str:
        return "local"

    def get_run(self, run_id: str) -> dict | None:
        """Return a stored run by ID, or None if it is absent."""
        with self._get_engine().connect() as conn:
            statement = text("SELECT * FROM runs WHERE run_id = :run_id")
            row = conn.execute(statement, {"run_id": run_id}).mappings().one_or_none()
        if row is None:
            return None

        record = dict(row)
        # Keep historical runs readable under the current vocabulary without updating stored rows.
        if record["backend"] is not None:
            record["backend"] = normalize_route_label(record["backend"])
        return record

    def record_run(self, record: dict) -> None:
        try:
            engine = self._get_engine()
            dialect = engine.dialect.name
            with engine.begin() as conn:
                if dialect == "sqlite":
                    conn.execute(
                        text(
                            "INSERT OR REPLACE INTO runs "
                            "(run_id, started_at, completed_at, prompt, depth, backend, "
                            "jira_key, report_path, total_input_tokens, total_output_tokens, "
                            "cache_read_tokens, cache_creation_tokens, cost_usd, recorded_at, "
                            "project_root) "
                            "VALUES (:run_id, :started_at, :completed_at, :prompt, :depth, "
                            ":backend, :jira_key, :report_path, :total_input_tokens, "
                            ":total_output_tokens, :cache_read_tokens, :cache_creation_tokens, "
                            ":cost_usd, :recorded_at, :project_root)"
                        ),
                        {
                            "run_id": record["run_id"],
                            "started_at": record["started_at"],
                            "completed_at": record["completed_at"],
                            "prompt": record["prompt"],
                            "depth": record["depth"],
                            "backend": record["backend"],
                            "jira_key": record.get("jira_key"),
                            "report_path": record["report_path"],
                            "total_input_tokens": record["total_input_tokens"],
                            "total_output_tokens": record["total_output_tokens"],
                            "cache_read_tokens": record["cache_read_tokens"],
                            "cache_creation_tokens": record["cache_creation_tokens"],
                            "cost_usd": record["cost_usd"],
                            "recorded_at": time.time(),
                            "project_root": record.get("project_root"),
                        },
                    )
                else:
                    # Postgres: upsert via ON CONFLICT
                    conn.execute(
                        text(
                            "INSERT INTO runs "
                            "(run_id, started_at, completed_at, prompt, depth, backend, "
                            "jira_key, report_path, total_input_tokens, total_output_tokens, "
                            "cache_read_tokens, cache_creation_tokens, cost_usd, recorded_at, "
                            "project_root) "
                            "VALUES (:run_id, :started_at, :completed_at, :prompt, :depth, "
                            ":backend, :jira_key, :report_path, :total_input_tokens, "
                            ":total_output_tokens, :cache_read_tokens, :cache_creation_tokens, "
                            ":cost_usd, :recorded_at, :project_root) "
                            "ON CONFLICT (run_id) DO UPDATE SET "
                            "started_at=EXCLUDED.started_at, completed_at=EXCLUDED.completed_at, "
                            "prompt=EXCLUDED.prompt, depth=EXCLUDED.depth, backend=EXCLUDED.backend, "
                            "jira_key=EXCLUDED.jira_key, report_path=EXCLUDED.report_path, "
                            "total_input_tokens=EXCLUDED.total_input_tokens, "
                            "total_output_tokens=EXCLUDED.total_output_tokens, "
                            "cache_read_tokens=EXCLUDED.cache_read_tokens, "
                            "cache_creation_tokens=EXCLUDED.cache_creation_tokens, "
                            "cost_usd=EXCLUDED.cost_usd, recorded_at=EXCLUDED.recorded_at, "
                            "project_root=EXCLUDED.project_root"
                        ),
                        {
                            "run_id": record["run_id"],
                            "started_at": record["started_at"],
                            "completed_at": record["completed_at"],
                            "prompt": record["prompt"],
                            "depth": record["depth"],
                            "backend": record["backend"],
                            "jira_key": record.get("jira_key"),
                            "report_path": record["report_path"],
                            "total_input_tokens": record["total_input_tokens"],
                            "total_output_tokens": record["total_output_tokens"],
                            "cache_read_tokens": record["cache_read_tokens"],
                            "cache_creation_tokens": record["cache_creation_tokens"],
                            "cost_usd": record["cost_usd"],
                            "recorded_at": time.time(),
                            "project_root": record.get("project_root"),
                        },
                    )

                # Delete old events for this run (idempotent re-insert)
                conn.execute(
                    text("DELETE FROM token_events WHERE run_id = :run_id"),
                    {"run_id": record["run_id"]},
                )
                for ev in record.get("token_events", []):
                    conn.execute(
                        text(
                            "INSERT INTO token_events "
                            "(run_id, node, model, input_tokens, output_tokens, "
                            "cache_read_tokens, cache_creation_tokens, cost_usd, recorded_at) "
                            "VALUES (:run_id, :node, :model, :input_tokens, :output_tokens, "
                            ":cache_read_tokens, :cache_creation_tokens, :cost_usd, :recorded_at)"
                        ),
                        {
                            "run_id": ev["run_id"],
                            "node": ev["node"],
                            "model": ev["model"],
                            "input_tokens": ev["input_tokens"],
                            "output_tokens": ev["output_tokens"],
                            "cache_read_tokens": ev["cache_read_tokens"],
                            "cache_creation_tokens": ev["cache_creation_tokens"],
                            "cost_usd": ev["cost_usd"],
                            "recorded_at": ev["recorded_at"],
                        },
                    )
        except Exception:
            log.warning("local_db_record_run_failed", exc_info=True)


LocalSQLiteBackend = LocalDBBackend


# ---------------------------------------------------------------------------
# PlatformRestBackend
# ---------------------------------------------------------------------------


class PlatformRestBackend(UsageBackend):
    """POSTs run records to the platform integration REST API."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self._base_url = (base_url or (platform_env("API_URL") or "")).rstrip("/")
        self._api_key = api_key or (platform_env("API_KEY") or "")

    @property
    def name(self) -> str:
        return "platform"

    def record_run(self, record: dict) -> None:
        if not self._base_url or not self._api_key:
            return
        try:
            import httpx

            events = record.get("token_events", [])
            run_data = {k: v for k, v in record.items() if k != "token_events"}
            payload = {
                "run": run_data,
                "events": events,
                "ingested_at": time.time(),
            }
            headers = {
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            }
            r = httpx.post(
                f"{self._base_url}/api/v1/usage/research/runs/ingest",
                json=payload,
                headers=headers,
                timeout=5.0,
            )
            if r.status_code not in (200, 201, 204):
                log.warning(
                    "platform_rest_non_200",
                    status=r.status_code,
                    body=r.text[:200],
                )
        except Exception:
            log.warning("platform_rest_record_run_failed", exc_info=True)


# ---------------------------------------------------------------------------
# DisabledUsageBackend
# ---------------------------------------------------------------------------


class DisabledUsageBackend(UsageBackend):
    """No-op backend when usage tracking is disabled."""

    @property
    def name(self) -> str:
        return "disabled"

    def record_run(self, record: dict) -> None:
        pass


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def _default_backend_name() -> str:
    """Auto-detect which backend to use based on environment.

    Uses the configured machine profile so billing and backend selection agree.
    """
    from aido.machine_profile import detect_profile

    if detect_profile() == METERED_API_ROUTE:
        return "local"
    if platform_env("API_URL") and platform_env("API_KEY"):
        return "platform"
    return "disabled"


def make_usage_backend(name: str | None = None) -> UsageBackend:
    """Create a UsageBackend by name (or auto-detect from environment)."""
    resolved = name or os.environ.get("AIDO_USAGE_BACKEND", "") or "auto"
    if resolved == "auto":
        resolved = _default_backend_name()

    match resolved:
        case "local":
            return LocalDBBackend()
        case "platform":
            return PlatformRestBackend()
        case "disabled":
            return DisabledUsageBackend()
        case _:
            log.warning("unknown_usage_backend", name=resolved)
            return DisabledUsageBackend()


# ---------------------------------------------------------------------------
# Top-level helper
# ---------------------------------------------------------------------------


def record_research_run(
    *,
    state: dict,
    token_log: list[dict],
    completed_at: float | None = None,
) -> None:
    """Record a research run. Non-blocking, never raises.

    Called from commit_report_node after building the reflect_output block.
    """
    try:
        backend = make_usage_backend()
        if isinstance(backend, DisabledUsageBackend):
            return

        run_id = os.environ.get("AIDO_RUN_ID") or str(uuid.uuid4())
        backend_name = os.environ.get("AIDO_CLAUDE_BACKEND", "")
        project_root = state.get("project_root") or os.environ.get("AIDO_PROJECT_ROOT")

        record = build_run_record(
            run_id=run_id,
            prompt=state.get("research_prompt", ""),
            depth=state.get("depth", ""),
            backend=backend_name,
            jira_key=state.get("jira_key"),
            report_path=state.get("report_path", ""),
            started_at=state.get("run_start_time", 0.0),
            completed_at=completed_at or time.time(),
            token_log=token_log,
            project_root=project_root,
        )
        backend.record_run(record)
    except Exception:
        log.warning("record_research_run_failed", exc_info=True)
