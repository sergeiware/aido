"""Ingestion contract — normalize sources into the unified analyzer_events log.

TASK-0 Phase 1 (T-1.1 RunTrace normalization, T-1.2 divergence edge adapter).
Every source (RunTrace observations, aido telemetry, and divergence records)
becomes one ``analyzer_events`` row with a stable ``event_id`` and ``gen_ai.*``-shaped
attributes. Writes use the analyzer domain's declared relational API.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.engine import Engine

from aido.optional_deps import require_platform

logger = logging.getLogger(__name__)

#: Version of the real-producer to analyzer-event attribute mapping below.
#: Tier-1 metrics consume the normalized keys, never the producer-specific keys.
NORMALIZED_EVENT_CONTRACT_VERSION = "v1"


class IngestError(ValueError):
    """A source record could not be normalized into an analyzer_events row."""


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _normalize_observation_attributes(obs_type: str, name: str, attributes: dict) -> dict:
    """Translate known RunTrace producer shapes to normalized-event contract v1.

    Unknown observation types and attributes remain inert: this adapter only adds
    keys whose producer-side shape is explicitly defined by the contract.
    """
    normalized = dict(attributes)
    normalized.setdefault("gen_ai.operation.name", name)

    if obs_type == "verifier":
        normalized.setdefault("gen_ai.node.name", name)
        if "tier" in attributes:
            normalized.setdefault("gen_ai.verifier.tier", attributes["tier"])
        if "verdict" in attributes:
            normalized.setdefault("gen_ai.verifier.outcome", attributes["verdict"])
        if "oracle_pin_mismatches" in attributes:
            normalized.setdefault("oracle_pin_mismatch", bool(attributes["oracle_pin_mismatches"]))
    elif obs_type == "escalation" and name == "budget-exhausted":
        normalized.setdefault("gen_ai.node.name", name)
        if "tokens_used" in attributes:
            normalized.setdefault("gen_ai.usage.total_tokens", attributes["tokens_used"])
    elif obs_type == "agent_call" and "retry_count" in attributes:
        normalized.setdefault("gen_ai.node.name", name)
        normalized.setdefault("gen_ai.retry.count", attributes["retry_count"])

    return normalized


def normalize_observation(obs: Any, *, run_id: str | None = None) -> dict:
    """Map a RunTrace ``Observation`` to an analyzer_events row (source='runtrace').

    Raises :class:`IngestError` if the observation has neither a run_id nor a
    doc_id — a null-keyed event must never be written (T-1.1 failure path).
    """
    rid = getattr(obs, "run_id", None) or run_id
    doc_id = getattr(obs, "doc_id", None)
    if not rid and not doc_id:
        raise IngestError("observation missing both run_id and doc_id")
    attributes = _normalize_observation_attributes(
        obs.obs_type,
        obs.name,
        dict(getattr(obs, "attributes", None) or {}),
    )
    return {
        "event_id": f"runtrace:{rid}:{obs.dotted_order}",
        "source": "runtrace",
        "type": obs.obs_type,
        "run_id": rid,
        "doc_id": doc_id,
        "ts": obs.ts,
        "attributes": attributes,
        "content_ref": None,
    }


def divergence_event(row: dict) -> dict | None:
    """Map a decision-table ``Diverged?=Yes`` row to a divergence event (T-1.2).

    Returns ``None`` (skip with a logged warning) when the row is not a divergence
    or is missing any of recommended / chosen / rationale — a malformed divergence
    event is never emitted (T-1.2 failure path).
    """
    if str(row.get("diverged", "")).strip().lower() not in ("yes", "true", "1"):
        return None
    recommended = row.get("recommended")
    chosen = row.get("chosen")
    rationale = row.get("rationale")
    if not (recommended and chosen and rationale):
        logger.warning(
            "divergence row missing recommended/chosen/rationale; skipping: %s",
            row.get("doc_id") or row.get("decision_id"),
        )
        return None
    doc_id = row.get("doc_id") or row.get("decision_id")
    return {
        "event_id": f"divergence:{doc_id}",
        "source": "divergence",
        "type": "decision.divergence",
        "run_id": row.get("run_id"),
        "doc_id": doc_id,
        "ts": row.get("ts") or _utcnow(),
        "attributes": {
            "recommended": recommended,
            "chosen": chosen,
            "rationale": rationale,
            "decision_type": row.get("decision_type") or row.get("decision") or "unclassified",
        },
        "content_ref": None,
    }


def normalize_telemetry_event(stream: str, row: dict) -> dict | None:
    """Map one TASK-0 telemetry row to an analyzer event (source='aido_telemetry').

    Returns ``None`` (skip with a logged warning) when a source row lacks its
    stable identifier or timestamp. A malformed telemetry event is never emitted.
    """
    if stream == "run_usage":
        thread_id = row.get("thread_id")
        model = row.get("model")
        ts = row.get("ts")
        if not (thread_id and model and ts):
            return _skip_telemetry_row(stream, row)
        return {
            "event_id": f"aido_telemetry:run_usage:{thread_id}:{model}",
            "source": "aido_telemetry",
            "type": "gen_ai.usage",
            "run_id": thread_id,
            "doc_id": None,
            "ts": ts,
            "attributes": {
                "gen_ai.operation.name": "usage",
                "gen_ai.request.model": model,
                "gen_ai.system": row.get("backend"),
                "gen_ai.usage.input_tokens": row.get("input_tokens"),
                "gen_ai.usage.output_tokens": row.get("output_tokens"),
                "gen_ai.usage.total_tokens": (row.get("input_tokens") or 0)
                + (row.get("output_tokens") or 0),
                "gen_ai.usage.calls": row.get("calls"),
                "gen_ai.usage.errors": row.get("errors"),
                "gen_ai.usage.elapsed_s": row.get("elapsed_s"),
                "gen_ai.usage.cost_usd": row.get("cost_usd"),
            },
            "content_ref": None,
        }
    if stream == "run_status":
        thread_id = row.get("thread_id")
        ts = row.get("updated_at") or row.get("ended_at") or row.get("started_at")
        if not (thread_id and ts):
            return _skip_telemetry_row(stream, row)
        return {
            "event_id": f"aido_telemetry:run_status:{thread_id}:{ts}",
            "source": "aido_telemetry",
            "type": "gen_ai.run.status",
            "run_id": thread_id,
            "doc_id": None,
            "ts": ts,
            "attributes": {
                "gen_ai.operation.name": "run_status",
                "gen_ai.run.status": row.get("status"),
                "gen_ai.graph.type": row.get("graph_type"),
                "aido.run_status.paused": row.get("paused"),
                "aido.run_status.detail": row.get("detail") or {},
            },
            "content_ref": None,
        }
    if stream == "cli_telemetry":
        event_id = row.get("id")
        ts = row.get("ts")
        detail = row.get("detail") or {}
        if not (event_id is not None and ts and isinstance(detail, dict)):
            return _skip_telemetry_row(stream, row)
        return {
            "event_id": f"aido_telemetry:cli_telemetry:{event_id}",
            "source": "aido_telemetry",
            "type": "gen_ai.client.call",
            "run_id": detail.get("thread_id") or None,
            "doc_id": None,
            "ts": ts,
            "attributes": {
                **detail,
                "gen_ai.operation.name": row.get("command") or detail.get("node_name"),
                "gen_ai.request.model": row.get("model"),
                "gen_ai.system": row.get("backend"),
                "gen_ai.client.operation.duration_s": row.get("duration_s"),
            },
            "content_ref": None,
        }
    if stream == "progress_events":
        event_id = row.get("id")
        run_id = row.get("run_id")
        ts = row.get("ts")
        event_type = row.get("event_type")
        payload = row.get("payload") or {}
        if not (
            event_id is not None and run_id and ts and event_type and isinstance(payload, dict)
        ):
            return _skip_telemetry_row(stream, row)
        return {
            "event_id": f"aido_telemetry:progress_events:{event_id}",
            "source": "aido_telemetry",
            "type": event_type,
            "run_id": run_id,
            "doc_id": None,
            "ts": ts,
            "attributes": {
                **payload,
                "gen_ai.operation.name": payload.get("node_name") or event_type,
                "gen_ai.usage.total_tokens": (payload.get("input_tokens") or 0)
                + (payload.get("output_tokens") or 0),
            },
            "content_ref": None,
        }
    raise IngestError(f"unknown telemetry stream: {stream}")


def _skip_telemetry_row(stream: str, row: dict) -> None:
    """Log and skip a malformed telemetry row using the divergence adapter convention."""
    logger.warning(
        "%s telemetry row missing required identifier/timestamp; skipping: %s",
        stream,
        row.get("id") or row.get("thread_id") or row.get("run_id"),
    )


def load_telemetry(
    aido_handle: Any, aido_obs_handle: Any, *, limit: int = 1_000
) -> list[tuple[str, dict]]:
    """Read telemetry through the declared-relation CRUD API."""
    Order = require_platform("substrate.relational_crud", feature="analyzer ingestion").Order
    select_rows = require_platform(
        "substrate.relational_crud", feature="analyzer ingestion"
    ).select_rows

    return (
        [
            ("run_status", dict(row))
            for row in select_rows(
                aido_handle, "run_status", order_by=(Order("updated_at"),), limit=limit
            )
        ]
        + [
            ("run_usage", dict(row))
            for row in select_rows(
                aido_obs_handle, "run_usage", order_by=(Order("ts"),), limit=limit
            )
        ]
        + [
            ("progress_events", dict(row))
            for row in select_rows(
                aido_obs_handle, "progress_events", order_by=(Order("id"),), limit=limit
            )
        ]
        + [
            ("cli_telemetry", dict(row))
            for row in select_rows(
                aido_obs_handle, "cli_telemetry", order_by=(Order("id"),), limit=limit
            )
        ]
    )


def ingest_telemetry(
    engine: Engine,
    aido_handle: Any,
    aido_obs_handle: Any,
    *,
    schema: str | None = None,
    analyzer_handle: Any | None = None,
    limit: int = 1_000,
) -> int:
    """Normalize TASK-0 telemetry streams into analyzer_events.

    Reads and writes use declared relations.
    """
    rows = [
        event
        for stream, row in load_telemetry(aido_handle, aido_obs_handle, limit=limit)
        if (event := normalize_telemetry_event(stream, row)) is not None
    ]
    return write_events(engine, rows, schema=schema, analyzer_handle=analyzer_handle)


def write_events(
    engine: Engine,
    rows: list[dict],
    *,
    schema: str | None = None,
    analyzer_handle: Any | None = None,
) -> int:
    """Insert normalized event rows into analyzer_events. Returns the count written."""
    if not rows:
        return 0

    relational = require_platform("substrate.relational", feature="analyzer ingestion").relational

    from aido.analyzer.domain import register_analyzer_domain

    # ``engine`` remains the source-read seam for ingest_run/ingest_telemetry;
    # relational writes are intentionally bound to the registered analyzer handle.
    del engine, schema
    handle = analyzer_handle or register_analyzer_domain()
    payload = [
        {
            "event_id": row["event_id"],
            "source": row["source"],
            "type": row["type"],
            "run_id": row.get("run_id"),
            "doc_id": row.get("doc_id"),
            # ts is required (NOT NULL) — default a missing one to ingestion time.
            "ts": row.get("ts") or _utcnow(),
            "attributes": row.get("attributes") or {},
            "content_ref": row.get("content_ref"),
        }
        for row in rows
    ]
    with relational(handle) as transaction:
        return transaction.insert_rows("analyzer_events", payload).rowcount


def ingest_run(
    engine: Engine,
    run_id: str,
    *,
    schema: str | None = None,
    analyzer_handle: Any | None = None,
) -> int:
    """Normalize every RunTrace observation of ``run_id`` into analyzer_events.

    Returns the number of events written. Reads the loop trace via RunTrace's
    query API and writes through the analyzer domain's declared CRUD path (T-1.1).
    """
    from aido.run_trace import RunTrace

    trace = RunTrace(engine, ensure=False)
    rows = [normalize_observation(obs) for obs in trace.get_events(run_id)]
    return write_events(engine, rows, schema=schema, analyzer_handle=analyzer_handle)
