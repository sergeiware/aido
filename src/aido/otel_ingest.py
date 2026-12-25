"""OTLP telemetry ingest — enrich a RunTrace with Claude Code OTel (TASK-0 T-1.3).

Claude Code emits OpenTelemetry when ``CLAUDE_CODE_ENABLE_TELEMETRY=1`` is set:
token/cost **metrics** and ``api_request`` / ``tool_result`` **log events**, exported
over OTLP/HTTP. Rather than re-instrument the executor, the loop stands up a small
**run-scoped** OTLP/HTTP-JSON receiver and folds those signals into the RunTrace as
``agent_call`` enrichment observations carrying ``gen_ai.*`` attributes.

Telemetry-optional invariant (the T-1.3 failure-path AC): ingest is **additive and
best-effort** — every parse/append is wrapped so a malformed payload, an unreachable
receiver, or telemetry being disabled entirely never halts the loop or corrupts the
trace. The loop's own ``node`` / ``verifier`` / ``autonomy_decision`` observations are
authoritative; OTel only enriches them.

The parsing functions are pure and unit-testable; :class:`OTLPReceiver` is a thin
``http.server`` wrapper around them (started by the loop for the executor's telemetry
endpoint, stopped on completion).
"""

from __future__ import annotations

import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

logger = logging.getLogger("aido.otel_ingest")


# ---------------------------------------------------------------------------
# OTLP/HTTP-JSON parsing (pure)
# ---------------------------------------------------------------------------


def flatten_attributes(otlp_attrs: list[dict[str, Any]] | None) -> dict[str, Any]:
    """Flatten an OTLP ``attributes`` list into a plain dict.

    OTLP encodes attributes as ``[{"key": k, "value": {"stringValue"|"intValue"|
    "doubleValue"|"boolValue": v}}]``. Unknown value shapes fall back to the raw
    value dict so nothing is silently dropped.
    """
    out: dict[str, Any] = {}
    for attr in otlp_attrs or []:
        key = attr.get("key")
        if key is None:
            continue
        value = attr.get("value") or {}
        if "stringValue" in value:
            out[key] = value["stringValue"]
        elif "intValue" in value:
            # OTLP ints are JSON strings.
            try:
                out[key] = int(value["intValue"])
            except (TypeError, ValueError):
                out[key] = value["intValue"]
        elif "doubleValue" in value:
            out[key] = value["doubleValue"]
        elif "boolValue" in value:
            out[key] = value["boolValue"]
        else:
            out[key] = value
    return out


def _metric_point_value(point: dict[str, Any]) -> float | int | None:
    if "asInt" in point:
        try:
            return int(point["asInt"])
        except (TypeError, ValueError):
            return None
    if "asDouble" in point:
        return point["asDouble"]
    return None


def extract_metric_observations(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract token/cost metric data points from an OTLP metrics export.

    Returns a list of ``{"name", "value", "attributes"}`` — one per data point of
    every ``sum``/``gauge`` metric (e.g. ``claude_code.token.usage``,
    ``claude_code.cost.usage``).
    """
    observations: list[dict[str, Any]] = []
    for resource_metrics in payload.get("resourceMetrics", []):
        for scope_metrics in resource_metrics.get("scopeMetrics", []):
            for metric in scope_metrics.get("metrics", []):
                name = metric.get("name", "")
                container = metric.get("sum") or metric.get("gauge") or {}
                for point in container.get("dataPoints", []):
                    observations.append(
                        {
                            "name": name,
                            "value": _metric_point_value(point),
                            "attributes": flatten_attributes(point.get("attributes")),
                        }
                    )
    return observations


def extract_log_observations(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract ``api_request`` / ``tool_result`` (and other) events from an OTLP logs export.

    Returns a list of ``{"name", "body", "attributes"}`` — the event name comes
    from the ``event.name`` attribute (Claude Code convention) or falls back to the
    log body.
    """
    observations: list[dict[str, Any]] = []
    for resource_logs in payload.get("resourceLogs", []):
        for scope_logs in resource_logs.get("scopeLogs", []):
            for record in scope_logs.get("logRecords", []):
                attrs = flatten_attributes(record.get("attributes"))
                body = (record.get("body") or {}).get("stringValue", "")
                name = attrs.get("event.name") or body or "otel.event"
                observations.append({"name": name, "body": body, "attributes": attrs})
    return observations


# ---------------------------------------------------------------------------
# Ingest into a RunTrace (best-effort — telemetry-optional invariant)
# ---------------------------------------------------------------------------


def ingest_otlp_into_trace(trace: Any, run_id: str, payload: dict[str, Any]) -> int:
    """Fold an OTLP export payload into ``trace`` as ``agent_call`` enrichment.

    Detects metrics vs logs by top-level key. Returns the number of observations
    appended. Never raises — a malformed payload logs a warning and returns 0
    (the telemetry-optional invariant). Each observation is stamped with a
    ``telemetry.source=otel`` attribute so enrichment is distinguishable from the
    loop's own first-class observations.
    """
    appended = 0
    try:
        if "resourceMetrics" in payload:
            for obs in extract_metric_observations(payload):
                attrs = {
                    **obs["attributes"],
                    "telemetry.source": "otel",
                    "gen_ai.metric": obs["name"],
                    "gen_ai.metric.value": obs["value"],
                }
                if trace.append(run_id, "agent_call", obs["name"], attributes=attrs) is not None:
                    appended += 1
        if "resourceLogs" in payload:
            for obs in extract_log_observations(payload):
                attrs = {**obs["attributes"], "telemetry.source": "otel"}
                if trace.append(run_id, "agent_call", obs["name"], attributes=attrs) is not None:
                    appended += 1
    except Exception:
        logger.warning(
            "otel_ingest: failed to ingest OTLP payload for run %s", run_id, exc_info=True
        )
    return appended


# ---------------------------------------------------------------------------
# Local OTLP/HTTP receiver (thin, run-scoped, optional)
# ---------------------------------------------------------------------------


class OTLPReceiver:
    """A minimal, run-scoped OTLP/HTTP-JSON receiver that enriches a RunTrace.

    Binds to a local port and accepts ``POST /v1/metrics`` and ``POST /v1/logs``
    (the OTLP/HTTP paths), folding each export into ``trace`` under ``run_id``.
    Intended to back a single loop run's telemetry endpoint; start it before the
    executor runs and stop it after. Best-effort: a handler error returns 200 and
    logs — telemetry must never fail the producer.

    Usage::

        with OTLPReceiver(trace, run_id, port=4318):
            run_loop(...)
    """

    def __init__(self, trace: Any, run_id: str, *, host: str = "127.0.0.1", port: int = 4318):
        self._trace = trace
        self._run_id = run_id
        self.host = host
        self.port = port
        self.ingested = 0
        self._server: HTTPServer | None = None
        self._thread: threading.Thread | None = None

    def _handler_factory(self):
        receiver = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0) or 0)
                raw = self.rfile.read(length) if length else b""
                try:
                    payload = json.loads(raw or b"{}")
                    receiver.ingested += ingest_otlp_into_trace(
                        receiver._trace, receiver._run_id, payload
                    )
                except Exception:
                    logger.warning("otel_ingest: bad OTLP POST to %s", self.path, exc_info=True)
                # OTLP/HTTP expects a 200 with an (empty) export response.
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b"{}")

        return _Handler

    def start(self) -> OTLPReceiver:
        self._server = HTTPServer((self.host, self.port), self._handler_factory())
        # If port was 0, capture the OS-assigned port.
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None

    def __enter__(self) -> OTLPReceiver:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()
