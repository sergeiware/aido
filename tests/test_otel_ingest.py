"""Tests for OTLP telemetry ingest (TASK-0 T-1.3 enrichment).

Verifies the pure OTLP/HTTP-JSON parsers, best-effort ingest into a RunTrace, the
telemetry-optional invariant (malformed payloads never raise), and a live
round-trip through the run-scoped :class:`OTLPReceiver` over a real HTTP POST.
"""

from __future__ import annotations

import json
import socket
import urllib.request

import pytest
import sqlalchemy as sa
from sqlalchemy.pool import StaticPool

from aido.otel_ingest import (
    OTLPReceiver,
    extract_log_observations,
    extract_metric_observations,
    flatten_attributes,
    ingest_otlp_into_trace,
)
from aido.run_trace import RunTrace, ensure_schema, new_run_id

_METRICS_PAYLOAD = {
    "resourceMetrics": [
        {
            "scopeMetrics": [
                {
                    "metrics": [
                        {
                            "name": "claude_code.token.usage",
                            "sum": {
                                "dataPoints": [
                                    {
                                        "asInt": "1500",
                                        "attributes": [
                                            {"key": "type", "value": {"stringValue": "input"}}
                                        ],
                                    },
                                    {"asInt": "320", "attributes": []},
                                ]
                            },
                        },
                        {
                            "name": "claude_code.cost.usage",
                            "sum": {"dataPoints": [{"asDouble": 0.042, "attributes": []}]},
                        },
                    ]
                }
            ]
        }
    ]
}

_LOGS_PAYLOAD = {
    "resourceLogs": [
        {
            "scopeLogs": [
                {
                    "logRecords": [
                        {
                            "body": {"stringValue": "api call"},
                            "attributes": [
                                {
                                    "key": "event.name",
                                    "value": {"stringValue": "claude_code.api_request"},
                                },
                                {"key": "model", "value": {"stringValue": "claude-sonnet-5"}},
                            ],
                        },
                        {
                            "body": {"stringValue": "tool ran"},
                            "attributes": [
                                {
                                    "key": "event.name",
                                    "value": {"stringValue": "claude_code.tool_result"},
                                },
                            ],
                        },
                    ]
                }
            ]
        }
    ]
}


def _trace():
    engine = sa.create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    ensure_schema(engine)
    return RunTrace(engine)


# --- parsers ---------------------------------------------------------------


def test_flatten_attributes_handles_all_value_types():
    attrs = [
        {"key": "s", "value": {"stringValue": "x"}},
        {"key": "i", "value": {"intValue": "42"}},
        {"key": "d", "value": {"doubleValue": 1.5}},
        {"key": "b", "value": {"boolValue": True}},
    ]
    assert flatten_attributes(attrs) == {"s": "x", "i": 42, "d": 1.5, "b": True}


def test_extract_metric_observations():
    obs = extract_metric_observations(_METRICS_PAYLOAD)
    names = [o["name"] for o in obs]
    assert names.count("claude_code.token.usage") == 2
    assert "claude_code.cost.usage" in names
    tokens = next(o for o in obs if o["attributes"].get("type") == "input")
    assert tokens["value"] == 1500
    cost = next(o for o in obs if o["name"] == "claude_code.cost.usage")
    assert cost["value"] == 0.042


def test_extract_log_observations():
    obs = extract_log_observations(_LOGS_PAYLOAD)
    names = [o["name"] for o in obs]
    assert "claude_code.api_request" in names
    assert "claude_code.tool_result" in names


# --- ingest ----------------------------------------------------------------


def test_ingest_metrics_and_logs_into_trace():
    trace = _trace()
    run_id = new_run_id()
    trace.start_run(run_id, "otel-test")

    n_metrics = ingest_otlp_into_trace(trace, run_id, _METRICS_PAYLOAD)
    n_logs = ingest_otlp_into_trace(trace, run_id, _LOGS_PAYLOAD)

    assert n_metrics == 3  # 2 token points + 1 cost point
    assert n_logs == 2
    events = trace.get_events(run_id)
    assert all(e.obs_type == "agent_call" for e in events)
    assert all((e.attributes or {}).get("telemetry.source") == "otel" for e in events)


def test_ingest_malformed_payload_never_raises():
    trace = _trace()
    run_id = new_run_id()
    trace.start_run(run_id, "otel-test")
    # Garbage shapes — the telemetry-optional invariant means 0, not an exception.
    assert ingest_otlp_into_trace(trace, run_id, {"resourceMetrics": "not-a-list"}) == 0
    assert ingest_otlp_into_trace(trace, run_id, {}) == 0


# --- live receiver round-trip ---------------------------------------------


def _loopback_connectable() -> bool:
    try:
        with socket.socket() as server:
            server.bind(("127.0.0.1", 0))
            server.listen(1)
            socket.create_connection(server.getsockname(), timeout=2).close()
    except OSError:
        return False
    return True


def test_receiver_round_trip_over_http():
    if not _loopback_connectable():
        pytest.skip("loopback connections to a local test server are blocked in this environment")
    trace = _trace()
    run_id = new_run_id()
    trace.start_run(run_id, "otel-test")

    # port=0 → OS-assigned free port (no fixed-port collisions in CI).
    with OTLPReceiver(trace, run_id, port=0) as receiver:
        url = f"http://{receiver.host}:{receiver.port}/v1/metrics"
        req = urllib.request.Request(
            url,
            data=json.dumps(_METRICS_PAYLOAD).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
            req, timeout=5
        ) as resp:
            assert resp.status == 200

    assert receiver.ingested == 3
    assert len(trace.get_events(run_id)) == 3


def test_receiver_round_trip_skips_when_socket_creation_is_denied(monkeypatch):
    def denied_socket(*args, **kwargs):
        raise PermissionError("socket creation denied")

    monkeypatch.setattr(socket, "socket", denied_socket)
    with pytest.raises(pytest.skip.Exception, match="loopback connections"):
        test_receiver_round_trip_over_http()
