"""TASK-0 T-06: decoupled-web-search preflight + run-level starvation health guard (Defect E).

Derived from the T-06 ACs. When the config selects a decoupled web_search_model,
preflight warns (non-fatal) that citation breadth depends on the T-04 ledger-
population path. At run end a structured health log compares retrieval count vs
distinct ledger source-URLs and warns loudly on starvation (ledger URLs ≪
retrievals), surfacing any T-05 fetch-error tags applied this run.
"""

from __future__ import annotations

import pytest
import structlog

from aido.graphs_research import _check_web_search_capability, check_retrieval_ledger_health


class TestDecoupledPreflightWarning:
    """T-06 AC #1/#3: decoupled config warns; a non-decoupled run does not."""

    def _run(self, monkeypatch, backend_supports_web_search, foundry_available, cfg_extra=None):
        import aido.research.backends as backends_mod

        class _Backend:
            supports_web_search = backend_supports_web_search

        # TASK-0: search-backend availability is resolved from the machine profile +
        # the provider's own env signals, not by patching make_foundry_backend. Set the
        # env this test's scenario describes (the conftest isolation fixture has
        # stripped the host's own values).
        monkeypatch.setenv("AIDO_MACHINE_ID", "metered-1.example.test")
        if foundry_available:
            monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", "fk")
            monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://gw.example/anthropic")

        cfg = {"backend": {}, "researcher": {"web_search_model": "haiku"}}
        if cfg_extra:
            cfg.update(cfg_extra)
        state = {"research_config": cfg}

        with (
            _patched(backends_mod, "make_backend", lambda *_a, **_k: _Backend()),
            structlog.testing.capture_logs() as cap,
        ):
            _check_web_search_capability(state)
        return cap

    def test_decoupled_config_emits_preflight_warning(self, monkeypatch):
        # Default backend lacks web_search but Foundry is available → decoupled path.
        cap = self._run(monkeypatch, backend_supports_web_search=False, foundry_available=True)
        warns = [e for e in cap if e["event"] == "preflight_decoupled_web_search"]
        assert len(warns) == 1
        assert warns[0]["log_level"] == "warning"
        assert warns[0]["search_backend"] == "foundry"

    def test_native_run_emits_no_decoupled_warning(self, monkeypatch):
        # Failure path: default backend supports web_search → native, no decoupled warning.
        cap = self._run(monkeypatch, backend_supports_web_search=True, foundry_available=True)
        assert not [e for e in cap if e["event"] == "preflight_decoupled_web_search"]

    @pytest.mark.usefixtures("mcp_search_url")
    def test_decoupled_via_mcp_warns_with_no_search_model(self, monkeypatch):
        """TASK-0: on metered API profile with no Foundry credentials the decoupled path still
        engages via mcp, and the warning reports no search model — that backend
        has none."""
        cap = self._run(monkeypatch, backend_supports_web_search=False, foundry_available=False)
        warns = [e for e in cap if e["event"] == "preflight_decoupled_web_search"]
        assert len(warns) == 1
        assert warns[0]["search_backend"] == "mcp"
        assert warns[0]["web_search_model"] is None


class TestStarvationHealthCheck:
    """T-06 AC #2/#3: run-end health check warns on starvation; healthy ratio stays quiet."""

    def _ledger(self, n):
        return [{"source_url": f"https://s{i}.com", "verdict": "SUPPORTED"} for i in range(n)]

    def test_starvation_warns_loudly(self):
        stats = {"fetches": 3, "searches": 50, "errors": 0}  # 53 retrievals
        with structlog.testing.capture_logs() as cap:
            health = check_retrieval_ledger_health(stats, self._ledger(4), [])
        assert health["starved"] is True
        warns = [e for e in cap if e["event"] == "retrieval_ledger_starvation"]
        assert len(warns) == 1
        assert warns[0]["log_level"] in ("warning", "error")

    def test_fetch_error_tags_surfaced_in_health_log(self):
        stats = {"fetches": 3, "searches": 50, "errors": 1}
        downgrades = [
            {"classification": "fetch_error", "url": "https://err.com", "fetch_error": True},
            {"classification": "dead", "url": "https://dead.com"},
        ]
        with structlog.testing.capture_logs() as cap:
            health = check_retrieval_ledger_health(stats, self._ledger(4), downgrades)
        assert health["fetch_error_tags"] == 1
        warns = [e for e in cap if e["event"] == "retrieval_ledger_starvation"]
        assert warns[0]["fetch_error_tags"] == 1

    def test_healthy_ratio_no_warning(self):
        # Failure path: ledger URLs ≈ retrievals → no starvation warning.
        stats = {"fetches": 6, "searches": 4, "errors": 0}  # 10 retrievals
        with structlog.testing.capture_logs() as cap:
            health = check_retrieval_ledger_health(stats, self._ledger(8), [])
        assert health["starved"] is False
        assert not [e for e in cap if e["event"] == "retrieval_ledger_starvation"]

    def test_no_retrievals_no_warning(self):
        # A run with no retrievals can't be "starved" — no false alarm.
        with structlog.testing.capture_logs() as cap:
            health = check_retrieval_ledger_health({"fetches": 0, "searches": 0}, [], [])
        assert health["starved"] is False
        assert not [e for e in cap if e["event"] == "retrieval_ledger_starvation"]


class _patched:
    """Tiny setattr context manager (avoids importing unittest.mock for one-liners)."""

    def __init__(self, obj, name, value):
        self._obj, self._name, self._value = obj, name, value

    def __enter__(self):
        self._orig = getattr(self._obj, self._name)
        setattr(self._obj, self._name, self._value)
        return self

    def __exit__(self, *_exc):
        setattr(self._obj, self._name, self._orig)
        return False


@pytest.fixture(autouse=True)
def _configured_billing_policy(configured_machine_profiles):
    """Tests select a billing policy explicitly rather than relying on host names."""
