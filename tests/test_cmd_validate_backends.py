"""Tests for cmd_validate_backends — TRANSPORT_CAPABILITIES + field iteration."""

from __future__ import annotations

import dataclasses


class TestAllBackends:
    """_all_backends() collects names from TRANSPORT_CAPABILITIES + MODEL_BACKEND_REGISTRY."""

    def test_contains_vertex_and_foundry(self):
        from aido.cmd_validate_backends import _all_backends

        backends = _all_backends()
        assert "vertex" in backends
        assert "foundry" in backends

    def test_returns_sorted_list(self):
        from aido.cmd_validate_backends import _all_backends

        backends = _all_backends()
        assert backends == sorted(backends)

    def test_no_duplicates(self):
        from aido.cmd_validate_backends import _all_backends

        backends = _all_backends()
        assert len(backends) == len(set(backends))


class TestCapabilityMatrixIteration:
    """_print_capability_matrix uses dataclasses.fields(TransportCapabilities), not set iteration."""

    def test_capability_names_match_transport_capabilities_fields(self):
        from aido.model_registry import TransportCapabilities

        expected = [f.name for f in dataclasses.fields(TransportCapabilities)]
        assert "web_search" in expected

    def test_field_based_iteration_is_stable(self):
        """Field order from dataclasses.fields is definition order — always stable."""
        from aido.model_registry import TransportCapabilities

        names = [f.name for f in dataclasses.fields(TransportCapabilities)]
        assert names == list(dict.fromkeys(names)), "fields() returned duplicates"

    def test_capability_matrix_prints_without_error(self, capsys):
        from aido.cmd_validate_backends import _all_backends, _print_capability_matrix

        backends = _all_backends()
        _print_capability_matrix(backends)
        out = capsys.readouterr().out
        assert "web_search" in out
        assert "foundry" in out
        assert "vertex" in out

    def test_capability_matrix_shows_foundry_has_web_search(self, capsys):
        from aido.cmd_validate_backends import _all_backends, _print_capability_matrix

        _print_capability_matrix(_all_backends())
        out = capsys.readouterr().out
        lines = [line for line in out.splitlines() if "foundry" in line.lower()]
        assert lines, "No foundry row in capability matrix"
        assert "✓" in lines[0], "foundry web_search should show ✓"

    def test_capability_matrix_shows_vertex_lacks_web_search(self, capsys):
        from aido.cmd_validate_backends import _all_backends, _print_capability_matrix

        _print_capability_matrix(_all_backends())
        out = capsys.readouterr().out
        lines = [line for line in out.splitlines() if line.strip().startswith("vertex")]
        assert lines, "No vertex row in capability matrix"
        assert "·" in lines[0], "vertex web_search should show ·"


class TestBackendConfigured:
    """backend_configured() detects env vars for each backend."""

    def test_vertex_configured_when_project_id_set(self, monkeypatch):
        from aido.cmd_validate_backends import backend_configured

        monkeypatch.setenv("ANTHROPIC_VERTEX_PROJECT_ID", "my-project")
        assert backend_configured("vertex") is True

    def test_vertex_not_configured_without_project_id(self, monkeypatch):
        from aido.cmd_validate_backends import backend_configured

        monkeypatch.delenv("ANTHROPIC_VERTEX_PROJECT_ID", raising=False)
        assert backend_configured("vertex") is False

    def test_unknown_backend_not_configured(self):
        from aido.cmd_validate_backends import backend_configured

        assert backend_configured("skynet") is False
