"""TASK-0: `--refine` critic panel dies when the resolved critic model is not in
MODEL_BACKEND_REGISTRY.

The ``sonnet`` alias resolves (via ANTHROPIC_DEFAULT_SONNET_MODEL)
to ``claude-sonnet-5``, which was absent from MODEL_BACKEND_REGISTRY. Under the
default RoutingBackend, every critic persona's ``backend.create`` raised
``BackendModelMismatchError`` — swallowed per-persona into a "weak/failed" stub —
so the whole 5-persona adversarial pass silently no-opped and synthesis shipped
un-challenged.

Two coupled fixes (reproduction-first):
  1. Register ``claude-sonnet-5`` (Vertex-only; Foundry 403s it — probed 2026-07-10).
  2. ``_validate_config_contract`` fails loud (SystemExit) when a RoutingBackend-routed
     run configures a Claude model that is not routable — including the flag-expansion
     critic path (critics.model / model_map / heterogeneous_model), which the earlier
     check missed (it only read stage2_critics.specs[].model).
"""

import pytest


class TestSonnet5Registered:
    def test_sonnet5_registered_and_not_routed_to_foundry(self):
        """The acute bug was sonnet-5 being ABSENT from the registry.

        Foundry must stay excluded (it 403s the model — probed 2026-07-10) and Vertex
        must stay the selected backend. Bedrock also serves it (probed 2026-08-04), which
        is why this asserts the routing outcome rather than an exact backend list.
        """
        from aido.model_registry import backends_for_model, select_backend

        served = backends_for_model("claude-sonnet-5")
        assert "vertex" in served
        assert "foundry" not in served
        assert select_backend("claude-sonnet-5") == "vertex"


class TestPreflightRoutability:
    """_validate_config_contract registry-routability check (RoutingBackend only)."""

    def _state(self, critics_cfg):
        return {
            "depth": "normal",
            "research_config": {
                "backend": {"backend": "auto"},
                "critics": critics_cfg,
            },
        }

    def _force_routing(self, monkeypatch):
        import aido.research.backends as be

        monkeypatch.setattr(be, "make_backend", lambda *a, **k: be.RoutingBackend())

    def _force_ccagent(self, monkeypatch):
        import aido.research.backends as be

        monkeypatch.setattr(be, "make_backend", lambda *a, **k: be.CLIBridgeBackend())

    def test_flag_expansion_nonroutable_model_raises(self, monkeypatch):
        # The flag-expansion path (perspectives=True, no explicit specs) is what
        # produces the default critics — the path the old check missed.
        self._force_routing(monkeypatch)
        from aido.graphs_research import _validate_config_contract

        state = self._state({"perspectives": True, "model": "claude-fictional-99", "model_map": {}})
        with pytest.raises(SystemExit) as ei:
            _validate_config_contract(state)
        msg = str(ei.value)
        assert "claude-fictional-99" in msg
        assert "MODEL_BACKEND_REGISTRY" in msg

    def test_explicit_spec_nonroutable_model_raises(self, monkeypatch):
        self._force_routing(monkeypatch)
        from aido.graphs_research import _validate_config_contract

        state = self._state({"specs": [{"model": "claude-fictional-99", "perspective": "skeptic"}]})
        with pytest.raises(SystemExit):
            _validate_config_contract(state)

    def test_registered_sonnet5_passes(self, monkeypatch):
        # After fix #1, claude-sonnet-5 is routable → no raise.
        self._force_routing(monkeypatch)
        from aido.graphs_research import _validate_config_contract

        state = self._state({"perspectives": True, "model": "claude-sonnet-5", "model_map": {}})
        _validate_config_contract(state)  # must not raise

    def test_ccagent_backend_skips_routability(self, monkeypatch):
        # Non-RoutingBackend (personal-cli/Max): a bare alias goes to `claude --model`
        # which resolves latest; the registry is not consulted, so the routability
        # check must NOT fire (would break Max otherwise).
        self._force_ccagent(monkeypatch)
        from aido.graphs_research import _validate_config_contract

        state = self._state({"perspectives": True, "model": "claude-fictional-99", "model_map": {}})
        _validate_config_contract(state)  # must not raise on CLIBridgeBackend
