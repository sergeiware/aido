"""TASK-0 — backend-aware model-alias resolution.

Covers the `resolve_for_backend` seam (T-01), the backend wiring (API / Vertex /
Routing resolve a bare alias internally, fail-hard when unset), the CC-path
regression that the whole task fixes (personal-cli / Max must pass the BARE alias
to `claude --model` so the CLI resolves the latest version, not a pinned id), and
the F-8 effort-map reactivation.
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from aido.provider_config import METERED_API_ROUTE
from aido.research.backends import (
    ModelResolutionError,
    RoutingBackend,
    _APIBackend,
    resolve_claude_model,
    resolve_for_backend,
)


@pytest.fixture(autouse=True)
def _clear_anthropic_env(monkeypatch):
    """Every test starts from a known env — no ANTHROPIC_* leakage between cases."""
    for key in list(os.environ):
        if key.startswith("ANTHROPIC_"):
            monkeypatch.delenv(key, raising=False)


# ---------------------------------------------------------------------------
# resolve_for_backend — the T-01 seam
# ---------------------------------------------------------------------------


class TestResolveForBackend:
    def test_full_concrete_id_passthrough(self):
        assert resolve_for_backend("claude-opus-4-8") == "claude-opus-4-8"

    def test_vertex_publisher_form_canonicalized(self):
        # A full id in Vertex @-form is canonicalized to the dash form.
        assert resolve_for_backend("claude-haiku-4-5@20251001") == "claude-haiku-4-5-20251001"

    def test_non_claude_alias_passes_through(self):
        # Gemini / bespoke ids are not governed by the Claude concrete-id contract.
        assert resolve_for_backend("gemini-3.1-pro") == "gemini-3.1-pro"
        assert resolve_for_backend("deep-research") == "deep-research"

    def test_generic_env_resolution(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_DEFAULT_SONNET_MODEL", "claude-sonnet-5")
        assert resolve_for_backend("sonnet") == "claude-sonnet-5"

    def test_provider_env_resolution(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_DEFAULT_OPUS_MODEL", "claude-opus-4-7")
        assert resolve_for_backend("opus", provider="foundry") == "claude-opus-4-7"

    def test_provider_path_skips_generic_env_f6(self, monkeypatch):
        # F-6 parity: the provider path must NOT read the generic override, so an
        # alternate provider is never pinned to the primary's generic model.
        monkeypatch.setenv("ANTHROPIC_DEFAULT_SONNET_MODEL", "claude-sonnet-5")
        with pytest.raises(ModelResolutionError):
            resolve_for_backend("sonnet", provider="foundry")

    @pytest.mark.parametrize("alias", ["opus", "sonnet", "haiku"])
    def test_fail_hard_when_env_unset(self, alias):
        # D-1(b): no hardcoded fallback — a known alias with no env override raises.
        with pytest.raises(ModelResolutionError) as exc:
            resolve_for_backend(alias)
        # Message is actionable: names the env var and how to set it.
        assert f"ANTHROPIC_DEFAULT_{alias.upper()}_MODEL" in str(exc.value)

    def test_fail_hard_names_provider_env_var(self):
        with pytest.raises(ModelResolutionError) as exc:
            resolve_for_backend("haiku", provider="vertex")
        assert "ANTHROPIC_VERTEX_DEFAULT_HAIKU_MODEL" in str(exc.value)

    def test_env_value_is_canonicalized(self, monkeypatch):
        # A Vertex @-form env pin is canonicalized to the dash form (version kept).
        monkeypatch.setenv("ANTHROPIC_DEFAULT_OPUS_MODEL", "claude-opus-4-8@20260101")
        assert resolve_for_backend("opus") == "claude-opus-4-8-20260101"


# ---------------------------------------------------------------------------
# F-3 parity — the shared resolver is untouched (keeps its hardcoded default)
# ---------------------------------------------------------------------------


class TestSharedResolverUnchanged:
    def test_shared_resolver_keeps_default(self):
        # resolve_claude_model still returns the built-in default (used by
        # is_gemini_model / the config preflight / ~70 tests) — F-3.
        assert resolve_claude_model("sonnet") == "claude-sonnet-4-6"
        assert resolve_claude_model("opus") == "claude-opus-4-7"

    def test_shared_resolver_does_not_fail_hard(self):
        # Unlike resolve_for_backend, the shared resolver never raises on unset env.
        assert resolve_claude_model("haiku") == "claude-haiku-4-5-20251001"


# ---------------------------------------------------------------------------
# Backend wiring — API / Vertex / Routing resolve the bare alias internally.
# ---------------------------------------------------------------------------


class TestAPIBackendResolvesInternally:
    def _backend(self):
        from aido.auth import resolve_auth
        from aido.families import Family

        with patch.dict(
            "os.environ",
            {"CLAUDE_CODE_USE_FOUNDRY": "1", "ANTHROPIC_FOUNDRY_API_KEY_1": "test-key"},
        ):
            grant = resolve_auth(
                Family.CLAUDE, model="sonnet", endpoint="messages", profile=METERED_API_ROUTE
            )
        backend = _APIBackend(grant)
        backend._client = MagicMock()
        return backend

    def test_bare_alias_resolved_before_client_call(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_DEFAULT_SONNET_MODEL", "claude-sonnet-5")
        backend = self._backend()
        backend.create(
            model="sonnet",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=100,
        )
        sent = backend._client.messages.create.call_args.kwargs["model"]
        assert sent == "claude-sonnet-5"

    def test_fail_hard_when_env_unset(self):
        backend = self._backend()
        with pytest.raises(ModelResolutionError):
            backend.create(
                model="sonnet",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=100,
            )

    def test_full_id_passes_through(self):
        backend = self._backend()
        backend.create(
            model="claude-opus-4-8",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=100,
        )
        sent = backend._client.messages.create.call_args.kwargs["model"]
        assert sent == "claude-opus-4-8"


class TestRoutingBackendResolvesBeforeSelect:
    """T-03 / F-2: select_backend must never see a bare alias."""

    def test_bare_alias_resolved_before_pick_backend(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_DEFAULT_SONNET_MODEL", "claude-sonnet-4-6")
        router = RoutingBackend()
        sub = MagicMock()
        sub.create.return_value = MagicMock(content=[])
        with patch.object(router, "_pick_backend", return_value=(sub, "vertex")) as mock_pick:
            router.create(
                model="sonnet",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=100,
            )
        # _pick_backend (→ select_backend) receives the concrete id, not "sonnet".
        assert mock_pick.call_args.args[0] == "claude-sonnet-4-6"

    def test_bare_alias_does_not_raise_backend_mismatch(self, monkeypatch):
        # Before T-03, select_backend("sonnet") raised BackendModelMismatchError.
        monkeypatch.setenv("ANTHROPIC_DEFAULT_SONNET_MODEL", "claude-sonnet-4-6")
        router = RoutingBackend()
        sub = MagicMock()
        sub.create.return_value = MagicMock(content=[])
        with patch.object(router, "_pick_backend", return_value=(sub, "vertex")):
            # Should not raise — resolution happens before routing.
            router.create(
                model="sonnet",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=100,
            )


# ---------------------------------------------------------------------------
# T-04 — fail-hard behavior + CI parity guards
# ---------------------------------------------------------------------------

_CONFIGS_DIR = Path(__file__).resolve().parent.parent / "src" / "aido" / "configs"

# Personal-cli (Max) depth-preset configs — these must stay bare-alias so the
# `claude` CLI resolves the latest version. The `*_api.yaml` variants target the
# metered API / gateways and may legitimately pin.
_PERSONAL_CLI_CONFIGS = ["research_normal.yaml", "research_quick.yaml", "research_thorough.yaml"]


def _iter_model_values(node):
    """Yield every leaf string under a key whose name ends in 'model'."""
    if isinstance(node, dict):
        for key, val in node.items():
            if isinstance(key, str) and key.endswith("model"):
                if isinstance(val, str):
                    yield val
                elif isinstance(val, list):
                    yield from (v for v in val if isinstance(v, str))
            yield from _iter_model_values(val)
    elif isinstance(node, list):
        for item in node:
            yield from _iter_model_values(item)


class TestT04PersonalCliNeverPins:
    """The confirmed bug's regression guard: Max configs must not pin a dated id."""

    @pytest.mark.parametrize("config_name", _PERSONAL_CLI_CONFIGS)
    def test_personal_cli_config_uses_bare_aliases_only(self, config_name):
        import yaml

        path = _CONFIGS_DIR / config_name
        if not path.exists():
            pytest.skip(f"{config_name} not present")
        data = yaml.safe_load(path.read_text())
        pinned = sorted({v for v in _iter_model_values(data) if v.startswith("claude-")})
        assert not pinned, (
            f"{config_name} pins concrete Claude id(s) {pinned} — personal-cli/Max must use "
            f"bare aliases (opus/sonnet/haiku) so `claude --model` resolves the latest version. "
            f"Pinning re-introduces the TASK-0 silent-stale bug."
        )


class TestT04RegistryParity:
    """The TASK-0 EV-1 class: every default-resolved alias must be routable."""

    def test_every_alias_default_is_in_backend_registry(self):
        from aido.model_registry import MODEL_BACKEND_REGISTRY
        from aido.research.backends import _CLAUDE_MODEL_ALIASES

        for alias, concrete in _CLAUDE_MODEL_ALIASES.items():
            assert concrete in MODEL_BACKEND_REGISTRY, (
                f"_CLAUDE_MODEL_ALIASES[{alias!r}] = {concrete!r} is not a key in "
                f"MODEL_BACKEND_REGISTRY — a resolved default would be unroutable. "
                f"Add the registry entry (with its serving backends) when bumping the alias."
            )

    def test_every_alias_default_selects_a_backend(self):
        from aido.model_registry import select_backend
        from aido.research.backends import _CLAUDE_MODEL_ALIASES

        for alias, concrete in _CLAUDE_MODEL_ALIASES.items():
            backend = select_backend(concrete)
            assert backend, f"select_backend({concrete!r}) for alias {alias!r} returned nothing"

    def test_registry_values_name_known_backends(self):
        from aido.model_registry import MODEL_BACKEND_REGISTRY, TRANSPORT_CAPABILITIES

        known = set(TRANSPORT_CAPABILITIES)
        for model, backends in MODEL_BACKEND_REGISTRY.items():
            unknown = set(backends) - known
            assert not unknown, f"{model} lists unknown backend(s) {unknown} not in {known}"
