"""aido validate-backends — verify MODEL_BACKEND_REGISTRY against reality (TASK-0 OQ3).

The model→backend registry (``aido.model_registry``) is maintained by hand. This
command surfaces it and, with ``--live``, probes each configured backend to flag
drift between what the registry claims and what the gateways actually serve.

Two modes:
  - default (offline): print the registry matrix, the capability matrix, and which
    backends are configured in the current environment. No network calls.
  - ``--live``: additionally send a tiny probe call for each registry (model,
    backend) pair whose backend is configured, and flag any mismatch. Makes real
    API calls — run it deliberately (network approval gate applies).
"""

from __future__ import annotations

import argparse
import dataclasses
import os
from typing import Any

import structlog

from aido.model_registry import (
    MODEL_BACKEND_REGISTRY,
    OPENAI_MODEL_BACKEND_REGISTRY,
    TRANSPORT_CAPABILITIES,
    TransportCapabilities,
    backend_supports,
)
from aido.provider_config import AZURE_OPENAI_ROUTE

log = structlog.get_logger("aido.cmd_validate_backends")

_PROBE_PROMPT = "Reply with the single word: ok"
_PROBE_MAX_TOKENS = 16


def _all_backends() -> list[str]:
    """Every backend name referenced by TRANSPORT_CAPABILITIES or either registry."""
    names: set[str] = set(TRANSPORT_CAPABILITIES)
    for backends in MODEL_BACKEND_REGISTRY.values():
        names.update(backends)
    for backends in OPENAI_MODEL_BACKEND_REGISTRY.values():
        names.update(backends)
    return sorted(names)


def _all_registry_entries() -> dict[str, list[str]]:
    """Both family registries merged for display.

    Safe to merge for *reporting* because the two families share no model ids; the
    registries themselves stay separate so a capability query on one axis can never
    match the other's entry.
    """
    return {**MODEL_BACKEND_REGISTRY, **OPENAI_MODEL_BACKEND_REGISTRY}


def backend_configured(name: str) -> bool:
    """Return True if *name* is usable in this environment.

    Env vars for the key-based transports; for Bedrock, the provider flag plus a
    resolvable AWS credential chain (there is no API key — see
    ``research.backends.bedrock_configured``), so a Bedrock machine stops reporting
    only "MISSING vertex / MISSING foundry" with no mention of the route it does have.
    """
    if name == "vertex":
        return bool(os.environ.get("ANTHROPIC_VERTEX_PROJECT_ID"))
    if name == "foundry":
        key = os.environ.get("ANTHROPIC_FOUNDRY_API_KEY_1") or os.environ.get(
            "ANTHROPIC_FOUNDRY_API_KEY"
        )
        return bool(key and os.environ.get("ANTHROPIC_FOUNDRY_BASE_URL"))
    if name == AZURE_OPENAI_ROUTE:
        # Credentials AND the explicit provider selection, matching the auth
        # resolver: reporting "configured" on credential presence alone would
        # advertise a route resolve_auth then refuses.
        from aido.provider_config import (
            CodexProvider,
            azure_gateway_configured,
            resolve_codex_provider,
        )

        return azure_gateway_configured() and resolve_codex_provider() is CodexProvider.AZURE
    if name == "bedrock":
        from aido.research.backends import bedrock_configured

        return bedrock_configured()
    return False


def _make_probe_backend(name: str) -> Any:
    """Construct a backend instance for live probing, or None if unavailable."""
    from aido.research.backends import (
        make_bedrock_backend,
        make_foundry_backend,
        make_vertex_backend,
    )

    if name == "bedrock":
        try:
            from aido.auth import resolve_auth
            from aido.families import Family

            return make_bedrock_backend(
                resolve_auth(Family.CLAUDE, model="haiku", endpoint="messages")
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("probe_backend_unavailable", backend=name, error=str(exc))
            return None
    if name == "vertex":
        try:
            from aido.auth import resolve_auth
            from aido.families import Family

            return make_vertex_backend(
                resolve_auth(Family.CLAUDE, model="haiku", endpoint="messages")
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("probe_backend_unavailable", backend=name, error=str(exc))
            return None
    if name == "foundry":
        from aido.auth import resolve_auth
        from aido.families import Family

        return make_foundry_backend(resolve_auth(Family.CLAUDE, model="haiku", endpoint="messages"))
    return None


def _probe_openai(model: str) -> tuple[bool, str]:
    """Send a tiny Responses-API call for an OpenAI *model*. Return (ok, detail).

    Separate from :func:`_probe` because the gateway speaks the Responses protocol
    (``input`` → ``output_text``), not Anthropic Messages, and the backend is
    constructed per model rather than shared across a family.
    """
    try:
        from aido.research.openai_backend import make_azure_openai_backend

        response = make_azure_openai_backend(model).create(
            model=model, input=_PROBE_PROMPT, max_output_tokens=_PROBE_MAX_TOKENS
        )
        return True, (response.text.strip()[:40] or "(empty response)")
    except Exception as exc:  # noqa: BLE001
        return False, str(exc).splitlines()[0][:120]


def _probe(backend: Any, model: str) -> tuple[bool, str]:
    """Send a tiny call to (backend, model). Return (ok, detail)."""
    try:
        resp = backend.create(
            model=model,
            messages=[{"role": "user", "content": _PROBE_PROMPT}],
            max_tokens=_PROBE_MAX_TOKENS,
        )
        text = ""
        for block in getattr(resp, "content", []):
            if getattr(block, "type", "") == "text":
                text += getattr(block, "text", "")
        return True, (text.strip()[:40] or "(empty response)")
    except Exception as exc:  # noqa: BLE001
        return False, str(exc).splitlines()[0][:120]


def _print_registry_matrix(backends: list[str]) -> None:
    entries = _all_registry_entries()
    print("Model → backend registry")
    print("-" * 60)
    header = "  ".join(f"{b:>9}" for b in backends)
    print(f"{'model':<32}  {header}")
    for model in sorted(entries):
        served = entries[model]
        cells = "  ".join(f"{('✓' if b in served else '·'):>9}" for b in backends)
        print(f"{model:<32}  {cells}")
    print()


def _print_capability_matrix(backends: list[str]) -> None:
    capabilities = [f.name for f in dataclasses.fields(TransportCapabilities)]
    print("Backend capabilities")
    print("-" * 60)
    if not capabilities:
        print("  (no capability flags defined)")
        print()
        return
    header = "  ".join(f"{c:>12}" for c in capabilities)
    print(f"{'backend':<12}  {header}")
    for b in backends:
        cells = "  ".join(f"{('✓' if backend_supports(b, c) else '·'):>12}" for c in capabilities)
        print(f"{b:<12}  {cells}")
    print()


def _print_config_status(backends: list[str]) -> list[str]:
    print("Configured backends (this environment)")
    print("-" * 60)
    configured = []
    for b in backends:
        ok = backend_configured(b)
        if ok:
            configured.append(b)
        print(f"  {b:<12} {'configured' if ok else 'not configured'}")
    print()
    # Flag models with no configured backend.
    entries = _all_registry_entries()
    orphaned = [
        m for m, served in entries.items() if not any(backend_configured(b) for b in served)
    ]
    if orphaned:
        print("⚠ Models with NO configured backend in this environment:")
        for m in sorted(orphaned):
            print(f"    {m} (needs one of: {', '.join(entries[m])})")
        print()
    return configured


def _run_live_probes(backends: list[str]) -> int:
    """Probe every configured registry pair. Return count of drift findings."""
    print("Live probes")
    print("-" * 60)
    drift = 0
    for backend_name in backends:
        if not backend_configured(backend_name):
            continue
        entries = _all_registry_entries()
        models = [m for m, served in entries.items() if backend_name in served]
        if not models:
            continue
        # The OpenAI axis constructs its transport per model and speaks a different
        # protocol, so it takes its own probe rather than the shared Messages one.
        if backend_name == AZURE_OPENAI_ROUTE:
            for model in sorted(models):
                ok, detail = _probe_openai(model)
                marker = "✓" if ok else "⚠ DRIFT"
                drift += 0 if ok else 1
                print(f"  {marker} {backend_name:<9} {model:<32} {detail}")
            continue
        probe_backend = _make_probe_backend(backend_name)
        if probe_backend is None:
            print(f"  {backend_name}: configured but backend could not be constructed — skipping")
            continue
        for model in sorted(models):
            ok, detail = _probe(probe_backend, model)
            if ok:
                print(f"  ✓ {backend_name:<8} {model:<32} {detail}")
            else:
                drift += 1
                print(f"  ⚠ DRIFT {backend_name:<8} {model:<32} {detail}")
    print()
    if drift:
        print(f"⚠ {drift} registry/live mismatch(es) found — update MODEL_BACKEND_REGISTRY.")
    else:
        print("✓ No drift: every configured registry pair responded.")
    return drift


def cmd_validate_backends(args: argparse.Namespace) -> None:
    """Print the model/backend registry and (optionally) probe live availability."""
    live = getattr(args, "live", False)
    backends = _all_backends()

    _print_registry_matrix(backends)
    _print_capability_matrix(backends)
    _print_config_status(backends)

    if live:
        drift = _run_live_probes(backends)
        if drift:
            raise SystemExit(1)
    else:
        print("Run with --live to probe configured backends and flag registry drift.")
