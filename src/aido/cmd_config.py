"""aido config — backend config inspection commands (TASK-0 Phase 1 / D9).

aido config explain <backend> [<model>]
    Print the option spec for a backend+model, including each option's type,
    default value, required capability, and description. Useful when writing
    or debugging depth config YAML files.
"""

from __future__ import annotations

import argparse

_BACKEND_ALIASES: dict[str, str] = {
    "api": "_APIBackend",
    "vertex": "_VertexBackend",
    "bedrock": "_BedrockBackend",
    "cc_agent": "CLIBridgeBackend",
    "ccagent": "CLIBridgeBackend",
    "routing": "RoutingBackend",
    "fallback": "FallbackBackend",
    "disabled": "DisabledBackend",
}


def _resolve_backend_instance(backend_name: str):  # type: ignore[return]
    """Resolve a backend name to an instance without making any API calls."""
    from aido.research.backends import (
        CLIBridgeBackend,
        DisabledBackend,
        RoutingBackend,
        make_backend_introspection,
    )

    canonical = _BACKEND_ALIASES.get(backend_name.lower(), backend_name)

    if canonical == "CLIBridgeBackend":
        from aido.dispatch import build_authorized_invoke, build_dispatcher
        from aido.families import Family

        return CLIBridgeBackend(build_authorized_invoke(build_dispatcher()), family=Family.CLAUDE)
    if canonical == "DisabledBackend":
        return DisabledBackend()
    if canonical == "_APIBackend":
        # Introspection uses no transport or credential.  Constructing a billable
        # backend here would be an unauthorized second path.
        return make_backend_introspection(canonical)
    if canonical in ("_VertexBackend", "_BedrockBackend"):
        return make_backend_introspection(canonical)
    if canonical == "RoutingBackend":
        return RoutingBackend()

    raise ValueError(
        f"Unknown backend '{backend_name}'. "
        f"Valid names: {', '.join(sorted(_BACKEND_ALIASES))} "
        f"or full class name (_APIBackend, _VertexBackend, _BedrockBackend, CLIBridgeBackend, "
        f"RoutingBackend, DisabledBackend)"
    )


def cmd_config_explain(args: argparse.Namespace) -> None:
    """Print the option spec for a backend+model (D9 config-contract introspection)."""
    backend_name: str = args.backend
    model: str = getattr(args, "model", "") or ""

    try:
        backend = _resolve_backend_instance(backend_name)
    except ValueError as exc:
        print(f"[Error] {exc}")
        raise SystemExit(1) from exc

    spec = backend.option_spec(model)
    caps = backend.capabilities

    print(f"Backend: {type(backend).__name__}")
    if model:
        print(f"Model:   {model}")
    print()

    print("Capabilities:")
    print(f"  supports_thinking:  {caps.supports_thinking}")
    print(f"  supports_batch:     {caps.supports_batch}")
    print(f"  supports_web_search: {caps.supports_web_search}")
    print()

    if not spec:
        print("Options: (none declared — this backend accepts no config-gated options)")
        return

    print("Options:")
    for key, opt in sorted(spec.items()):
        req = f" [requires: {opt.required_capability}]" if opt.required_capability else ""
        allowed = f" allowed: {list(opt.allowed_values)}" if opt.allowed_values is not None else ""
        print(f"  {key}")
        print(f"    type:    {opt.type.__name__}")
        print(f"    default: {opt.default!r}")
        if opt.description:
            print(f"    desc:    {opt.description}")
        if req:
            print(f"    {req.strip()}")
        if allowed:
            print(f"    {allowed.strip()}")
