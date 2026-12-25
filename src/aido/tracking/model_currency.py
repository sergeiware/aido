"""TASK-0 T-06 — non-blocking model-currency awareness.

Surfaces a one-line INFO when an **explicitly pinned** Claude model id
(``ANTHROPIC_DEFAULT_{ALIAS}_MODEL`` on the API / Vertex / Foundry paths) lags the
latest version aido has actually seen. Never blocks a run, never changes the model.

Source of "latest per family" (AD-2 = (c), Max-native — no ``/v1/models``, no API
key): aido **harvests** the concrete resolved id from its own ``claude --output-format
json`` responses. Every bare-alias call the personal-cli/Max path makes
(``claude --model sonnet``) returns a ``modelUsage`` map keyed by the concrete model
the CLI resolved — i.e. the current latest. We cache that per family and compare an
env pin against it. An optional ``/model`` bootstrap can seed the cache but degrades
to a no-op when unavailable (the exact extraction is a documented spike, N-05).

Cache: ``~/.aido/model-currency.json`` (honours ``AIDO_DATA_DIR``). Everything here is
best-effort and fail-open — any error degrades to "no INFO", never raising into a run.
Set ``AIDO_MODEL_CURRENCY_CHECK=0`` to silence the launch INFO entirely.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import structlog

from aido.model_registry import canonical_anthropic_id

log = structlog.get_logger("aido.model_currency")

_FAMILIES = ("opus", "sonnet", "haiku", "fable")
_ALIAS_ENV = {fam: f"ANTHROPIC_DEFAULT_{fam.upper()}_MODEL" for fam in _FAMILIES}
_CACHE_TTL_S = 24 * 60 * 60  # 24h


def _cache_path() -> Path:
    return Path(os.environ.get("AIDO_DATA_DIR", Path.home() / ".aido")) / "model-currency.json"


def _family_of(model_id: str) -> str | None:
    """Return the family (opus/sonnet/haiku/fable) a concrete Claude id belongs to."""
    if not isinstance(model_id, str):
        return None
    low = model_id.lower()
    for fam in _FAMILIES:
        if low.startswith(f"claude-{fam}") or low == fam:
            return fam
    return None


def _load_cache() -> dict[str, Any]:
    try:
        return json.loads(_cache_path().read_text())
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}


def _save_cache(cache: dict[str, Any]) -> None:
    try:
        path = _cache_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache, indent=2))
        tmp.replace(path)
    except OSError:
        pass  # fail-open — currency awareness must never break a run


def record_from_response(model_usage: Any, *, now: float | None = None) -> None:
    """Harvest the concrete resolved id(s) from a ``modelUsage`` map into the cache.

    ``modelUsage`` is the ``claude --output-format json`` field: ``{concrete_id: {...}}``.
    Each concrete id maps to a family; we record the newest-seen id per family. No-op on
    an empty/malformed map (e.g. an errored call). Fail-open.
    """
    if not isinstance(model_usage, dict) or not model_usage:
        return
    stamp = now if now is not None else time.time()
    try:
        cache = _load_cache()
        harvested = cache.setdefault("harvested", {})
        changed = False
        for concrete_id in model_usage:
            fam = _family_of(concrete_id)
            if fam is None:
                continue
            entry = harvested.get(fam)
            if not entry or entry.get("resolved_id") != concrete_id:
                harvested[fam] = {"resolved_id": concrete_id, "seen_at": stamp}
                changed = True
        if changed:
            _save_cache(cache)
    except Exception:  # noqa: BLE001 — never propagate into a run
        return


def latest_by_family() -> dict[str, str]:
    """Return the best-known latest concrete id per family, from the harvest cache.

    The harvested ``modelUsage`` cache is the authoritative source. (A ``/model``
    bootstrap to seed families not yet exercised by a real call is a documented
    spike, N-05 — not implemented; harvest suffices.)
    """
    mapping: dict[str, str] = {}
    try:
        harvested = _load_cache().get("harvested", {})
        for fam, entry in harvested.items():
            rid = entry.get("resolved_id") if isinstance(entry, dict) else None
            if rid:
                mapping[fam] = rid
    except Exception:  # noqa: BLE001, S110 — cache load failure returns empty mapping (no harvested models available)
        pass
    return mapping


def gather_env_pins() -> dict[str, str]:
    """Return {family: pinned_concrete_id} for each ``ANTHROPIC_DEFAULT_{ALIAS}_MODEL`` set."""
    pins: dict[str, str] = {}
    for fam, env_var in _ALIAS_ENV.items():
        val = os.environ.get(env_var)
        if val:
            pins[fam] = val
    return pins


def _canonical(model_id: str) -> str:
    try:
        return canonical_anthropic_id(model_id)
    except Exception:  # noqa: BLE001
        return model_id


def currency_lines(
    pins: dict[str, str] | None = None,
    latest: dict[str, str] | None = None,
) -> list[str]:
    """Return one INFO line per family whose env pin differs from the latest seen.

    A "difference" (not a strict version ordering — model versions have no reliable
    total order) is the awareness signal: you pinned X, aido has since seen Y for that
    family. Only fires for families that are BOTH pinned and have a known latest.
    """
    pins = gather_env_pins() if pins is None else pins
    latest = latest_by_family() if latest is None else latest
    lines: list[str] = []
    for fam, pinned in sorted(pins.items()):
        newest = latest.get(fam)
        if newest and _canonical(newest) != _canonical(pinned):
            lines.append(
                f"[aido] ℹ model currency: {fam} pinned to {pinned} "
                f"({_ALIAS_ENV[fam]}); latest seen is {newest}. "
                f"Update the env var to upgrade (or keep the pin deliberately)."
            )
    return lines


def emit_currency_info() -> list[str]:
    """Emit the non-blocking currency INFO at run launch. Fail-open; returns the lines.

    Silenced by ``AIDO_MODEL_CURRENCY_CHECK=0``. Never raises, never blocks.
    """
    if os.environ.get("AIDO_MODEL_CURRENCY_CHECK", "").strip() == "0":
        return []
    try:
        lines = currency_lines()
    except Exception:  # noqa: BLE001
        return []
    for line in lines:
        log.info("model_currency", msg=line)
    return lines


def format_models_report() -> str:
    """Human-readable per-family report for ``aido models``."""
    pins = gather_env_pins()
    latest = latest_by_family()
    rows = ["Model currency (per family):", ""]
    for fam in _FAMILIES:
        pinned = pins.get(fam)
        newest = latest.get(fam)
        if pinned:
            source = f"pinned {pinned} ({_ALIAS_ENV[fam]})"
        else:
            source = "bare alias → `claude --model` resolves latest (never pinned)"
        latest_str = newest or "—  (no call harvested yet)"
        delta = ""
        if pinned and newest and _canonical(newest) != _canonical(pinned):
            delta = "  ⚠ behind latest"
        elif pinned and newest:
            delta = "  ✓ current"
        rows.append(f"  {fam:<7} {source}")
        rows.append(f"          latest seen: {latest_str}{delta}")
    rows.append("")
    rows.append("Set AIDO_MODEL_CURRENCY_CHECK=0 to silence the launch INFO.")
    return "\n".join(rows)
