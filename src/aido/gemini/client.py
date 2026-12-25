"""Native Gemini client for aido — 2-tier auth fallback chain.

Fallback chain:
  Tier 1 (oauth):          gemini CLI subprocess (Google AI subscription)
  Tier 3 (ai_studio_paid): google-genai REST API with GEMINI_API_KEY

There is no free API tier, so no Tier 2 exists. The paid tier spends purchased credits.
API-tier calls (tier >= 3) POST a GeminiUsageEvent to platform integration /api/v1/usage/ingest.

No aido imports at module level — self-contained to avoid circular dependencies with
cli_backends. ``machine_identity`` (a stdlib-only leaf with no aido imports of its
own) is imported lazily inside the one function that needs it.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from aido.optional_deps import platform_env

# ---------------------------------------------------------------------------
# Model alias resolution
# ---------------------------------------------------------------------------

# gemini-3-flash-low, gemini-3.1-pro-medium, etc.
_ALIAS_RE = re.compile(r"^(gemini-3[\.\d]*-(?:flash|pro))-(minimal|low|medium|high)$")

# raw preview names: gemini-3-flash-preview
_PREVIEW_RE = re.compile(r"^(gemini-3[\.\d]*-(?:flash|pro))-preview$")

# Named convenience aliases (model_id, thinking_level | None)
_NAMED_ALIASES: dict[str, tuple[str, str | None]] = {
    "pro": ("gemini-3.1-pro-preview", None),
    "flash": ("gemini-3-flash-preview", None),
    "flash-lite": ("gemini-3.1-flash-lite-preview", None),
    "deep-think": ("gemini-3.1-pro-preview", "HIGH"),  # Pro with max thinking effort
}

# Deep Research Interactions API
_DEEP_RESEARCH_AGENT = "deep-research-pro-preview-12-2025"
_INTERACTIONS_BASE = "https://generativelanguage.googleapis.com/v1beta/interactions"
_DEEP_RESEARCH_POLL_INTERVAL = 30  # seconds between status polls
_DEEP_RESEARCH_ALIASES: frozenset[str] = frozenset(["deep-research", _DEEP_RESEARCH_AGENT])

# Pricing per million tokens (input, output) for cost estimation
_PRICING: dict[str, tuple[float, float]] = {
    "gemini-3-flash-preview": (0.10, 0.40),
    "gemini-3.1-pro-preview": (1.25, 5.00),
    "gemini-2.5-pro": (1.25, 5.00),
    "gemini-2.5-flash": (0.10, 0.40),
}


def _resolve_model(alias: str) -> tuple[str, str | None]:
    """Return (base_model_id, thinking_level | None)."""
    if alias in _NAMED_ALIASES:
        return _NAMED_ALIASES[alias]
    m = _ALIAS_RE.match(alias)
    if m:
        return f"{m.group(1)}-preview", m.group(2).upper()
    if _PREVIEW_RE.match(alias):
        return alias, None
    return alias, None


def _estimate_cost_usd(base_model: str, tokens_in: int, tokens_out: int) -> float:
    """Estimate USD cost from token counts. Returns 0.0 if model unknown."""
    pricing = _PRICING.get(base_model)
    if not pricing:
        return 0.0
    return (tokens_in * pricing[0] + tokens_out * pricing[1]) / 1_000_000


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass
class GeminiResult:
    """Outcome of a run_gemini() call."""

    content: str = ""
    model: str = ""
    success: bool = False
    error: str = ""
    duration_ms: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    tier: int = 0
    tier_name: str = ""
    attempts: list[dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Tier 1: OAuth via gemini CLI subprocess
# ---------------------------------------------------------------------------

_CAPACITY_PHRASES = ("exhausted your capacity", "exhausted capacity", "RESOURCE_EXHAUSTED")

# Stderr signatures of Google's deprecated free-tier "Code Assist for individuals"
# OAuth client. When any of these appear, the OAuth CLI tier is permanently dead
# (not a transient failure) — kill it fast so the dispatcher cascades to the API
# tiers without burning the full CLI timeout. Do NOT remove the Tier 1 code: a
# future auth path may revive it.
_INELIGIBLE_TIER_PHRASES = (
    "IneligibleTierError",
    "no longer supported",
    "Antigravity",
    "Gemini Code Assist for individuals",
)


def _is_ineligible_tier_error(text: str) -> bool:
    """True if stderr text carries the dead-OAuth-tier signature."""
    return any(phrase in text for phrase in _INELIGIBLE_TIER_PHRASES)


def _try_cli_tier(prompt: str, model: str, timeout_s: int) -> GeminiResult:
    """Call gemini CLI subprocess (OAuth, tier 1)."""
    gemini_bin = shutil.which("gemini") or os.environ.get("GEMINI_CLI")
    if not gemini_bin:
        return GeminiResult(
            model=model,
            tier=1,
            tier_name="oauth",
            success=False,
            error="gemini CLI not found in PATH",
        )

    base_model, _ = _resolve_model(model)
    project_root = os.environ.get("AIDO_PROJECT_ROOT", ".")
    cmd = [gemini_bin, "-p", prompt, "-m", base_model, "--yolo"]
    call_start = time.time()

    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            text=True,
            cwd=project_root,
        )

        stderr_lines: list[str] = []
        early_kill = threading.Event()
        ineligible_kill = threading.Event()

        def _monitor_stderr() -> None:
            assert proc.stderr is not None
            for line in proc.stderr:
                stderr_lines.append(line)
                if _is_ineligible_tier_error(line):
                    ineligible_kill.set()
                    early_kill.set()
                elif any(p in line for p in _CAPACITY_PHRASES):
                    early_kill.set()

        monitor = threading.Thread(target=_monitor_stderr, daemon=True)
        monitor.start()

        deadline = time.time() + timeout_s
        while proc.poll() is None:
            remaining = deadline - time.time()
            if remaining <= 0:
                proc.kill()
                proc.wait(timeout=5)
                monitor.join(timeout=2)
                return GeminiResult(
                    model=model,
                    tier=1,
                    tier_name="oauth",
                    success=False,
                    error=f"cli timeout ({timeout_s}s)",
                    duration_ms=int((time.time() - call_start) * 1000),
                )
            if early_kill.wait(timeout=min(1.0, remaining)):
                proc.kill()
                proc.wait(timeout=5)
                monitor.join(timeout=2)
                label = (
                    "ineligible_tier_early_kill"
                    if ineligible_kill.is_set()
                    else "capacity_early_kill"
                )
                return GeminiResult(
                    model=model,
                    tier=1,
                    tier_name="oauth",
                    success=False,
                    error=f"{label}: " + "".join(stderr_lines)[:200],
                    duration_ms=int((time.time() - call_start) * 1000),
                )

        monitor.join(timeout=2)
        stdout = proc.stdout.read() if proc.stdout else ""
        stderr_text = "".join(stderr_lines).strip()
        elapsed_ms = int((time.time() - call_start) * 1000)

        if proc.returncode != 0 or not stdout.strip():
            return GeminiResult(
                model=model,
                tier=1,
                tier_name="oauth",
                success=False,
                error=stderr_text or f"exit {proc.returncode}",
                duration_ms=elapsed_ms,
            )

        return GeminiResult(
            content=stdout.strip(),
            model=model,
            tier=1,
            tier_name="oauth",
            success=True,
            duration_ms=elapsed_ms,
        )

    except FileNotFoundError:
        return GeminiResult(
            model=model,
            tier=1,
            tier_name="oauth",
            success=False,
            error=f"gemini binary not found: {gemini_bin}",
        )


# ---------------------------------------------------------------------------
# Tier 3: google-genai REST API
# ---------------------------------------------------------------------------

_TIER_NAMES = {3: "ai_studio_paid"}


def _try_api_tier(
    prompt: str,
    model: str,
    timeout_s: int,
    tier: int,
    *,
    api_key: str | None = None,
) -> GeminiResult:
    """Call google-genai with resolver-supplied key material, never ambient env."""
    tier_name = _TIER_NAMES.get(tier, f"tier_{tier}")

    if tier not in _TIER_NAMES:
        return GeminiResult(
            model=model,
            tier=tier,
            tier_name=tier_name,
            success=False,
            error=f"unknown tier {tier}",
        )
    if not api_key:
        return GeminiResult(
            model=model,
            tier=tier,
            tier_name=tier_name,
            success=False,
            error=f"resolver supplied no credential for {tier_name}",
        )

    try:
        from google import genai
        from google.genai import types
    except ImportError:
        return GeminiResult(
            model=model,
            tier=tier,
            tier_name=tier_name,
            success=False,
            error="google-genai not installed",
        )

    base_model, thinking_level = _resolve_model(model)
    thinking_config = None
    if thinking_level:
        try:
            level_map = {
                "HIGH": types.ThinkingLevel.HIGH,
                "MEDIUM": types.ThinkingLevel.MEDIUM,
                "LOW": types.ThinkingLevel.LOW,
                "MINIMAL": types.ThinkingLevel.NONE,
            }
            thinking_config = types.ThinkingConfig(
                thinking_level=level_map.get(thinking_level, types.ThinkingLevel.HIGH)
            )
        except Exception:  # noqa: BLE001, S110 — unsupported thinking config must not block calls
            pass

    config = types.GenerateContentConfig(thinking_config=thinking_config)
    client = genai.Client(api_key=api_key)
    call_start = time.time()

    result_box: dict[str, Any] = {}
    error_box: dict[str, Any] = {}

    def _call() -> None:
        try:
            result_box["response"] = client.models.generate_content(
                model=base_model,
                contents=prompt,
                config=config,
            )
        except Exception as exc:  # noqa: BLE001 — SDK failures are returned to the caller
            error_box["error"] = exc

    t = threading.Thread(target=_call, daemon=True)
    t.start()
    t.join(timeout=timeout_s)
    elapsed_ms = int((time.time() - call_start) * 1000)

    if t.is_alive():
        return GeminiResult(
            model=model,
            tier=tier,
            tier_name=tier_name,
            success=False,
            error=f"api timeout ({timeout_s}s)",
            duration_ms=elapsed_ms,
        )

    if "error" in error_box:
        err = str(error_box["error"])
        is_capacity = "429" in err or "RESOURCE_EXHAUSTED" in err or "quota" in err.lower()
        label = "capacity" if is_capacity else "api_error"
        return GeminiResult(
            model=model,
            tier=tier,
            tier_name=tier_name,
            success=False,
            error=f"{label}: {err[:300]}",
            duration_ms=elapsed_ms,
        )

    response = result_box.get("response")
    if response is None:
        return GeminiResult(
            model=model,
            tier=tier,
            tier_name=tier_name,
            success=False,
            error="empty response object",
            duration_ms=elapsed_ms,
        )

    text = getattr(response, "text", None) or ""
    usage = getattr(response, "usage_metadata", None)
    tokens_in = getattr(usage, "prompt_token_count", None)
    tokens_out = getattr(usage, "candidates_token_count", None)
    total = (tokens_in or 0) + (tokens_out or 0) if (tokens_in or tokens_out) else None

    return GeminiResult(
        content=text,
        model=model,
        tier=tier,
        tier_name=tier_name,
        success=bool(text),
        duration_ms=elapsed_ms,
        input_tokens=tokens_in,
        output_tokens=tokens_out,
        total_tokens=total,
    )


# ---------------------------------------------------------------------------
# Platform integration
# ---------------------------------------------------------------------------

_DEEP_RESEARCH_MODEL_FRAGMENT = "deep-research"


def _ingest_usage_event(result: GeminiResult) -> None:
    """POST a GeminiUsageEvent to platform integration /api/v1/usage/ingest. Fails open."""
    try:
        import httpx

        base = (platform_env("API_URL") or "").rstrip("/")
        api_key = platform_env("API_KEY") or ""
        if not base or not api_key:
            return

        # Use the configured machine label so short-lived hostnames do not split usage records.
        from aido.machine_identity import machine_label

        machine = machine_label()
        tokens_in = result.input_tokens or 0
        tokens_out = result.output_tokens or 0
        total = result.total_tokens or (tokens_in + tokens_out) or None

        event = {
            "id": str(uuid.uuid4()),
            "machine": machine,
            "provider": "gemini",
            "tier_name": result.tier_name,
            "model": result.model,
            "is_deep_research": _DEEP_RESEARCH_MODEL_FRAGMENT in result.model,
            "success": result.success,
            "input_tokens": tokens_in or None,
            "output_tokens": tokens_out or None,
            "total_tokens": total,
            "error_type": result.error if not result.success else None,
            "duration_ms": result.duration_ms,
            "occurred_at": datetime.now(UTC).isoformat(),
            "source_quality": "ok",
        }
        httpx.post(
            f"{base}/api/v1/usage/ingest",
            json={"events": [event]},
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=3.0,
        )
    except Exception:  # noqa: BLE001, S110 — telemetry must fail open
        pass  # fail-open


# ---------------------------------------------------------------------------
# Deep Research Interactions API
# ---------------------------------------------------------------------------


def _run_deep_research(
    prompt: str,
    *,
    timeout_s: int = 3600,
    api_key: str | None = None,
) -> GeminiResult:
    """Submit a Deep Research job via the Interactions API and poll until complete.

    Auth: GEMINI_API_KEY (ai_studio_paid). Cancels on KeyboardInterrupt.
    POST /v1beta/interactions → poll GET until state == "completed".
    """
    if not api_key:
        return GeminiResult(
            model="deep-research",
            tier=3,
            tier_name="ai_studio_paid",
            success=False,
            error="GEMINI_API_KEY not set",
        )

    auth_param = f"?key={api_key}"
    submit_url = f"{_INTERACTIONS_BASE}{auth_param}"

    payload = json.dumps(
        {
            "agent": _DEEP_RESEARCH_AGENT,
            "input": prompt,
            "background": True,
            "store": True,
        }
    ).encode()

    call_start = time.time()

    req = urllib.request.Request(
        submit_url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            interaction = json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        body = exc.read()[:200].decode(errors="replace")
        return GeminiResult(
            model="deep-research",
            tier=3,
            tier_name="ai_studio_paid",
            success=False,
            error=f"submit failed: HTTP {exc.code}: {body}",
            duration_ms=int((time.time() - call_start) * 1000),
        )
    except Exception as exc:  # noqa: BLE001 — submit failures are returned as GeminiResult
        return GeminiResult(
            model="deep-research",
            tier=3,
            tier_name="ai_studio_paid",
            success=False,
            error=f"submit failed: {exc}",
            duration_ms=int((time.time() - call_start) * 1000),
        )

    interaction_id = interaction.get("id") or interaction.get("name", "").split("/")[-1]
    if not interaction_id:
        return GeminiResult(
            model="deep-research",
            tier=3,
            tier_name="ai_studio_paid",
            success=False,
            error=f"no interaction ID in submit response: {interaction}",
            duration_ms=int((time.time() - call_start) * 1000),
        )

    poll_url = f"{_INTERACTIONS_BASE}/{interaction_id}{auth_param}"
    status_data: dict = {}

    def _cancel() -> None:
        try:
            urllib.request.urlopen(urllib.request.Request(poll_url, method="DELETE"), timeout=10)
        except Exception:  # noqa: BLE001, S110 — cancellation cleanup is best effort
            pass

    try:
        while True:
            elapsed = int(time.time() - call_start)
            if elapsed > timeout_s:
                _cancel()
                return GeminiResult(
                    model="deep-research",
                    tier=3,
                    tier_name="ai_studio_paid",
                    success=False,
                    error=f"timed out after {elapsed}s",
                    duration_ms=elapsed * 1000,
                )

            time.sleep(_DEEP_RESEARCH_POLL_INTERVAL)
            elapsed = int(time.time() - call_start)
            print(f"  [deep-research] polling... {elapsed}s elapsed", flush=True)  # noqa: T201

            try:
                with urllib.request.urlopen(
                    urllib.request.Request(poll_url, method="GET"), timeout=30
                ) as resp:
                    status_data = json.loads(resp.read())
            except Exception:  # noqa: BLE001, S112 — polling retries transient request failures
                continue

            state = (status_data.get("state") or status_data.get("status") or "").lower()
            if state and state not in {"completed", "failed", "cancelled", "error"}:
                print(f"  [deep-research] state: {state}", flush=True)  # noqa: T201
            if state == "completed":
                break
            if state in {"failed", "cancelled", "error"}:
                return GeminiResult(
                    model="deep-research",
                    tier=3,
                    tier_name="ai_studio_paid",
                    success=False,
                    error=f"interaction {state}: {status_data}",
                    duration_ms=int((time.time() - call_start) * 1000),
                )

    except KeyboardInterrupt:
        _cancel()
        return GeminiResult(
            model="deep-research",
            tier=3,
            tier_name="ai_studio_paid",
            success=False,
            error="cancelled by user",
            duration_ms=int((time.time() - call_start) * 1000),
        )

    outputs = status_data.get("outputs", [])
    content = outputs[-1].get("text", "") if outputs else ""
    elapsed_ms = int((time.time() - call_start) * 1000)

    if not content:
        return GeminiResult(
            model="deep-research",
            tier=3,
            tier_name="ai_studio_paid",
            success=False,
            error=f"no output text in completed response: {status_data}",
            duration_ms=elapsed_ms,
        )

    result = GeminiResult(
        content=content,
        model="deep-research",
        tier=3,
        tier_name="ai_studio_paid",
        success=True,
        duration_ms=elapsed_ms,
    )
    _ingest_usage_event(result)
    return result


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def run_gemini(
    prompt: str,
    *,
    model: str = "pro",
    timeout_s: int = 600,
    start_tier: int | None = None,
    operation: Any = None,
) -> GeminiResult:
    """Run one Gemini turn through the request-bound dispatcher.

    ``start_tier`` remains accepted for source compatibility but route selection
    is now exclusively the resolver's ordered grant plan.
    """
    from aido.auth import CallTarget, Operation
    from aido.backends.turn import TurnRequest
    from aido.dispatch import build_authorized_invoke, build_dispatcher
    from aido.families import Family

    del start_tier
    resolved_operation = operation or Operation.GENERAL
    endpoint = (
        "interactions"
        if resolved_operation in {Operation.GEMINI_INTERACTIONS, Operation.GEMINI_DEEP_RESEARCH}
        else "messages"
    )
    response = build_authorized_invoke(build_dispatcher())(
        CallTarget(Family.GEMINI, resolved_operation, model, endpoint),
        TurnRequest(prompt, model, timeout_s=timeout_s),
    )
    tier = 3 if response.backend == "gemini-api" else 1
    usage = response.usage or {}
    return GeminiResult(
        content=response.content,
        model=response.model,
        success=response.success,
        error=response.error or "",
        input_tokens=usage.get("input_tokens"),
        output_tokens=usage.get("output_tokens"),
        total_tokens=usage.get("total_tokens"),
        tier=tier,
        tier_name={1: "oauth", 3: "ai_studio_paid"}[tier],
    )
