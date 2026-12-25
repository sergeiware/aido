"""Mid-run quota monitor — pure-function module (TASK-0 T-01 + T-04 + T-05).

No ai-cli-utils imports anywhere in this module.

T-04: NATS-native scrape trigger/KV reader functions (nats-py direct).
T-05: Interrupt response handling — handle_interrupt_response(), handle_scrape_miss(),
      QuotaAbortError. handle_scrape_miss() calls langgraph.types.interrupt() (local
      import — only coupling to LangGraph in this module).
"""

from __future__ import annotations

import time
from typing import Literal

# ---------------------------------------------------------------------------
# Tier type
# ---------------------------------------------------------------------------

Tier = Literal["NORMAL", "CAUTIOUS", "RESTRICTED", "EXHAUSTED"]

# Ordered from lowest to highest severity — index used for comparison.
_TIER_ORDER: tuple[str, ...] = ("NORMAL", "CAUTIOUS", "RESTRICTED", "EXHAUSTED")

# Tier-boundary percentages (inclusive lower, exclusive upper for the transition).
# 0–69.9 = NORMAL, 70–84.9 = CAUTIOUS, 85–94.9 = RESTRICTED, 95–100 = EXHAUSTED.
_TIER_THRESHOLDS: dict[str, float] = {
    "CAUTIOUS": 70.0,
    "RESTRICTED": 85.0,
    "EXHAUSTED": 95.0,
}

# ---------------------------------------------------------------------------
# Core tier logic
# ---------------------------------------------------------------------------


def pct_to_tier(pct: float) -> Tier:
    """Map a quota percentage to the corresponding tier.

    Boundaries (lower-inclusive):
      NORMAL: [0, 70) | CAUTIOUS: [70, 85) | RESTRICTED: [85, 95) | EXHAUSTED: [95, 100]
    """
    if pct >= _TIER_THRESHOLDS["EXHAUSTED"]:
        return "EXHAUSTED"
    if pct >= _TIER_THRESHOLDS["RESTRICTED"]:
        return "RESTRICTED"
    if pct >= _TIER_THRESHOLDS["CAUTIOUS"]:
        return "CAUTIOUS"
    return "NORMAL"


def estimate_current_pct(
    last_scrape_pct: float,
    tokens_since_scrape: int,
    weekly_cap_tokens: int,
) -> float:
    """Estimate current quota % from last scrape + token delta.

    Returns estimated percentage (0.0–100.0). If weekly_cap_tokens is 0 or
    unknown, returns last_scrape_pct unchanged (safe fallback, no division).
    """
    if weekly_cap_tokens <= 0:
        return last_scrape_pct
    delta_pct = (tokens_since_scrape / weekly_cap_tokens) * 100.0
    return min(100.0, last_scrape_pct + delta_pct)


def cadence_seconds_for_tier(tier: Tier) -> int:
    """Return the scrape cadence in seconds for a given tier.

    NORMAL=5 min, CAUTIOUS=3 min, RESTRICTED/EXHAUSTED=2 min.
    """
    cadences: dict[str, int] = {
        "NORMAL": 300,
        "CAUTIOUS": 180,
        "RESTRICTED": 120,
        "EXHAUSTED": 120,
    }
    return cadences.get(tier, 300)


def within_proximity_buffer(pct: float, tier: Tier, buffer_pct: float = 3.0) -> bool:
    """Return True if pct is within buffer_pct below the next tier boundary.

    Used to trigger an early scrape before crossing into a new tier.
    Always returns False if already at EXHAUSTED (no higher tier).
    """
    current_idx = _TIER_ORDER.index(tier) if tier in _TIER_ORDER else 0
    if current_idx >= len(_TIER_ORDER) - 1:
        return False  # already at EXHAUSTED
    next_tier = _TIER_ORDER[current_idx + 1]
    boundary = _TIER_THRESHOLDS.get(next_tier, 100.0)
    return (boundary - buffer_pct) <= pct < boundary


def should_trigger_scrape(
    tier: Tier,
    last_scrape_ts: float,
    last_scrape_request_ts: float,
    *,
    current_pct: float | None = None,
    dedup_window_s: float = 30.0,
    proximity_buffer_pct: float = 3.0,
) -> bool:
    """Return True if a new scrape should be triggered now.

    Triggers when either:
    - Tier cadence has elapsed since last_scrape_ts, OR
    - current_pct is within proximity_buffer_pct of the next tier boundary.

    In-process dedup (D7(b)): returns False if a request was sent within
    dedup_window_s of now, regardless of cadence.
    """
    now = time.time()

    # In-process dedup: suppress if a request was recently sent.
    if last_scrape_request_ts > 0 and (now - last_scrape_request_ts) < dedup_window_s:
        return False

    # Cadence trigger: enough time has elapsed since the last actual scrape result.
    cadence = cadence_seconds_for_tier(tier)
    if last_scrape_ts <= 0 or (now - last_scrape_ts) >= cadence:
        return True

    # Proximity trigger: close to next tier boundary even if cadence hasn't elapsed.
    return bool(
        current_pct is not None and within_proximity_buffer(current_pct, tier, proximity_buffer_pct)
    )


# ---------------------------------------------------------------------------
# Token accounting
# ---------------------------------------------------------------------------


def tokens_since_timestamp(token_usage_log: list[dict], since_ts: float) -> int:
    """Sum input + output tokens for all log entries at or after since_ts.

    Entries missing 'ts' are treated as ts=0 (i.e., included when since_ts=0,
    excluded when since_ts>0 — conservative for delta estimation).
    """
    total = 0
    for entry in token_usage_log:
        ts = entry.get("ts", 0)
        if ts >= since_ts:
            total += entry.get("input_tokens", 0) + entry.get("output_tokens", 0)
    return total


# ---------------------------------------------------------------------------
# Display rendering
# ---------------------------------------------------------------------------

# ANSI color codes per tier.
_TIER_COLORS: dict[str, str] = {
    "NORMAL": "\033[32m",  # green
    "CAUTIOUS": "\033[33m",  # yellow
    "RESTRICTED": "\033[31m",  # red
    "EXHAUSTED": "\033[35m",  # magenta
}
_RESET = "\033[0m"


def render_status_line(
    node: str,
    claude_pct: float,
    tier: Tier,
    *,
    fresh: bool = False,
    last_scrape_age_s: float = 0.0,
    tokens_since_scrape: int = 0,
) -> str:
    """Render a one-line quota status string for a node (emitted at DEBUG level).

    Includes ANSI color for the tier. 'fresh' marks a just-scraped snapshot.
    """
    color = _TIER_COLORS.get(tier, "")
    freshness = (
        " [fresh]" if fresh else f" (+{tokens_since_scrape:,}tok, age {last_scrape_age_s:.0f}s)"
    )
    return (
        f"  {color}[quota]{_RESET} node={node} "
        f"claude={claude_pct:.1f}% tier={color}{tier}{_RESET}{freshness}"
    )


def should_interrupt(current_tier: Tier, previous_tier: Tier) -> bool:
    """Return True if an interrupt should fire for this tier transition.

    Per D9: interrupt only on ASCENDING transitions into RESTRICTED or EXHAUSTED.
    Descending transitions (e.g., RESTRICTED → CAUTIOUS after downgrade) are silent.
    No interrupt on CAUTIOUS entry — banners only at CAUTIOUS level.
    """
    if current_tier not in _TIER_ORDER or previous_tier not in _TIER_ORDER:
        return False
    current_idx = _TIER_ORDER.index(current_tier)
    previous_idx = _TIER_ORDER.index(previous_tier)
    return current_idx > previous_idx and current_tier in ("RESTRICTED", "EXHAUSTED")


def tier_transition_banner(from_tier: Tier, to_tier: Tier) -> str:
    """Render a tier-transition banner string (per D10: both ascending and descending).

    Returns empty string if from_tier == to_tier.
    """
    if from_tier == to_tier:
        return ""
    if from_tier not in _TIER_ORDER or to_tier not in _TIER_ORDER:
        return ""
    ascending = _TIER_ORDER.index(to_tier) > _TIER_ORDER.index(from_tier)
    direction = "▲" if ascending else "▼"
    color = _TIER_COLORS.get(to_tier, "")
    bar = "=" * 50
    return (
        f"\n  {color}{bar}{_RESET}\n"
        f"  {color}{direction} Quota tier: {from_tier} → {to_tier}{_RESET}\n"
        f"  {color}{bar}{_RESET}\n"
    )


# ---------------------------------------------------------------------------
# T-04: NATS scrape trigger + KV reader + preflight checks
# ---------------------------------------------------------------------------

# NATS subjects and KV keys follow the AI-CLI-57 convention:
#   quota.scrape.request.{machine}  — trigger subject (aido publishes, quota_watch subscribes)
#   hw_state[quota.claude.current.{machine}]  — latest snapshot KV key
#   hw_state[quota.scrape.ack.{machine}]      — scrape-ack KV key
#   hw_state[quota_watch.heartbeat.{machine}] — quota_watch liveness KV key

_NATS_BUCKET = "hw_state"
_HEARTBEAT_STALE_S: float = 180.0  # >3 min without heartbeat → quota_watch considered down
_SNAPSHOT_STALE_S: float = 900.0  # >15 min stale snapshot → preflight triggers sync scrape


class PreflightError(RuntimeError):
    """Raised when NATS connectivity or quota_watch liveness checks fail."""


class ScrapeMissError(TimeoutError):
    """Raised when wait_for_scrape_ack() times out without a fresh ack."""


def _get_nats_servers(config: dict | None = None) -> list[str]:
    """Extract NATS server list from config, falling back to localhost."""
    if config:
        servers = config.get("messaging", {}).get("nats_servers")
        if servers:
            return list(servers)
    return ["nats://localhost:4222"]


def trigger_scrape(machine: str, config: dict | None = None) -> None:
    """Publish a scrape request to quota_watch on this machine (non-blocking).

    Publishes to ``quota.scrape.request.{machine}`` via NATS core pub/sub.
    Fire-and-forget — returns immediately. NATS unavailability is silently
    ignored (the caller decides whether to handle the miss).
    """
    import asyncio
    import json as _json

    nats_servers = _get_nats_servers(config)

    async def _publish() -> None:
        try:
            import nats

            nc = await asyncio.wait_for(nats.connect(nats_servers), timeout=3.0)
            try:
                await nc.publish(
                    f"quota.scrape.request.{machine}",
                    _json.dumps({"ts": time.time()}).encode(),
                )
                await nc.flush()
            finally:
                await nc.close()
        except Exception:  # noqa: BLE001, S110 — NATS scrape trigger publish failure is best-effort; caller may retry or fail
            pass

    try:
        asyncio.run(_publish())
    except Exception:  # noqa: BLE001, S110 — asyncio.run failure for scrape trigger is non-fatal
        pass


def get_latest_snapshot(machine: str, config: dict | None = None) -> dict | None:
    """Read the latest quota snapshot from NATS KV.

    Returns the raw payload dict from ``hw_state[quota.claude.current.{machine}]``
    or ``None`` if NATS is unreachable or the key does not exist yet.
    """
    import asyncio
    import json as _json

    nats_servers = _get_nats_servers(config)
    result: list[dict | None] = [None]

    async def _read() -> None:
        try:
            import nats

            nc = await asyncio.wait_for(nats.connect(nats_servers), timeout=3.0)
            try:
                js = nc.jetstream()
                kv = await asyncio.wait_for(js.key_value(_NATS_BUCKET), timeout=1.0)
                entry = await asyncio.wait_for(
                    kv.get(f"quota.claude.current.{machine}"), timeout=1.0
                )
                if entry.value is not None:
                    result[0] = _json.loads(entry.value)
            finally:
                await nc.close()
        except Exception:  # noqa: BLE001, S110 — NATS KV read failure leaves result as None (snapshot unavailable)
            pass

    try:
        asyncio.run(_read())
    except Exception:  # noqa: BLE001, S110 — asyncio.run failure for snapshot read leaves result as None
        pass

    return result[0]


def wait_for_scrape_ack(
    machine: str,
    last_request_ts: float,
    *,
    timeout_s: int = 35,
    poll_interval_s: float = 1.0,
    config: dict | None = None,
) -> dict:
    """Poll the scrape ack KV key until a fresh ack arrives or timeout.

    Reads ``hw_state[quota.scrape.ack.{machine}]`` every ``poll_interval_s``
    seconds. Returns the fresh snapshot payload dict when the ack's
    ``scraped_at`` timestamp is greater than ``last_request_ts``.

    Raises ``ScrapeMissError`` if no fresh ack arrives within ``timeout_s``.
    """
    import asyncio
    import json as _json

    nats_servers = _get_nats_servers(config)
    deadline = time.time() + timeout_s

    async def _get_ack_ts() -> float | None:
        try:
            import nats

            nc = await asyncio.wait_for(nats.connect(nats_servers), timeout=2.0)
            try:
                js = nc.jetstream()
                kv = await asyncio.wait_for(js.key_value(_NATS_BUCKET), timeout=1.0)
                entry = await asyncio.wait_for(kv.get(f"quota.scrape.ack.{machine}"), timeout=1.0)
                if entry.value is not None:
                    payload = _json.loads(entry.value)
                    return float(payload.get("scraped_at", 0.0))
            finally:
                await nc.close()
        except Exception:  # noqa: BLE001, S110 — NATS ack read failure returns None (no ack received)
            pass
        return None

    while time.time() < deadline:
        try:
            ack_ts = asyncio.run(_get_ack_ts())
        except Exception:  # noqa: BLE001 — asyncio.run failure for ack read treats as no ack; poll continues
            ack_ts = None

        if ack_ts is not None and ack_ts > last_request_ts:
            snapshot = get_latest_snapshot(machine, config)
            if snapshot is not None:
                return snapshot
            # Ack arrived but snapshot unreadable — treat as miss
            break

        time.sleep(poll_interval_s)

    raise ScrapeMissError(
        f"No fresh scrape ack from quota_watch on {machine!r} within {timeout_s}s. "
        "quota_watch may be down or NATS unreachable."
    )


def run_preflight_checks(machine: str, config: dict | None = None) -> dict:
    """Run pre-run NATS + quota_watch liveness checks.

    Checks (in order):
    1. NATS round-trip — publish to a test subject and confirm connection.
    2. quota_watch heartbeat — reads ``hw_state[quota_watch.heartbeat.{machine}]``;
       raises PreflightError if stale (>180s) or absent.
    3. Snapshot freshness — if ``hw_state[quota.claude.current.{machine}]`` is
       stale (>15 min) or absent, fires trigger_scrape() and waits for ack.

    Returns the current snapshot dict on success.
    Raises ``PreflightError`` on NATS failure or stale/absent quota_watch heartbeat.
    Raises ``ScrapeMissError`` if the initial scrape times out.
    """
    import asyncio
    import json as _json

    nats_servers = _get_nats_servers(config)

    # --- Check 1: NATS round-trip ---
    async def _nats_ping() -> bool:
        try:
            import nats

            nc = await asyncio.wait_for(nats.connect(nats_servers), timeout=3.0)
            await nc.close()
            return True
        except Exception:  # noqa: BLE001 — NATS ping failure returns False (NATS unreachable)
            return False

    try:
        reachable = asyncio.run(_nats_ping())
    except Exception:  # noqa: BLE001 — asyncio.run failure for NATS ping returns False
        reachable = False

    if not reachable:
        raise PreflightError(
            f"NATS unreachable at {nats_servers}. "
            "Ensure the NATS server is running and nats_servers config is correct."
        )

    # --- Check 2: quota_watch heartbeat ---
    async def _get_heartbeat_ts() -> float | None:
        try:
            import nats

            nc = await asyncio.wait_for(nats.connect(nats_servers), timeout=3.0)
            try:
                js = nc.jetstream()
                kv = await asyncio.wait_for(js.key_value(_NATS_BUCKET), timeout=1.0)
                entry = await asyncio.wait_for(
                    kv.get(f"quota_watch.heartbeat.{machine}"), timeout=1.0
                )
                if entry.value is not None:
                    payload = _json.loads(entry.value)
                    return float(payload.get("ts", 0.0))
            finally:
                await nc.close()
        except Exception:  # noqa: BLE001, S110 — NATS heartbeat read failure returns None (quota_watch status unknown)
            pass
        return None

    try:
        heartbeat_ts = asyncio.run(_get_heartbeat_ts())
    except Exception:  # noqa: BLE001 — asyncio.run failure for heartbeat read leaves heartbeat_ts as None
        heartbeat_ts = None

    if heartbeat_ts is None or (time.time() - heartbeat_ts) > _HEARTBEAT_STALE_S:
        age_s = (time.time() - heartbeat_ts) if heartbeat_ts else float("inf")
        raise PreflightError(
            f"quota_watch heartbeat on {machine!r} is stale ({age_s:.0f}s old, "
            f"threshold {_HEARTBEAT_STALE_S:.0f}s). "
            "Ensure 'ai quota watch start' is running on this machine."
        )

    # --- Check 3: snapshot freshness ---
    snapshot = get_latest_snapshot(machine, config)
    if snapshot is None or (time.time() - snapshot.get("ts", 0.0)) > _SNAPSHOT_STALE_S:
        request_ts = time.time()
        trigger_scrape(machine, config)
        snapshot = wait_for_scrape_ack(machine, request_ts, config=config)

    return snapshot


# ---------------------------------------------------------------------------
# T-05: Interrupt response handling
# ---------------------------------------------------------------------------

# edit_config whitelist (OQ2 approved).
_EDIT_CONFIG_WHITELIST: frozenset[str] = frozenset(
    {"adversarial_model", "moa_enabled", "gap_analysis_enabled", "max_rounds", "extensions_enabled"}
)

# Defensive defaults applied on "downgrade" (Gemini Flash critic, MoA off, extensions off).
_DOWNGRADE_DEFAULTS: dict = {
    "adversarial_model": "gemini-flash",
    "moa_enabled": False,
    "extensions_enabled": False,
}


class QuotaAbortError(RuntimeError):
    """Raised when user selects 'abort' at a quota interrupt gate."""


def handle_interrupt_response(response: str | dict, *, current_tier: str) -> dict:
    """Process a quota_gate interrupt response and return state updates.

    Per D5(a): structured single interrupt — wrap_up/downgrade/continue/abort
    resolve immediately; edit_config chains a secondary interrupt for field+value.
    Per D6(b): populate config_overrides for downgrade and edit_config.

    Returns a dict of state field updates to merge into the node's return value.
    Raises QuotaAbortError for 'abort' (caller must catch and surface to CLI).

    For scrape-miss options (retry_scrape, enter_manually, disable_monitoring)
    use handle_scrape_miss() instead.
    """
    if isinstance(response, str):
        option = response
        data: dict = {}
    else:
        option = response.get("option", "continue")
        data = response

    if option == "wrap_up":
        return {"converged": True, "early_exit_reason": "quota_restricted"}

    if option == "downgrade":
        return {"config_overrides": _DOWNGRADE_DEFAULTS.copy()}

    if option == "continue":
        return {"quota_acknowledged_tier": current_tier}

    if option == "edit_config":
        # Secondary interrupt: ask for field name, then value.
        from langgraph.types import interrupt as _interrupt

        field = data.get("edit_field") or _interrupt(
            {
                "type": "edit_config_field",
                "message": "Enter config field to edit:",
                "options": sorted(_EDIT_CONFIG_WHITELIST),
            }
        )
        if field not in _EDIT_CONFIG_WHITELIST:
            return {}  # unknown field — silently ignore
        value = data.get("edit_value")
        if value is None:
            value = _interrupt(
                {
                    "type": "edit_config_value",
                    "field": field,
                    "message": f"Enter new value for '{field}':",
                }
            )
        return {"config_overrides": {field: value}}

    if option == "abort":
        raise QuotaAbortError("User aborted at quota gate.")

    return {}


def handle_scrape_miss(machine: str, config: dict | None = None) -> dict:
    """Fire interrupt() for scrape-miss pause and return state updates.

    Presents 4-option menu: retry_scrape / enter_manually / disable_monitoring / abort.
    On retry_scrape: triggers another NATS scrape and waits 35s for ack; if still
    no ack, re-presents this menu (does not crash). On enter_manually: user supplies
    current quota %; snapshot recorded with manual=True. On disable_monitoring: returns
    quota_monitor_enabled=False. On abort: raises QuotaAbortError.
    """
    from langgraph.types import interrupt as _interrupt

    while True:
        response = _interrupt(
            {
                "type": "scrape_miss",
                "message": (
                    "quota_watch scrape ack not received within 35s. "
                    "Options: retry_scrape / enter_manually / disable_monitoring / abort"
                ),
                "options": ["retry_scrape", "enter_manually", "disable_monitoring", "abort"],
            }
        )

        option = response if isinstance(response, str) else response.get("option", "retry_scrape")

        if option == "retry_scrape":
            request_ts = time.time()
            trigger_scrape(machine, config)
            try:
                snapshot = wait_for_scrape_ack(machine, request_ts, config=config)
                return {"last_quota_snapshot": snapshot, "last_scrape_request_ts": request_ts}
            except ScrapeMissError:
                # Re-present menu on second timeout.
                continue

        if option == "enter_manually":
            raw = (
                response
                if isinstance(response, (int, float))
                else (response.get("manual_pct") if isinstance(response, dict) else None)
            )
            if raw is None:
                raw = _interrupt(
                    {
                        "type": "enter_quota_pct",
                        "message": "Enter current Claude weekly quota % (0–100):",
                    }
                )
            pct = float(raw)
            snapshot = {
                "pct": pct,
                "scraped_at": time.time(),
                "weekly_cap_tokens": 0,
                "manual": True,
            }
            return {"last_quota_snapshot": snapshot}

        if option == "disable_monitoring":
            return {"quota_monitor_enabled": False}

        if option == "abort":
            raise QuotaAbortError("User aborted at scrape-miss gate.")

        # Unknown option — loop to re-present.
