"""Local spend ledger guard for the paid Gemini route.

Google exposes no API for the remaining prepaid Gemini balance, so the guard derives it:
the configured credit total as of a date, minus the estimated cost of every paid call
recorded in a local JSONL ledger since that date. A paid call is refused when the balance
left after one more worst-case call would drop below the floor. Everything fails closed:
a missing or unreadable config or ledger refuses the route, never opens it.

The config is a YAML file read at call time, so editing it (a top-up, a new floor) takes
effect on the next call with no restart. Its path is ``AIDO_GEMINI_CREDIT_CONFIG`` or
``~/.config/aido/gemini-credit.yaml``::

    total_usd: 120.0
    as_of: "2026-12-08T00:00:00+00:00"
    floor_usd: 10.0
    reserve_usd: 5.0
    deep_research_usd: 5.0
    input_usd_per_mtok: 2.5
    output_usd_per_mtok: 15.0
    ledger_path: ~/.local/state/aido/gemini-credit-ledger.jsonl
    alert_command: [git-inbox, send, --to, "<chief>", --re, "Gemini credit floor", --body, "{message}"]

The estimate drifts from Google's billing, so a top-up or a periodic check against the
billing page means updating ``total_usd`` and ``as_of``. A Budget API reconcile is tracked
separately (TASK-0 child).
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import structlog

log = structlog.get_logger("aido.gemini_credit")

CONFIG_ENV = "AIDO_GEMINI_CREDIT_CONFIG"
_DEFAULT_CONFIG = Path("~/.config/aido/gemini-credit.yaml")
_DEFAULT_LEDGER = Path("~/.local/state/aido/gemini-credit-ledger.jsonl")
_KNOWN_KEYS = frozenset(
    {
        "total_usd",
        "as_of",
        "floor_usd",
        "reserve_usd",
        "deep_research_usd",
        "input_usd_per_mtok",
        "output_usd_per_mtok",
        "ledger_path",
        "alert_command",
    }
)


class CreditGuardError(RuntimeError):
    """The guard cannot prove the paid route is safe; callers treat it as a refusal."""


@dataclass(frozen=True)
class CreditConfig:
    total_usd: float
    as_of: datetime
    floor_usd: float
    reserve_usd: float
    deep_research_usd: float
    input_usd_per_mtok: float
    output_usd_per_mtok: float
    ledger_path: Path
    alert_command: tuple[str, ...]


def config_path() -> Path:
    return Path(os.environ.get(CONFIG_ENV) or _DEFAULT_CONFIG).expanduser()


def _number(raw: dict, key: str, default: float | None) -> float:
    value = raw.get(key, default)
    if value is None:
        raise CreditGuardError(f"{key} is required in the Gemini credit config")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise CreditGuardError(f"{key} must be a non-negative number")
    return float(value)


def load_config() -> CreditConfig:
    path = config_path()
    if not path.is_file():
        raise CreditGuardError(f"Gemini credit config not found at {path}")
    try:
        import yaml

        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CreditGuardError(f"Gemini credit config unreadable at {path}: {exc}") from exc
    except Exception as exc:
        raise CreditGuardError(f"Gemini credit config unreadable at {path}: {exc}") from exc
    if not isinstance(raw, dict) or raw.keys() - _KNOWN_KEYS:
        raise CreditGuardError("Gemini credit config must be a mapping of recognized keys")
    try:
        as_of = datetime.fromisoformat(str(raw["as_of"]))
    except (KeyError, ValueError) as exc:
        raise CreditGuardError("as_of must be an ISO 8601 timestamp") from exc
    if as_of.tzinfo is None:
        as_of = as_of.replace(tzinfo=UTC)
    alert = raw.get("alert_command") or []
    if not isinstance(alert, list) or not all(isinstance(part, str) for part in alert):
        raise CreditGuardError("alert_command must be a list of strings")
    return CreditConfig(
        total_usd=_number(raw, "total_usd", None),
        as_of=as_of,
        floor_usd=_number(raw, "floor_usd", 10.0),
        reserve_usd=_number(raw, "reserve_usd", 5.0),
        deep_research_usd=_number(raw, "deep_research_usd", 5.0),
        input_usd_per_mtok=_number(raw, "input_usd_per_mtok", 2.5),
        output_usd_per_mtok=_number(raw, "output_usd_per_mtok", 15.0),
        ledger_path=Path(raw.get("ledger_path") or _DEFAULT_LEDGER).expanduser(),
        alert_command=tuple(alert),
    )


def _read_ledger(cfg: CreditConfig) -> tuple[float, bool]:
    """Return (estimated spend since as_of, whether the floor alert already fired since)."""
    if not cfg.ledger_path.is_file():
        raise CreditGuardError(
            f"Gemini credit ledger not found at {cfg.ledger_path}; "
            "create it (empty) once the config total is set"
        )
    spent = 0.0
    alerted = False
    try:
        for line in cfg.ledger_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            if datetime.fromisoformat(entry["ts"]) < cfg.as_of:
                continue
            if entry.get("event") == "floor_alert":
                alerted = True
            else:
                spent += float(entry["cost_usd"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise CreditGuardError(
            f"Gemini credit ledger unreadable at {cfg.ledger_path}: {exc}"
        ) from exc
    return spent, alerted


def _append(cfg: CreditConfig, entry: dict) -> None:
    entry = {"ts": datetime.now(UTC).isoformat(), **entry}
    cfg.ledger_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(cfg.ledger_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        os.write(fd, (json.dumps(entry) + "\n").encode())
    finally:
        os.close(fd)


def _alert(cfg: CreditConfig, balance: float) -> None:
    message = (
        f"Gemini paid route stopped: estimated balance ${balance:.2f} is within one worst-case "
        f"call (${cfg.reserve_usd:.2f}) of the ${cfg.floor_usd:.2f} floor. Paid calls are refused "
        "until the config total and as_of are updated after a top-up or a billing-page check."
    )
    log.error("gemini_credit_floor_reached", balance_usd=round(balance, 2), floor_usd=cfg.floor_usd)
    _append(cfg, {"event": "floor_alert", "balance_usd": round(balance, 2)})
    if not cfg.alert_command:
        return
    argv = [part.replace("{message}", message) for part in cfg.alert_command]
    try:
        subprocess.run(argv, check=True, timeout=60, capture_output=True)
    except (OSError, subprocess.SubprocessError) as exc:
        log.error("gemini_credit_alert_failed", error=type(exc).__name__)


def paid_route_allowed() -> bool:
    """Whether the next paid Gemini call can run without crossing the floor. Fails closed."""
    try:
        cfg = load_config()
        spent, alerted = _read_ledger(cfg)
        balance = cfg.total_usd - spent
        if balance - cfg.reserve_usd >= cfg.floor_usd:
            return True
        if not alerted:
            _alert(cfg, balance)
        return False
    except CreditGuardError as exc:
        log.warning("gemini_credit_guard_closed", reason=str(exc))
        return False
    except OSError as exc:
        log.warning("gemini_credit_guard_closed", reason=f"ledger write failed: {exc}")
        return False


def estimate_cost(
    cfg: CreditConfig, *, deep_research: bool, input_tokens: int | None, output_tokens: int | None
) -> float:
    if deep_research:
        return cfg.deep_research_usd
    if input_tokens is None and output_tokens is None:
        return cfg.reserve_usd
    return (
        (input_tokens or 0) * cfg.input_usd_per_mtok
        + (output_tokens or 0) * cfg.output_usd_per_mtok
    ) / 1_000_000


def record_call(
    *, model: str, deep_research: bool, input_tokens: int | None, output_tokens: int | None
) -> None:
    """Append one paid call's estimated cost; a failure leaves the next check closed."""
    try:
        cfg = load_config()
        cost = estimate_cost(
            cfg, deep_research=deep_research, input_tokens=input_tokens, output_tokens=output_tokens
        )
        _append(cfg, {"model": model, "deep_research": deep_research, "cost_usd": round(cost, 6)})
    except (CreditGuardError, OSError) as exc:
        log.error("gemini_credit_record_failed", reason=str(exc))
