"""The paid Gemini route is guarded by a local credit ledger with a configurable floor.

Tests drive the real entry points: ``resolve_auth`` for the route decision and the
dispatcher's Gemini API call for the spend record.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pytest

from aido import gemini_credit
from aido.auth import AuthConfigError, AuthRoute, Operation, resolve_auth
from aido.families import Family
from aido.gemini_credit import paid_route_allowed as _real_guard


@pytest.fixture
def credit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Use the real guard (the suite-wide autouse fixture opens the gate), with a tmp config."""
    monkeypatch.setattr("aido.gemini_credit.paid_route_allowed", _real_guard)
    monkeypatch.setenv("GEMINI_API_KEY", "paid-key")
    monkeypatch.setattr("aido.auth._gemini_subscription_available", lambda: False)
    config = tmp_path / "credit.yaml"
    ledger = tmp_path / "ledger.jsonl"
    monkeypatch.setenv(gemini_credit.CONFIG_ENV, str(config))

    def write(**overrides) -> None:
        values = {
            "total_usd": 30.0,
            "as_of": "2026-12-01T00:00:00+00:00",
            "reserve_usd": 5.0,
            "ledger_path": str(ledger),
        } | overrides
        config.write_text(
            "\n".join(f"{k}: {json.dumps(v)}" for k, v in values.items()), encoding="utf-8"
        )

    write()
    ledger.touch()
    return write, ledger, tmp_path


def _resolve():
    return resolve_auth(
        Family.GEMINI,
        Operation.GEMINI_DEEP_RESEARCH,
        model="deep-research",
        endpoint="interactions",
        profile="personal-cli",
    )


def _spend(ledger: Path, cost: float, when: str = "2026-12-05T00:00:00+00:00") -> None:
    with ledger.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"ts": when, "model": "m", "cost_usd": cost}) + "\n")


def test_paid_route_opens_with_headroom_above_the_floor(credit) -> None:
    _write, ledger, _ = credit
    _spend(ledger, 4.0)
    assert _resolve().route is AuthRoute.SANCTIONED_PAID


def test_paid_route_refuses_once_one_more_call_could_cross_the_floor(credit, tmp_path) -> None:
    write, ledger, _ = credit
    marker = tmp_path / "alert.txt"
    script = tmp_path / "alert.py"
    script.write_text(
        "import sys, pathlib\n"
        "p = pathlib.Path(sys.argv[1])\n"
        "p.write_text(p.read_text() + sys.argv[2] + '\\n' if p.exists() else sys.argv[2] + '\\n')\n",
        encoding="utf-8",
    )
    write(alert_command=[sys.executable, str(script), str(marker), "{message}"])
    _spend(ledger, 16.0)
    with pytest.raises(AuthConfigError, match="credit floor check is unavailable"):
        _resolve()
    with pytest.raises(AuthConfigError):
        _resolve()
    alerts = marker.read_text(encoding="utf-8").splitlines()
    assert len(alerts) == 1
    assert "10.00 floor" in alerts[0]


def test_the_floor_and_total_are_read_at_call_time(credit) -> None:
    write, ledger, _ = credit
    _spend(ledger, 16.0)
    with pytest.raises(AuthConfigError):
        _resolve()
    write(total_usd=100.0)
    assert _resolve().route is AuthRoute.SANCTIONED_PAID


def test_spend_before_as_of_does_not_count(credit) -> None:
    write, ledger, _ = credit
    _spend(ledger, 25.0, when="2026-11-20T00:00:00+00:00")
    assert _resolve().route is AuthRoute.SANCTIONED_PAID


@pytest.mark.parametrize("breakage", ["no_config", "no_ledger", "corrupt_ledger", "bad_config"])
def test_the_guard_fails_closed_when_its_inputs_are_missing_or_unreadable(
    credit, breakage: str
) -> None:
    write, ledger, tmp_path = credit
    if breakage == "no_config":
        (tmp_path / "credit.yaml").unlink()
    elif breakage == "no_ledger":
        ledger.unlink()
    elif breakage == "corrupt_ledger":
        ledger.write_text("not json\n", encoding="utf-8")
    else:
        write(total_usd="plenty")
    with pytest.raises(AuthConfigError, match="credit floor check is unavailable"):
        _resolve()


def test_a_paid_dispatch_records_its_estimated_cost(credit, monkeypatch) -> None:
    from aido.backends.turn import TurnRequest
    from aido.dispatch import _gemini_api_fallback
    from aido.gemini.client import GeminiResult

    write, ledger, _ = credit
    write(deep_research_usd=3.0)
    monkeypatch.setattr(
        "aido.gemini.client._run_deep_research",
        lambda *a, **k: GeminiResult(content="ok", success=True, model="deep-research"),
    )
    grant = _resolve()
    request = TurnRequest(prompt="hi", model="deep-research")
    run = _gemini_api_fallback(
        grant._consume(AuthRoute.SANCTIONED_PAID), grant.target, request, AuthRoute.SANCTIONED_PAID
    )
    assert run is not None
    assert run().success
    entries = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
    assert [e["cost_usd"] for e in entries] == [3.0]
    assert datetime.fromisoformat(entries[0]["ts"]).tzinfo is not None


def test_token_usage_is_priced_from_the_configured_rates(credit, monkeypatch) -> None:
    from aido.backends.turn import TurnRequest
    from aido.dispatch import _gemini_api_fallback
    from aido.gemini.client import GeminiResult

    write, ledger, _ = credit
    write(input_usd_per_mtok=2.0, output_usd_per_mtok=10.0)
    monkeypatch.setattr(
        "aido.gemini.client._try_api_tier",
        lambda *a, **k: GeminiResult(
            content="ok",
            success=True,
            model="gemini-x",
            input_tokens=1_000_000,
            output_tokens=100_000,
        ),
    )
    grant = resolve_auth(
        Family.GEMINI,
        Operation.GEMINI_INTERACTIONS,
        model="gemini-x",
        endpoint="interactions",
        profile="personal-cli",
    )
    request = TurnRequest(prompt="hi", model="gemini-x")
    run = _gemini_api_fallback(
        grant._consume(AuthRoute.SANCTIONED_PAID), grant.target, request, AuthRoute.SANCTIONED_PAID
    )
    assert run is not None
    run()
    entries = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
    assert [e["cost_usd"] for e in entries] == [pytest.approx(3.0)]
