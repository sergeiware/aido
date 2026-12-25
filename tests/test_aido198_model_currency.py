"""TASK-0 T-06 — model-currency awareness (harvest + compare + INFO + report)."""

from __future__ import annotations

import json
import os

import pytest

from aido.tracking import model_currency as mc


@pytest.fixture(autouse=True)
def _isolate_cache_and_env(tmp_path, monkeypatch):
    """Point the currency cache at a tmp dir and clear ANTHROPIC_* pins per test."""
    monkeypatch.setenv("AIDO_DATA_DIR", str(tmp_path))
    for key in list(os.environ):
        if key.startswith("ANTHROPIC_") or key == "AIDO_MODEL_CURRENCY_CHECK":
            monkeypatch.delenv(key, raising=False)
    return tmp_path


class TestFamilyOf:
    @pytest.mark.parametrize(
        "model_id,family",
        [
            ("claude-opus-4-8", "opus"),
            ("claude-sonnet-4-6", "sonnet"),
            ("claude-haiku-4-5-20251001", "haiku"),
            ("claude-fable-5", "fable"),
            ("gemini-3.1-pro", None),
            ("random", None),
            ("", None),
        ],
    )
    def test_family_of(self, model_id, family):
        assert mc._family_of(model_id) == family


class TestHarvest:
    def test_records_resolved_id_per_family(self, tmp_path):
        mc.record_from_response({"claude-sonnet-5": {"output_tokens": 10}}, now=1000.0)
        cache = json.loads((tmp_path / "model-currency.json").read_text())
        assert cache["harvested"]["sonnet"]["resolved_id"] == "claude-sonnet-5"
        assert cache["harvested"]["sonnet"]["seen_at"] == 1000.0

    def test_empty_modelusage_is_noop(self, tmp_path):
        mc.record_from_response({}, now=1.0)
        mc.record_from_response(None, now=1.0)
        assert not (tmp_path / "model-currency.json").exists()

    def test_updates_on_newer_id(self):
        mc.record_from_response({"claude-sonnet-4-6": {}}, now=1.0)
        mc.record_from_response({"claude-sonnet-5": {}}, now=2.0)
        assert mc.latest_by_family()["sonnet"] == "claude-sonnet-5"

    def test_malformed_entry_does_not_raise(self):
        # A non-dict modelUsage must be a safe no-op (fail-open).
        mc.record_from_response("not-a-dict")  # type: ignore[arg-type]
        assert mc.latest_by_family() == {}


class TestEnvPins:
    def test_gathers_pins(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_DEFAULT_SONNET_MODEL", "claude-sonnet-4-6")
        monkeypatch.setenv("ANTHROPIC_DEFAULT_OPUS_MODEL", "claude-opus-4-7")
        pins = mc.gather_env_pins()
        assert pins == {"sonnet": "claude-sonnet-4-6", "opus": "claude-opus-4-7"}

    def test_no_pins_when_unset(self):
        assert mc.gather_env_pins() == {}


class TestCurrencyLines:
    def test_line_emitted_when_pin_lags_latest(self):
        pins = {"sonnet": "claude-sonnet-4-6"}
        latest = {"sonnet": "claude-sonnet-5"}
        lines = mc.currency_lines(pins, latest)
        assert len(lines) == 1
        assert "sonnet" in lines[0]
        assert "claude-sonnet-4-6" in lines[0]
        assert "claude-sonnet-5" in lines[0]

    def test_no_line_when_pin_equals_latest(self):
        assert mc.currency_lines({"sonnet": "claude-sonnet-5"}, {"sonnet": "claude-sonnet-5"}) == []

    def test_no_line_when_pin_equals_latest_across_at_form(self):
        # Canonicalization: @-form pin vs dash-form latest are the same version.
        lines = mc.currency_lines(
            {"haiku": "claude-haiku-4-5@20251001"},
            {"haiku": "claude-haiku-4-5-20251001"},
        )
        assert lines == []

    def test_no_line_when_not_pinned(self):
        # Max path: bare alias, never pinned → nothing to flag even if latest known.
        assert mc.currency_lines({}, {"sonnet": "claude-sonnet-5"}) == []

    def test_no_line_when_no_latest_known(self):
        assert mc.currency_lines({"sonnet": "claude-sonnet-4-6"}, {}) == []


class TestEmitCurrencyInfo:
    def test_suppressed_by_env_flag(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_DEFAULT_SONNET_MODEL", "claude-sonnet-4-6")
        mc.record_from_response({"claude-sonnet-5": {}}, now=1.0)
        monkeypatch.setenv("AIDO_MODEL_CURRENCY_CHECK", "0")
        assert mc.emit_currency_info() == []

    def test_emits_and_returns_lines(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_DEFAULT_SONNET_MODEL", "claude-sonnet-4-6")
        mc.record_from_response({"claude-sonnet-5": {}}, now=1.0)
        lines = mc.emit_currency_info()
        assert len(lines) == 1
        assert "sonnet" in lines[0]

    def test_fail_open_returns_empty_on_error(self, monkeypatch):
        # If currency_lines blows up, emit must swallow it and return [].
        monkeypatch.setattr(mc, "currency_lines", lambda: (_ for _ in ()).throw(RuntimeError("x")))
        assert mc.emit_currency_info() == []


class TestModelsReport:
    def test_report_shows_pinned_and_bare(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_DEFAULT_SONNET_MODEL", "claude-sonnet-4-6")
        mc.record_from_response({"claude-sonnet-5": {}}, now=1.0)
        report = mc.format_models_report()
        assert "sonnet" in report
        assert "claude-sonnet-4-6" in report  # the pin
        assert "claude-sonnet-5" in report  # latest seen
        assert "behind latest" in report  # delta flagged
        # opus is unpinned in this test → bare-alias note
        assert "never pinned" in report
