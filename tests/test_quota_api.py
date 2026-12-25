"""Tests for quota_api: Gemini quota read through ``agy usage``."""

import json
import subprocess
import time
from unittest.mock import patch

import pytest

from aido.quota_api import (
    FAMILY_3X,
    FAMILY_25,
    QuotaBucket,
    QuotaSnapshot,
    fetch_quota,
    get_model_family,
    is_family_available,
)


class TestGetModelFamily:
    """Map model IDs to quota families."""

    @pytest.mark.parametrize(
        "model",
        [
            "gemini-3-flash-low",
            "gemini-3-flash-medium",
            "gemini-3-flash-high",
            "gemini-3.1-pro-low",
            "gemini-3.1-pro-medium",
            "gemini-3.1-pro-high",
            "gemini-3-flash-preview",
            "gemini-3.1-pro-preview",
        ],
    )
    def test_3x_models(self, model):
        assert get_model_family(model) == FAMILY_3X

    @pytest.mark.parametrize(
        "model",
        [
            "gemini-2.5-flash",
            "gemini-2.5-pro",
            "gemini-2.5-flash-lite",
        ],
    )
    def test_25_models(self, model):
        assert get_model_family(model) == FAMILY_25

    def test_api_prefix_stripped(self):
        assert get_model_family("api:gemini-3-flash-medium") == FAMILY_3X
        assert get_model_family("api:gemini-2.5-flash") == FAMILY_25

    def test_unknown_gemini_defaults_to_3x(self):
        assert get_model_family("gemini-99-future") == FAMILY_3X


class TestIsFamilyAvailable:
    """Check if a quota family has capacity."""

    def _snapshot(self, *buckets):
        return QuotaSnapshot(
            buckets=[QuotaBucket(m, f, "") for m, f in buckets],
            fetched_at=time.time(),
        )

    def test_available_above_threshold(self):
        snap = self._snapshot(("gemini-3-flash-preview", 0.5))
        assert is_family_available(snap, FAMILY_3X) is True

    def test_exhausted_below_threshold(self):
        snap = self._snapshot(("gemini-3-flash-preview", 0.003))
        assert is_family_available(snap, FAMILY_3X, threshold=0.01) is False

    def test_at_threshold_is_false(self):
        snap = self._snapshot(("gemini-3-flash-preview", 0.01))
        assert is_family_available(snap, FAMILY_3X, threshold=0.01) is False

    def test_no_models_in_family(self):
        snap = self._snapshot(("gemini-2.5-flash", 1.0))
        assert is_family_available(snap, FAMILY_3X) is False

    def test_empty_snapshot(self):
        snap = QuotaSnapshot(fetched_at=time.time())
        assert is_family_available(snap, FAMILY_3X) is False

    def test_mixed_families(self):
        snap = self._snapshot(
            ("gemini-3-flash-preview", 0.003),  # 3x exhausted
            ("gemini-2.5-pro", 1.0),  # 2.5 available
        )
        assert is_family_available(snap, FAMILY_3X) is False
        assert is_family_available(snap, FAMILY_25) is True

    def test_one_empty_window_blocks_the_family(self):
        snap = self._snapshot(("gemini-weekly", 0.003), ("gemini-5h", 0.8))
        assert is_family_available(snap, FAMILY_3X) is False


HELP = "Commands:\n  usage    Show account quota usage\n"


def _done(stdout="", returncode=0):
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr="")


def _usage_output(*groups):
    return json.dumps({"command": {"data": {"groups": [{"buckets": list(g)} for g in groups]}}})


def _fetch(*results):
    with (
        patch("aido.quota_api._find_agy", return_value="/opt/agy"),
        patch("aido.quota_api.subprocess.run", side_effect=list(results)) as run,
    ):
        return fetch_quota(), run


class TestFetchQuota:
    """fetch_quota reads ``agy usage --json``."""

    def test_reads_only_gemini_windows(self):
        output = _usage_output(
            [
                {"id": "gemini-weekly", "remaining_fraction": 0.9, "reset_time": "2026-01-02"},
                {"id": "gemini-5h", "remaining_fraction": 0.5},
                {"id": "gemini-unmetered"},
            ],
            [{"id": "3p-weekly", "remaining_fraction": 0.0}],
        )

        snap, run = _fetch(_done(HELP), _done(output))

        assert snap.error is None
        assert [(b.model_id, b.remaining_fraction) for b in snap.buckets] == [
            ("gemini-weekly", 0.9),
            ("gemini-5h", 0.5),
        ]
        assert run.call_args_list[1].args[0] == ["/opt/agy", "usage", "--json"]
        assert is_family_available(snap, FAMILY_3X) is True

    def test_api_keys_are_not_passed_to_agy(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "fixture")
        monkeypatch.setenv("GOOGLE_API_KEY", "fixture")

        _, run = _fetch(_done(HELP), _done(_usage_output([])))

        for call in run.call_args_list:
            assert not {"GEMINI_API_KEY", "GOOGLE_API_KEY"} & set(call.kwargs["env"])

    def test_without_agy_nothing_runs(self):
        with patch("aido.quota_api.subprocess.run") as run:
            snap = fetch_quota()

        run.assert_not_called()
        assert "not on PATH" in snap.error
        assert snap.buckets == []

    def test_old_agy_is_never_asked_for_usage(self):
        snap, run = _fetch(_done("Commands:\n  models   List models\n"))

        assert run.call_count == 1
        assert "no usage command" in snap.error

    @pytest.mark.parametrize(
        ("result", "message"),
        [
            (_done(returncode=1), "exited 1"),
            (_done("not json"), "not readable"),
            (_done("{}"), "not readable"),
            (_done("[]"), "not readable"),
            (_done(_usage_output([])), "no Gemini quota"),
            (subprocess.TimeoutExpired("agy", 1), "timed out"),
            (OSError("exec failed"), "not readable"),
        ],
    )
    def test_failures_return_an_error_snapshot(self, result, message):
        snap, _ = _fetch(_done(HELP), result)

        assert message in snap.error
        assert snap.buckets == []
