"""Tests for `aido doctor` + the research preflight citation-deps gate.

Covers the dependency-health detection, the report/exit-code behavior, the
opt-in --fix install path, and the preflight FATAL gate that prevents a research
run from silently no-op'ing citation validation.
"""

from __future__ import annotations

import argparse

import pytest

from aido import cmd_doctor
from aido.cmd_doctor import (
    FeatureDeps,
    citation_deps_missing,
    feature_missing,
    missing_modules,
)

_PRESENT = "os"  # always importable
_ABSENT = "aido_no_such_module_xyz"  # never importable


class TestMissingModules:
    def test_all_present(self):
        assert missing_modules((_PRESENT, "sys")) == []

    def test_some_missing(self):
        assert missing_modules((_PRESENT, _ABSENT)) == [_ABSENT]

    def test_feature_missing_present(self):
        assert feature_missing(FeatureDeps("x", (_PRESENT,), None, "fix")) == []

    def test_feature_missing_absent(self):
        assert feature_missing(FeatureDeps("x", (_ABSENT,), "extra", "fix")) == [_ABSENT]


class TestCitationFeatureRegistry:
    def test_citation_is_a_main_dependency_not_an_extra(self):
        # TASK-0 promoted these to main deps; the doctor must treat them as
        # required, not optional.
        assert cmd_doctor.CITATION_FEATURE.extra is None
        assert "arxiv" in cmd_doctor.CITATION_FEATURE.modules

    def test_citation_deps_present_in_this_env(self):
        # They are installed (promoted to main); guards against regression of
        # the install/promotion.
        assert citation_deps_missing() == []


def _args(fix: bool = False) -> argparse.Namespace:
    return argparse.Namespace(fix=fix)


class TestCmdDoctor:
    def test_all_present_does_not_raise(self, monkeypatch):
        monkeypatch.setattr(
            cmd_doctor, "FEATURE_DEPS", (FeatureDeps("ok", (_PRESENT, "sys"), None, "fix"),)
        )
        cmd_doctor.cmd_doctor(_args(fix=False))  # no SystemExit

    def test_required_missing_without_fix_exits_nonzero(self, monkeypatch):
        # A required (extra=None) group missing == broken install → exit 1.
        monkeypatch.setattr(
            cmd_doctor,
            "FEATURE_DEPS",
            (FeatureDeps("citation", (_ABSENT,), None, "pip install -e ."),),
        )
        with pytest.raises(SystemExit):
            cmd_doctor.cmd_doctor(_args(fix=False))

    def test_optional_only_missing_does_not_exit(self, monkeypatch):
        # Optional extras missing is the normal state for someone who doesn't use
        # that feature — report a warning but exit 0 (no spurious health failure).
        monkeypatch.setattr(
            cmd_doctor,
            "FEATURE_DEPS",
            (FeatureDeps("video", (_ABSENT,), "video", "pip install -e '.[video]'"),),
        )
        cmd_doctor.cmd_doctor(_args(fix=False))  # must NOT raise

    def test_fix_attempts_install_then_rechecks(self, monkeypatch):
        feat = FeatureDeps("video", (_ABSENT,), "video", "pip install -e '.[video]'")
        monkeypatch.setattr(cmd_doctor, "FEATURE_DEPS", (feat,))
        seen = {}

        def fake_install(f):
            seen["feat"] = f
            return True  # pip "succeeded" but the module is still absent → re-check fails

        monkeypatch.setattr(cmd_doctor, "_install_feature", fake_install)
        with pytest.raises(SystemExit):
            cmd_doctor.cmd_doctor(_args(fix=True))
        assert seen["feat"] is feat  # --fix actually invoked the installer

    def test_install_feature_builds_pip_command_with_extra(self, monkeypatch):
        captured = {}

        class _R:
            returncode = 0
            stdout = ""
            stderr = ""

        def fake_run(cmd, **kwargs):
            captured["cmd"] = cmd
            return _R()

        monkeypatch.setattr(cmd_doctor.subprocess, "run", fake_run)
        feat = FeatureDeps("video", (_ABSENT,), "video", "pip install -e '.[video]'")
        assert cmd_doctor._install_feature(feat) is True
        assert ".[video]" in captured["cmd"]
        assert "pip" in captured["cmd"] and "install" in captured["cmd"]

    def test_install_feature_main_dep_target_is_dot(self, monkeypatch):
        captured = {}

        class _R:
            returncode = 0
            stdout = ""
            stderr = ""

        def fake_run(cmd, **kwargs):
            captured["cmd"] = cmd
            return _R()

        monkeypatch.setattr(cmd_doctor.subprocess, "run", fake_run)
        feat = FeatureDeps("citation", (_ABSENT,), None, "pip install -e .")
        cmd_doctor._install_feature(feat)
        assert "." in captured["cmd"]
        assert not any(".[" in part for part in captured["cmd"])


class TestPreflightCitationGate:
    """_check_citation_deps fails the run loud when citation_validation is on but
    deps are missing — before burning a full research run."""

    def _state(self, **cv):
        return {"research_config": {"citation_validation": cv}}

    def test_disabled_does_not_raise(self):
        from aido.graphs_research import _check_citation_deps

        _check_citation_deps(self._state(enabled=False))

    def test_skip_dep_check_does_not_raise(self, monkeypatch):
        from aido import graphs_research

        monkeypatch.setattr("aido.cmd_doctor.citation_deps_missing", lambda: ["arxiv"])
        graphs_research._check_citation_deps(self._state(enabled=True, skip_dep_check=True))

    def test_enabled_deps_present_does_not_raise(self, monkeypatch):
        from aido import graphs_research

        monkeypatch.setattr("aido.cmd_doctor.citation_deps_missing", list)
        graphs_research._check_citation_deps(self._state(enabled=True))

    def test_enabled_deps_missing_raises_fatal_with_doctor_hint(self, monkeypatch):
        from aido import graphs_research

        monkeypatch.setattr("aido.cmd_doctor.citation_deps_missing", lambda: ["arxiv", "habanero"])
        with pytest.raises(SystemExit, match="aido doctor --fix"):
            graphs_research._check_citation_deps(self._state(enabled=True))
