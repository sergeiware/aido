"""Tests for scripts/audit_deps.py — the OSV dependency-audit tool.

Pure functions (parse/classify/allowlist/decide) are tested directly; the OSV
network calls (_post_json/_get_json) are mocked at the boundary.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest import mock

# scripts/ is not a package — load the module by path.
_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "audit_deps.py"
_spec = importlib.util.spec_from_file_location("audit_deps", _SCRIPT)
audit_deps = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit_deps)


class TestParseLock:
    def test_extracts_name_version_pairs(self):
        lock = (
            '[[package]]\nname = "cryptography"\nversion = "49.0.0"\n'
            'source = { registry = "x" }\n\n'
            '[[package]]\nname = "sample-pkg"\nversion = "2.11.0"\n'
        )
        assert audit_deps.parse_lock(lock) == [
            ("cryptography", "49.0.0"),
            ("sample-pkg", "2.11.0"),
        ]

    def test_empty_lock_yields_no_pairs(self):
        assert audit_deps.parse_lock("") == []


class TestLoadAllowlist:
    def test_parses_ids_ignoring_comments_and_blanks(self):
        text = (
            "# header comment\n"
            "\n"
            "GHSA-rrmf-rvhw-rf47\n"
            "   CVE-2026-9999   # inline justification\n"
            "\n"
            "# trailing comment\n"
        )
        assert audit_deps.load_allowlist(text) == {"GHSA-rrmf-rvhw-rf47", "CVE-2026-9999"}

    def test_empty_text_is_empty_set(self):
        assert audit_deps.load_allowlist("") == set()


class TestClassifySeverity:
    def test_database_specific_high(self):
        assert audit_deps.classify_severity({"database_specific": {"severity": "HIGH"}}) == "HIGH"

    def test_critical(self):
        assert (
            audit_deps.classify_severity({"database_specific": {"severity": "critical"}})
            == "CRITICAL"
        )

    def test_medium_maps_to_moderate(self):
        assert (
            audit_deps.classify_severity({"database_specific": {"severity": "MEDIUM"}})
            == "MODERATE"
        )

    def test_missing_severity_returns_unknown(self):
        assert audit_deps.classify_severity({}) == "UNKNOWN"
        assert audit_deps.classify_severity({"severity": [{"type": "CVSS_V3"}]}) == "UNKNOWN"
        assert (
            audit_deps.classify_severity(
                {"severity": [{"type": "CVSS_V3", "score": "not-a-vector"}]}
            )
            == "UNKNOWN"
        )

    def test_cvss31_pysec_click_high_is_classified_high(self):
        # Measured PYSEC-2026-2132 (click<=8.3.2): CVSS 3.1 base score 7.2 => HIGH.
        vuln = {
            "id": "PYSEC-2026-2132",
            "severity": [
                {
                    "type": "CVSS_V3",
                    "score": "CVSS:3.1/AV:L/AC:H/PR:H/UI:R/S:C/C:H/I:H/A:H",
                }
            ],
        }
        assert audit_deps._cvss_v3_base_score(vuln["severity"][0]["score"]) == 7.2
        assert audit_deps.classify_severity(vuln) == "HIGH"
        code, report = audit_deps.decide(
            [
                {
                    "package": "click",
                    "version": "8.2.1",
                    "id": "PYSEC-2026-2132",
                    "severity": audit_deps.classify_severity(vuln),
                }
            ],
            set(),
        )
        assert code == 1
        assert "PYSEC-2026-2132" in report

    def test_cvss31_buckets_critical_moderate_low(self):
        # 9.8 CRITICAL
        assert (
            audit_deps.classify_severity(
                {
                    "severity": [
                        {
                            "type": "CVSS_V3",
                            "score": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H",
                        }
                    ]
                }
            )
            == "CRITICAL"
        )
        # 5.3 MODERATE
        assert (
            audit_deps.classify_severity(
                {
                    "severity": [
                        {
                            "type": "CVSS_V3",
                            "score": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:L/I:N/A:N",
                        }
                    ]
                }
            )
            == "MODERATE"
        )
        # 3.7 LOW
        assert (
            audit_deps.classify_severity(
                {
                    "severity": [
                        {
                            "type": "CVSS_V3",
                            "score": "CVSS:3.1/AV:N/AC:H/PR:N/UI:N/S:U/C:L/I:N/A:N",
                        }
                    ]
                }
            )
            == "LOW"
        )

    def test_cvss2_vector_and_highest_entry_wins(self):
        vuln = {
            "severity": [
                {
                    "type": "CVSS_V3",
                    "score": "CVSS:3.0/AV:N/AC:H/PR:N/UI:N/S:U/C:L/I:N/A:N",
                },
                {
                    "type": "CVSS_V2",
                    "score": "AV:N/AC:L/Au:N/C:P/I:P/A:P",
                },
            ]
        }
        assert audit_deps.classify_severity(vuln) == "HIGH"


class TestDecide:
    def _f(self, sev, pkg="pkg", ver="1.0", vid="GHSA-x"):
        return {"package": pkg, "version": ver, "id": vid, "severity": sev}

    def test_no_findings_pass(self):
        code, report = audit_deps.decide([], set())
        assert code == 0
        assert "no known vulnerabilities" in report.lower()

    def test_high_not_allowlisted_fails(self):
        code, report = audit_deps.decide([self._f("HIGH")], set())
        assert code == 1
        assert "FAIL" in report

    def test_critical_fails(self):
        code, _ = audit_deps.decide([self._f("CRITICAL")], set())
        assert code == 1

    def test_high_allowlisted_is_waived(self):
        code, report = audit_deps.decide([self._f("HIGH", vid="GHSA-waived")], {"GHSA-waived"})
        assert code == 0
        assert "waived" in report.lower()

    def test_moderate_warns_but_passes(self):
        code, report = audit_deps.decide([self._f("MODERATE")], set())
        assert code == 0
        assert "warn only" in report.lower()

    def test_low_and_unknown_pass(self):
        code, _ = audit_deps.decide([self._f("LOW"), self._f("UNKNOWN")], set())
        assert code == 0

    def test_fail_on_moderate_escalates(self):
        code, _ = audit_deps.decide([self._f("MODERATE")], set(), fail_on="MODERATE")
        assert code == 1

    def test_mixed_blocking_wins(self):
        findings = [self._f("LOW", vid="a"), self._f("HIGH", vid="b"), self._f("MODERATE", vid="c")]
        code, _ = audit_deps.decide(findings, set())
        assert code == 1


class TestCollectFindings:
    def test_maps_batch_results_to_classified_findings(self):
        pkgs = [("sample-pkg", "2.11.0"), ("safe-pkg", "1.0")]
        batch = {"results": [{"vulns": [{"id": "GHSA-sample"}]}, {}]}
        detail = {"database_specific": {"severity": "LOW"}}
        with (
            mock.patch.object(audit_deps, "_post_json", return_value=batch),
            mock.patch.object(audit_deps, "_get_json", return_value=detail),
        ):
            findings = audit_deps.collect_findings(pkgs)
        assert findings == [
            {"package": "sample-pkg", "version": "2.11.0", "id": "GHSA-sample", "severity": "LOW"}
        ]

    def test_detail_fetch_error_degrades_to_unknown(self):
        pkgs = [("x", "1.0")]
        batch = {"results": [{"vulns": [{"id": "CVE-1"}]}]}
        with (
            mock.patch.object(audit_deps, "_post_json", return_value=batch),
            mock.patch.object(audit_deps, "_get_json", side_effect=RuntimeError("boom")),
        ):
            findings = audit_deps.collect_findings(pkgs)
        assert findings[0]["severity"] == "UNKNOWN"


class TestMainIntegration:
    def test_main_passes_when_only_allowlisted(self, tmp_path):
        lock = tmp_path / "uv.lock"
        lock.write_text('name = "sample-pkg"\nversion = "2.11.0"\n')
        allow = tmp_path / "allow.txt"
        allow.write_text("GHSA-rrmf-rvhw-rf47\n")
        batch = {"results": [{"vulns": [{"id": "GHSA-rrmf-rvhw-rf47"}]}]}
        detail = {"database_specific": {"severity": "LOW"}}
        with (
            mock.patch.object(audit_deps, "_post_json", return_value=batch),
            mock.patch.object(audit_deps, "_get_json", return_value=detail),
        ):
            code = audit_deps.main(["--lock", str(lock), "--allowlist", str(allow)])
        assert code == 0

    def test_main_fails_on_unwaived_high(self, tmp_path):
        lock = tmp_path / "uv.lock"
        lock.write_text('name = "evil"\nversion = "1.0"\n')
        allow = tmp_path / "allow.txt"
        allow.write_text("")
        batch = {"results": [{"vulns": [{"id": "GHSA-bad"}]}]}
        detail = {"database_specific": {"severity": "HIGH"}}
        with (
            mock.patch.object(audit_deps, "_post_json", return_value=batch),
            mock.patch.object(audit_deps, "_get_json", return_value=detail),
        ):
            code = audit_deps.main(["--lock", str(lock), "--allowlist", str(allow)])
        assert code == 1
