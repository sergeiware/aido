#!/usr/bin/env python3
"""OSV.dev dependency-vulnerability audit for aido's uv.lock.

Why this exists (not pip-audit): pip-audit resolves/installs to scan, and aido's
uv.lock carries platform-gated pins (pyobjc/pywin32) that abort its installer path
on Linux, so it silently under-reports (found 10 of 12 on 2026-07-08). This script
reads uv.lock directly and queries the OSV.dev API — the same advisory DB GitHub
Dependabot uses — with no install step.

Policy: fail on non-allowlisted HIGH/CRITICAL; warn (non-fatal) on
MODERATE/LOW/UNKNOWN. Acknowledged/unfixable advisories are waived via
scripts/audit_allowlist.txt.

Stdlib only — runs with bare `python` (no aido import), so CI stays lightweight.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import urllib.request
from pathlib import Path

OSV_BATCH_URL = "https://api.osv.dev/v1/querybatch"
OSV_VULN_URL = "https://api.osv.dev/v1/vulns/{id}"

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCK_PATH = REPO_ROOT / "uv.lock"
ALLOWLIST_PATH = REPO_ROOT / "scripts" / "audit_allowlist.txt"

# Highest → lowest. UNKNOWN sorts below LOW so it never trips a HIGH gate.
_SEVERITY_ORDER = ["CRITICAL", "HIGH", "MODERATE", "LOW", "UNKNOWN"]
_SEVERITY_RANK = {name: i for i, name in enumerate(_SEVERITY_ORDER)}


def parse_lock(lock_text: str) -> list[tuple[str, str]]:
    """Extract (name, version) for every locked package from uv.lock TOML text."""
    return re.findall(r'name = "([^"]+)"\nversion = "([^"]+)"', lock_text)


def load_allowlist(text: str) -> set[str]:
    """Parse advisory IDs from an allowlist file (one per line; # comments, blanks ignored)."""
    ids: set[str] = set()
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            ids.add(line)
    return ids


_CVSS3_AV = {"N": 0.85, "A": 0.62, "L": 0.55, "P": 0.20}
_CVSS3_AC = {"L": 0.77, "H": 0.44}
_CVSS3_PR_U = {"N": 0.85, "L": 0.62, "H": 0.27}
_CVSS3_PR_C = {"N": 0.85, "L": 0.68, "H": 0.50}
_CVSS3_UI = {"N": 0.85, "R": 0.62}
_CVSS3_CIA = {"N": 0.0, "L": 0.22, "H": 0.56}

_CVSS2_AV = {"L": 0.395, "A": 0.646, "N": 1.0}
_CVSS2_AC = {"H": 0.35, "M": 0.61, "L": 0.71}
_CVSS2_AU = {"M": 0.45, "S": 0.56, "N": 0.704}
_CVSS2_CIA = {"N": 0.0, "P": 0.275, "C": 0.660}


def _cvss3_roundup(value: float) -> float:
    """FIRST CVSS v3.1 Roundup function (avoids binary-float step artifacts)."""
    int_input = round(value * 100000)
    if (int_input % 10000) == 0:
        return int_input / 100000.0
    return (math.floor(int_input / 10000) + 1) / 10.0


def _cvss_v3_base_score(vector: str) -> float | None:
    """Compute FIRST CVSS v3.0/v3.1 base score from a vector string, or None."""
    if not vector.startswith(("CVSS:3.1/", "CVSS:3.0/")):
        return None
    metrics: dict[str, str] = {}
    for part in vector.split("/")[1:]:
        if ":" not in part:
            return None
        key, val = part.split(":", 1)
        metrics[key] = val
    try:
        scope = metrics["S"]
        if scope not in ("U", "C"):
            return None
        av = _CVSS3_AV[metrics["AV"]]
        ac = _CVSS3_AC[metrics["AC"]]
        pr = (_CVSS3_PR_C if scope == "C" else _CVSS3_PR_U)[metrics["PR"]]
        ui = _CVSS3_UI[metrics["UI"]]
        conf = _CVSS3_CIA[metrics["C"]]
        integ = _CVSS3_CIA[metrics["I"]]
        avail = _CVSS3_CIA[metrics["A"]]
    except KeyError:
        return None

    iss = 1.0 - ((1.0 - conf) * (1.0 - integ) * (1.0 - avail))
    if scope == "U":
        impact = 6.42 * iss
    else:
        impact = 7.52 * (iss - 0.029) - 3.25 * ((iss - 0.02) ** 15)
    if impact <= 0:
        return 0.0
    exploitability = 8.22 * av * ac * pr * ui
    if scope == "U":
        raw = min(impact + exploitability, 10.0)
    else:
        raw = min(1.08 * (impact + exploitability), 10.0)
    return _cvss3_roundup(raw)


def _cvss_v2_base_score(vector: str) -> float | None:
    """Compute FIRST CVSS v2.0 base score from a vector string, or None."""
    trimmed = vector.strip()
    if trimmed.startswith("(") and trimmed.endswith(")"):
        trimmed = trimmed[1:-1]
    if trimmed.startswith("AV2:"):
        return None
    metrics: dict[str, str] = {}
    for part in trimmed.split("/"):
        if ":" not in part:
            return None
        key, val = part.split(":", 1)
        metrics[key] = val
    try:
        av = _CVSS2_AV[metrics["AV"]]
        ac = _CVSS2_AC[metrics["AC"]]
        au = _CVSS2_AU[metrics["Au"]]
        conf = _CVSS2_CIA[metrics["C"]]
        integ = _CVSS2_CIA[metrics["I"]]
        avail = _CVSS2_CIA[metrics["A"]]
    except KeyError:
        return None

    impact = 10.41 * (1.0 - (1.0 - conf) * (1.0 - integ) * (1.0 - avail))
    exploitability = 20.0 * av * ac * au
    f_impact = 0.0 if impact == 0.0 else 1.176
    raw = ((0.6 * impact) + (0.4 * exploitability) - 1.5) * f_impact
    return round(max(0.0, min(raw, 10.0)), 1)


def _bucket_cvss3_score(score: float) -> str:
    """Map a CVSS v3/v4 numeric score (0.0-10.0) to our severity bucket."""
    if score >= 9.0:
        return "CRITICAL"
    if score >= 7.0:
        return "HIGH"
    if score >= 4.0:
        return "MODERATE"
    if score >= 0.0:
        return "LOW"
    return "UNKNOWN"


def _bucket_cvss2_score(score: float) -> str:
    """Map a CVSS v2 numeric score (0.0-10.0) to our severity bucket."""
    if score >= 7.0:
        return "HIGH"
    if score >= 4.0:
        return "MODERATE"
    if score >= 0.0:
        return "LOW"
    return "UNKNOWN"


def _classify_cvss_entry(entry: object) -> str:
    """Classify one OSV `severity[]` element, returning UNKNOWN if unparseable."""
    if not isinstance(entry, dict):
        return "UNKNOWN"
    raw_score = entry.get("score")
    if not isinstance(raw_score, str) or not raw_score.strip():
        return "UNKNOWN"
    score_str = raw_score.strip()
    sev_type = str(entry.get("type") or "").strip().upper()

    if score_str.startswith(("CVSS:3.1/", "CVSS:3.0/")):
        v3 = _cvss_v3_base_score(score_str)
        return _bucket_cvss3_score(v3) if v3 is not None else "UNKNOWN"
    if sev_type == "CVSS_V2" or (score_str.startswith(("AV:", "(AV:")) and "/Au:" in score_str):
        v2 = _cvss_v2_base_score(score_str)
        return _bucket_cvss2_score(v2) if v2 is not None else "UNKNOWN"
    try:
        numeric = float(score_str)
    except ValueError:
        return "UNKNOWN"
    if 0.0 <= numeric <= 10.0:
        return (
            _bucket_cvss2_score(numeric) if sev_type == "CVSS_V2" else _bucket_cvss3_score(numeric)
        )
    return "UNKNOWN"


def classify_severity(vuln: dict) -> str:
    """Map an OSV vuln record to CRITICAL/HIGH/MODERATE/LOW/UNKNOWN.

    Reads GHSA's `database_specific.severity` text when present and falls back
    to computing the base score from standard OSV `severity[]` CVSS vectors
    (e.g. PYSEC records carrying CVSS v3.0/v3.1/v2.0 vectors without
    `database_specific.severity`). When multiple CVSS entries are present, the
    highest severity wins.
    """
    raw = (vuln.get("database_specific") or {}).get("severity")
    if raw:
        sev = str(raw).strip().upper()
        if sev in ("MEDIUM", "MODERATE"):
            return "MODERATE"
        if sev in _SEVERITY_RANK:
            return sev

    entries = vuln.get("severity")
    if isinstance(entries, list):
        best = "UNKNOWN"
        for entry in entries:
            candidate = _classify_cvss_entry(entry)
            if _SEVERITY_RANK[candidate] < _SEVERITY_RANK[best]:
                best = candidate
        if best != "UNKNOWN":
            return best
    return "UNKNOWN"


def decide(findings: list[dict], allowlist: set[str], fail_on: str = "HIGH") -> tuple[int, str]:
    """Return (exit_code, report). Fails (1) on any non-allowlisted finding whose
    severity is >= fail_on; everything else is reported but non-fatal."""
    threshold = _SEVERITY_RANK[fail_on]
    blocking: list[dict] = []
    waived: list[dict] = []
    warned: list[dict] = []

    for f in findings:
        rank = _SEVERITY_RANK.get(f.get("severity", "UNKNOWN"), _SEVERITY_RANK["UNKNOWN"])
        is_blocking_sev = rank <= threshold or bool(f.get("detail_missing"))
        if f.get("id") in allowlist:
            waived.append(f)
        elif is_blocking_sev:
            blocking.append(f)
        else:
            warned.append(f)

    lines: list[str] = []
    if not findings:
        lines.append("OSV audit: no known vulnerabilities across the full lock.")
        return 0, "\n".join(lines)

    def _fmt(f: dict) -> str:
        return f"  {f['severity']:<8} {f['package']}=={f['version']}  {f['id']}"

    if blocking:
        lines.append(f"OSV audit: {len(blocking)} blocking vulnerability(ies) (>= {fail_on}):")
        lines += [_fmt(f) for f in blocking]
    if warned:
        lines.append(f"OSV audit: {len(warned)} below-threshold finding(s) (warn only):")
        lines += [_fmt(f) for f in warned]
    if waived:
        lines.append(f"OSV audit: {len(waived)} allowlisted finding(s) (waived):")
        lines += [_fmt(f) for f in waived]

    exit_code = 1 if blocking else 0
    if exit_code == 0:
        lines.append("OSV audit: PASS (no blocking vulnerabilities).")
    else:
        lines.append("OSV audit: FAIL — resolve or allowlist the blocking findings above.")
    return exit_code, "\n".join(lines)


# --- network boundary (mocked in tests) ---------------------------------------


def _post_json(url: str, payload: dict, timeout: int = 30) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def _get_json(url: str, timeout: int = 20) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.load(resp)


def collect_findings(pkgs: list[tuple[str, str]]) -> list[dict]:
    """Query OSV for the locked packages and return classified findings."""
    queries = [{"package": {"name": n, "ecosystem": "PyPI"}, "version": v} for n, v in pkgs]
    res = _post_json(OSV_BATCH_URL, {"queries": queries})
    findings: list[dict] = []
    detail_cache: dict[str, dict] = {}
    failed_details: set[str] = set()
    for (name, version), result in zip(pkgs, res.get("results", []), strict=True):
        for vuln in result.get("vulns") or []:
            vid = vuln["id"]
            if vid not in detail_cache:
                try:
                    detail_cache[vid] = _get_json(OSV_VULN_URL.format(id=vid))
                except Exception:  # noqa: BLE001 — OSV detail fetch failure falls back to empty dict; severity becomes "UNKNOWN"
                    detail_cache[vid] = {}
                    failed_details.add(vid)
            entry = {
                "package": name,
                "version": version,
                "id": vid,
                "severity": classify_severity(detail_cache[vid]),
            }
            if vid in failed_details:
                entry["detail_missing"] = True
            findings.append(entry)
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OSV dependency-vulnerability audit for uv.lock")
    parser.add_argument("--lock", type=Path, default=LOCK_PATH, help="path to uv.lock")
    parser.add_argument(
        "--allowlist", type=Path, default=ALLOWLIST_PATH, help="path to advisory-ID allowlist"
    )
    parser.add_argument(
        "--fail-on",
        choices=_SEVERITY_ORDER,
        default="HIGH",
        help="minimum severity that fails the audit (default: HIGH)",
    )
    args = parser.parse_args(argv)

    pkgs = parse_lock(args.lock.read_text())
    if not pkgs:
        print(f"OSV audit: FAIL — parsed 0 packages from {args.lock}")
        return 1
    allowlist = load_allowlist(args.allowlist.read_text()) if args.allowlist.exists() else set()
    findings = collect_findings(pkgs)
    exit_code, report = decide(findings, allowlist, fail_on=args.fail_on)
    print(f"OSV audit: scanned {len(pkgs)} locked packages.")
    print(report)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
