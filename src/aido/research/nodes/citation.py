"""Shared citation validation and resolution graph nodes (TASK-0 T-26/T-27).

citation_validation_node: runs the packaged validator, returns
  citation_report dict keyed by citation ref.

citation_resolution_node(model): reads citation_report from state, patches
  FAIL/NLI citations in output text, returns patched text.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any


class CitationValidationError(RuntimeError):
    """Citation validation could not RUN — an infrastructure failure (missing
    deps, subprocess crash, timeout, or missing script), distinct from validation
    findings. Raised so the run fails loudly instead of silently reporting
    "0 citations". The research preflight normally catches the
    missing-deps case earlier with an actionable message."""


# ---------------------------------------------------------------------------
# Verdict mapping from script output → canonical status
# ---------------------------------------------------------------------------

_VERDICT_MAP: dict[str, str] = {
    "PASS": "PASS",
    "WARN": "PASS",
    "EXISTENCE_ONLY": "PASS",
    "FAIL": "FAIL",
    "DEAD": "FAIL",
}

_NLI_CONTRADICTION = "CONTRADICTION"


def _map_verdict(verdict: str, nli_label: str) -> str:
    """Map raw script verdict + NLI label → canonical PASS | FAIL | NLI."""
    if nli_label == _NLI_CONTRADICTION:
        return "NLI"
    return _VERDICT_MAP.get(verdict, "FAIL")


# ---------------------------------------------------------------------------
# T-26: citation_validation_node
# ---------------------------------------------------------------------------


def citation_validation_node(
    text: str, no_llm: bool = False, timeout_s: int = 300
) -> dict[str, Any]:
    """Run citation validation against `text`.

    Args:
        text: Markdown document text to validate.
        no_llm: When True, disables the Haiku LLM fallback for no-snippet citations.
        timeout_s: Max seconds for the validation subprocess (TASK-0, default 300).

    Returns:
        citation_report: {
            "citations": [{"ref": str, "status": "PASS"|"FAIL"|"NLI", "note": str}],
            "error": str | None,   # set if the script itself failed
        }
    """
    report: dict[str, Any] = {"citations": [], "error": None}

    with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False, encoding="utf-8") as tmp:
        tmp.write(text)
        tmp_path = tmp.name

    out_dir = tempfile.mkdtemp()
    crash_msg: str | None = None
    try:
        cmd = [
            sys.executable,
            "-m",
            "aido.citation_validator.cli",
            "--path",
            tmp_path,
            "--out-dir",
            out_dir,
            "--run-id",
            "citation",
            "--checkpoint-every",
            "0",
        ]
        if no_llm:
            cmd.append("--no-llm")
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )

        json_reports = (
            [
                f
                for f in os.listdir(os.path.join(out_dir, "citation-validation"))
                if f.endswith(".json")
            ]
            if os.path.exists(os.path.join(out_dir, "citation-validation"))
            else []
        )

        if json_reports:
            json_path = os.path.join(out_dir, "citation-validation", json_reports[0])
            with open(json_path, encoding="utf-8") as f:
                raw = json.load(f)
            for doc in raw.get("docs", []):
                for c in doc.get("citations", []):
                    status = _map_verdict(
                        c.get("verdict", "FAIL"),
                        c.get("nli_label", ""),
                    )
                    notes = c.get("notes", [])
                    report["citations"].append(
                        {
                            "ref": c.get("id") or c.get("raw", ""),
                            "status": status,
                            "note": "; ".join(notes) if notes else "",
                        }
                    )
        elif result.returncode != 0:
            # The validator crashed without producing a report — an
            # infrastructure failure, NOT a "0 citations" result. Fail loud
            # instead of returning an empty report that reads as success.
            crash_msg = (result.stderr or result.stdout or "script error")[:1000]

    except subprocess.TimeoutExpired:
        crash_msg = f"citation validation timed out ({timeout_s}s)"
    except CitationValidationError:
        raise
    except Exception as exc:  # noqa: BLE001 — re-raised below as a loud failure
        crash_msg = f"citation validation subprocess error: {exc}"
    finally:
        os.unlink(tmp_path)
        shutil.rmtree(out_dir, ignore_errors=True)

    if crash_msg is not None:
        hint = ""
        if any(s in crash_msg for s in ("ModuleNotFoundError", "No module named", "ImportError")):
            hint = " — missing citation dependencies; run `aido doctor --fix`"
        raise CitationValidationError(
            f"citation validation could not run (infrastructure failure){hint}: {crash_msg}"
        )

    return report


# ---------------------------------------------------------------------------
# T-27: citation_resolution_node
# ---------------------------------------------------------------------------

_REF_PATTERN = re.compile(r"\[([^\]]+)\]\(https?://[^\)]+\)")


def citation_resolution_node(text: str, citation_report: dict[str, Any], model: str) -> str:
    """Patch FAIL/NLI citations in `text` using the citation_report.

    FAIL  → attempts no source fix; marks inline as [CITATION REMOVED]
    NLI   → flags inline as [CITATION UNCERTAIN: <note>]
    PASS  → untouched

    `model` is accepted for interface consistency; resolution is rule-based
    (no LLM call) to keep this node fast and deterministic.
    """
    if not citation_report or not citation_report.get("citations"):
        return text

    fail_refs: set[str] = set()
    nli_notes: dict[str, str] = {}

    for entry in citation_report["citations"]:
        ref = entry.get("ref", "")
        status = entry.get("status", "PASS")
        note = entry.get("note", "")
        if status == "FAIL":
            fail_refs.add(ref)
        elif status == "NLI":
            nli_notes[ref] = note or "claim may be misrepresented"

    if not fail_refs and not nli_notes:
        return text

    lines = text.splitlines()
    patched: list[str] = []

    for line in lines:
        patched_line = line
        for ref in list(fail_refs):
            if ref in patched_line:
                patched_line = re.sub(
                    re.escape(ref),
                    f"{ref} [CITATION REMOVED]",
                    patched_line,
                    count=1,
                )
        for ref, note in nli_notes.items():
            if ref in patched_line:
                patched_line = re.sub(
                    re.escape(ref),
                    f"{ref} [CITATION UNCERTAIN: {note}]",
                    patched_line,
                    count=1,
                )
        patched.append(patched_line)

    return "\n".join(patched)
