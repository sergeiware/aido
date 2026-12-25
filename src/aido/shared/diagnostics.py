"""Structured error parser for cargo, clippy, and test JSON output.

Parses --message-format=json output into structured [{file, line, col, message, severity}]
tuples. Never injects raw build logs into prompts (SWE-agent ACI finding).
"""

from __future__ import annotations

import json
import re


def parse_cargo_diagnostics(output: str) -> list[dict]:
    """Parse cargo --message-format=json output into structured errors.

    Each line of cargo JSON output is a separate JSON object. We extract
    compiler-emitted diagnostics with file/line/message information.

    Returns list of dicts with keys: file, line, col, message, severity, code.
    """
    errors: list[dict] = []
    for line in output.strip().splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            continue

        # cargo emits different message types — we want "compiler-message"
        if obj.get("reason") != "compiler-message":
            continue

        msg = obj.get("message", {})
        if not msg:
            continue

        level = msg.get("level", "")
        if level not in ("error", "warning"):
            continue

        # Extract primary span (file/line info)
        spans = msg.get("spans", [])
        primary = next((s for s in spans if s.get("is_primary")), None)
        if not primary:
            # Use first span as fallback
            primary = spans[0] if spans else {}

        error_entry = {
            "file": primary.get("file_name", ""),
            "line": primary.get("line_start", 0),
            "col": primary.get("column_start", 0),
            "message": msg.get("message", ""),
            "severity": level,
            "code": msg.get("code", {}).get("code", "") if msg.get("code") else "",
        }
        errors.append(error_entry)

    return errors


def parse_clippy_diagnostics(output: str) -> list[dict]:
    """Parse clippy JSON output. Same format as cargo diagnostics."""
    return parse_cargo_diagnostics(output)


def parse_test_output(output: str) -> dict:
    """Parse cargo test output into structured results.

    Returns dict with: passed, failed, ignored, total, failures (list of test names).
    """
    result = {
        "passed": 0,
        "failed": 0,
        "ignored": 0,
        "total": 0,
        "failures": [],
    }

    # Look for the summary line: "test result: ok. N passed; N failed; N ignored"
    summary_match = re.search(
        r"test result: (\w+)\. (\d+) passed; (\d+) failed; (\d+) ignored",
        output,
    )
    if summary_match:
        result["passed"] = int(summary_match.group(2))
        result["failed"] = int(summary_match.group(3))
        result["ignored"] = int(summary_match.group(4))
        result["total"] = result["passed"] + result["failed"] + result["ignored"]

    # Extract failed test names
    for match in re.finditer(r"---- (\S+) stdout ----", output):
        result["failures"].append(match.group(1))

    # Also catch "FAILED" lines
    for match in re.finditer(r"test (\S+) \.\.\. FAILED", output):
        name = match.group(1)
        if name not in result["failures"]:
            result["failures"].append(name)

    return result


def format_errors_for_prompt(
    errors: list[dict],
    max_errors: int = 10,
    max_chars: int = 2000,
) -> str:
    """Format parsed errors as a concise prompt section.

    Never raw logs. Structured file:line:message format.
    Capped at max_errors and max_chars to prevent context bloat.
    """
    if not errors:
        return "No errors."

    lines: list[str] = []
    for err in errors[:max_errors]:
        loc = f"{err.get('file', '?')}:{err.get('line', '?')}"
        sev = err.get("severity", "error")
        msg = err.get("message", "unknown error")
        code = err.get("code", "")
        code_str = f" [{code}]" if code else ""
        lines.append(f"  {sev}: {loc}: {msg}{code_str}")

    if len(errors) > max_errors:
        lines.append(f"  ... and {len(errors) - max_errors} more errors")

    result = "\n".join(lines)
    if len(result) > max_chars:
        result = result[:max_chars] + "\n  ... (truncated)"
    return result
