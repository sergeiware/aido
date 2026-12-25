"""Strict, narrow projection of durable audit state into a single audit document."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


class LedgerError(ValueError):
    """The human-facing projection cannot safely be updated."""


_REGION = re.compile(
    r"(<!-- doc:region name=\"run_ledger\" kind=\"replaceable\" -->\n)(.*?)(<!-- /doc:region name=\"run_ledger\" -->)",
    re.DOTALL,
)


def validate_run_ledger(path: str | Path) -> None:
    """Require exactly one machine-owned Run Ledger region before execution."""
    raw = Path(path).read_text(encoding="utf-8")
    if len(_REGION.findall(raw)) != 1:
        raise LedgerError("audit document requires exactly one machine-owned run_ledger region")


def project_run_ledger(path: str | Path, payload: dict[str, Any], *, revision: int) -> None:
    """Update only the marked machine-owned Run Ledger region atomically."""
    document = Path(path)
    raw = document.read_text(encoding="utf-8")
    serialized = json.dumps(
        {
            "revision": revision,
            "cursor": payload.get("terminal_outcome"),
            "rounds": len(payload.get("rounds", [])),
        },
        sort_keys=True,
    )
    replacement = rf"\1{serialized}\n\3"
    updated, count = _REGION.subn(replacement, raw)
    if count != 1:
        raise LedgerError("audit document requires exactly one machine-owned run_ledger region")
    temporary = document.with_suffix(document.suffix + ".tmp")
    temporary.write_text(updated, encoding="utf-8")
    temporary.replace(document)


def validate_single_audit_path(expected: str | Path, actual: str | Path) -> None:
    if Path(expected).resolve() != Path(actual).resolve():
        raise LedgerError("auditor attempted a second audit-document path")
