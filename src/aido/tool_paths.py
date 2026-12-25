"""Where the external CLI tools aido spawns actually live on this machine.

A stdlib-only leaf. It exists so the layer that *probes* for a tool and the
layer that *spawns* it can share one definition without either importing the
other: ``auth`` may not import ``aido.backends._adapters`` (only
``build_dispatcher`` may — pinned by
``tests/test_turn_adapter_contract.py::test_concrete_adapters_are_imported_only_by_build_dispatcher``),
and the adapter must not reach back into auth.

They had already drifted: ``auth._codex_subscription_available`` honoured
``AIDO_CX_PATH`` while ``codex_cli`` bound ``~/.claude/bin/cx`` at import, so
with the override set the probe reported Codex available and the spawn went to
a path that does not exist (audit F-04). A comment asked the two files to agree;
a shared import makes them agree.
"""

from __future__ import annotations

import os
from pathlib import Path


def cx_path() -> Path:
    """The ``cx`` entry point, honouring ``AIDO_CX_PATH``.

    Resolved per call rather than bound at import, so a test or a machine that
    installs ``cx`` elsewhere is not fighting module-load order.
    """
    override = os.environ.get("AIDO_CX_PATH", "").strip()
    return Path(override) if override else Path.home() / ".claude" / "bin" / "cx"
