"""Filesystem-as-bus research → synthesis executor for loop contracts.

Research artifacts can be large and are useful beyond one turn.  This phased
executor writes each phase's output to a caller-selected directory and places
only the resulting paths in the durable loop payload.  The synthesis callback
therefore receives a :class:`pathlib.Path`, not the research text itself.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

ResearchFn = Callable[[str], str]
SynthesisFn = Callable[[Path], str]


def make_research_synthesis_executor(
    *,
    artifact_dir: str | Path,
    research: ResearchFn,
    synthesize: SynthesisFn,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Build a two-phase executor that uses filesystem references as its bus.

    ``research`` receives the contract task and writes ``research.md`` through
    this node.  ``synthesize`` receives only that artifact's path and writes
    ``synthesis.md`` through the next phase.  Re-entering a completed executor
    is idempotent with respect to the payload: it preserves the artifact manifest
    and reports done without re-running either phase.
    """
    root = Path(artifact_dir)

    def _write(name: str, content: str) -> Path:
        root.mkdir(parents=True, exist_ok=True)
        path = root / name
        path.write_text(content, encoding="utf-8")
        return path

    def _executor(state: dict[str, Any]) -> dict[str, Any]:
        payload = state.get("payload", {}) or {}
        phase = payload.get("phase", "research")
        refs = dict(payload.get("artifact_refs", {}) or {})

        if phase == "research":
            research_path = _write("research.md", research(payload.get("task", "")))
            refs["research"] = str(research_path)
            return {"payload": {"phase": "synthesize", "artifact_refs": refs}}

        if phase == "synthesize":
            research_ref = refs.get("research")
            if not research_ref:
                raise ValueError("research phase must produce a research artifact reference")
            synthesis_path = _write("synthesis.md", synthesize(Path(research_ref)))
            refs["synthesis"] = str(synthesis_path)
            return {"done": True, "payload": {"phase": "complete", "artifact_refs": refs}}

        if phase == "complete":
            return {"done": True, "payload": {"phase": phase, "artifact_refs": refs}}
        raise ValueError(f"unknown research-contract phase: {phase!r}")

    return _executor
