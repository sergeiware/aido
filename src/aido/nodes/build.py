"""Build graph nodes."""

from __future__ import annotations

import os

import aido.cli_backends as _backends
from aido.nodes.common import _project_root, _run_shell
from aido.state import BuildState


def build_rust_node(state: BuildState) -> dict:
    """Build Rust core crate."""
    p = _backends.get_active_progress()
    if p:
        p.progress("build", "rust", detail="cargo build")
    root = _project_root()
    output = _run_shell("cargo build --workspace 2>&1", cwd=root, timeout=300)
    return {"rust_result": output}


def build_wasm_node(state: BuildState) -> dict:
    """Build WASM target from Rust core."""
    p = _backends.get_active_progress()
    if p:
        p.progress("build", "wasm", detail="wasm-pack build")
    root = _project_root()
    output = _run_shell(
        "wasm-pack build --target web 2>&1",
        cwd=root,
        timeout=300,
    )
    return {"wasm_result": output}


def build_web_node(state: BuildState) -> dict:
    """Build React + Babylon.js frontend."""
    p = _backends.get_active_progress()
    if p:
        p.progress("build", "web", detail="npm run build")
    root = _project_root()
    web_dir = os.path.join(root, "web")
    if not os.path.isdir(web_dir):
        return {"web_result": "(web/ directory not found — skipping)"}
    output = _run_shell("npm run build 2>&1", cwd=web_dir, timeout=120)
    return {"web_result": output}


def build_python_node(state: BuildState) -> dict:
    """Build Python bindings via maturin."""
    p = _backends.get_active_progress()
    if p:
        p.progress("build", "python", detail="maturin develop")
    root = _project_root()
    output = _run_shell(
        "maturin develop 2>&1",
        cwd=root,
        timeout=300,
    )
    return {"python_result": output}


def build_report_node(state: BuildState) -> dict:
    """Summarize build results."""
    p = _backends.get_active_progress()
    if p:
        p.progress("build", "report", detail="summarizing results")
    sections = []
    for key, label in [
        ("rust_result", "Rust Core"),
        ("wasm_result", "WASM"),
        ("web_result", "Web Frontend"),
        ("python_result", "Python Bindings"),
    ]:
        result = state.get(key, "")
        if not result or "(not found" in result:
            status = "SKIPPED"
        elif "EXIT CODE" in result or "ERROR" in result or "TIMEOUT" in result:
            status = "FAILED"
        else:
            status = "OK"
        sections.append(f"  {label}: {status}")
    return {"report": "Build Results:\n" + "\n".join(sections)}
