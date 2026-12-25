"""Quick research graph — 4-node MCP-based pipeline (TASK-0 T-22/T-23/T-24/T-25).

N1 template_render → N2 mcp_gemini_call → N3 citation_validation → N4 citation_resolution

Uses gemini-cli MCP server (mcp__gemini-cli__ask-gemini). No direct Gemini API calls.
"""

from __future__ import annotations

import os
import re
from datetime import UTC, datetime
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from aido.research.nodes.citation import citation_resolution_node, citation_validation_node

# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class DepthUpgradeError(ValueError):
    """Raised when a model choice requires routing to the full research graph."""


class MCPUnavailableError(RuntimeError):
    """Raised when the gemini-cli MCP server cannot be reached."""


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


class QuickState(TypedDict):
    query: str
    model: str
    context: str
    template: str
    rendered_prompt: str
    mcp_response: str
    citation_report: dict[str, Any]
    output_text: str
    output_path: str
    error: str


# ---------------------------------------------------------------------------
# Config helpers (T-24)
# ---------------------------------------------------------------------------

from aido.gemini.client import _NAMED_ALIASES as _GEMINI_NAMED_ALIASES

_DEFAULT_MODEL = _GEMINI_NAMED_ALIASES["pro"][0]
_FALLBACK_MODEL = _GEMINI_NAMED_ALIASES["flash"][0]
_UPGRADE_MODELS = frozenset({"opus", "deep-research", "claude-opus"})

_TEMPLATES_DIR = os.path.join(
    os.path.dirname(__file__), "..", "..", "prompts", "templates", "quick"
)


def _load_yaml_config(config_path: str | None) -> dict[str, Any]:
    """Load the quick: section from a YAML config file. Returns empty dict on miss."""
    if not config_path or not os.path.exists(config_path):
        return {}
    try:
        import yaml  # type: ignore[import-untyped]

        with open(config_path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return data.get("quick", {})
    except Exception:  # noqa: BLE001 — YAML config load failure returns empty dict; falls back to defaults
        return {}


def _resolve_model(model_arg: str | None, yaml_cfg: dict[str, Any]) -> str:
    """Resolve model: CLI arg > YAML config > default."""
    m = model_arg or yaml_cfg.get("model") or _DEFAULT_MODEL
    if m in _UPGRADE_MODELS:
        raise DepthUpgradeError(
            f"Model '{m}' requires the full research graph. "
            "Re-run with -d normal, -d thorough, or -d deep."
        )
    return m


def _resolve_citation_model(yaml_cfg: dict[str, Any]) -> str:
    return yaml_cfg.get("citation_model", "haiku")


def _resolve_output_dir(yaml_cfg: dict[str, Any]) -> str:
    return yaml_cfg.get("output_dir", "docs/research/quick")


# ---------------------------------------------------------------------------
# N1: template_render
# ---------------------------------------------------------------------------


def _render_template(template_name: str, query: str, context: str) -> str:
    """Render a Jinja2 template from the quick templates directory."""
    try:
        from jinja2 import Environment, FileSystemLoader, StrictUndefined

        env = Environment(
            loader=FileSystemLoader(os.path.normpath(_TEMPLATES_DIR)),
            undefined=StrictUndefined,
            autoescape=False,
        )
        tmpl = env.get_template(f"{template_name}.j2")
        return tmpl.render(query=query, context=context)
    except Exception as exc:
        raise RuntimeError(f"Template render failed: {exc}") from exc


def template_render_node(state: QuickState) -> dict[str, Any]:
    template = state.get("template") or "default"
    query = state.get("query", "")
    context = state.get("context", "")
    rendered = _render_template(template, query, context)
    return {"rendered_prompt": rendered}


# ---------------------------------------------------------------------------
# N2: mcp_gemini_call
# ---------------------------------------------------------------------------


def mcp_gemini_call_node(state: QuickState, mcp_caller: Any | None = None) -> dict[str, Any]:
    """Call the gemini-cli MCP server with the rendered prompt.

    `mcp_caller` is injected for testing. In production, uses the
    mcp__gemini-cli__ask-gemini tool via the LangGraph tool-calling mechanism.
    """
    if mcp_caller is None:
        raise MCPUnavailableError(
            "gemini-cli MCP server not available. "
            "Ensure the MCP server is running and mcp__gemini-cli__ask-gemini is configured."
        )

    prompt = state.get("rendered_prompt", "")
    model = state.get("model", _DEFAULT_MODEL)

    try:
        response = mcp_caller(
            tool="mcp__gemini-cli__ask-gemini",
            prompt=prompt,
            model=model,
        )
        return {"mcp_response": response or ""}
    except MCPUnavailableError:
        raise
    except Exception as exc:  # noqa: BLE001 — primary model failure triggers fallback; if fallback also fails, raises MCPUnavailableError
        # Try fallback model
        try:
            response = mcp_caller(
                tool="mcp__gemini-cli__ask-gemini",
                prompt=prompt,
                model=_FALLBACK_MODEL,
            )
            return {"mcp_response": response or "", "model": _FALLBACK_MODEL}
        except Exception:  # noqa: BLE001 — fallback model also failed; raise MCPUnavailableError with both failures
            raise MCPUnavailableError(
                f"gemini-cli MCP call failed with both {model} and {_FALLBACK_MODEL}: {exc}"
            ) from exc


# ---------------------------------------------------------------------------
# N3: citation_validation
# ---------------------------------------------------------------------------


def citation_validation_step(state: QuickState) -> dict[str, Any]:
    text = state.get("mcp_response", "")
    report = citation_validation_node(text)
    return {"citation_report": report}


# ---------------------------------------------------------------------------
# N4: citation_resolution + output write
# ---------------------------------------------------------------------------


def _slugify(query: str) -> str:
    slug = re.sub(r"[^\w\s-]", "", query.lower())
    slug = re.sub(r"[\s_-]+", "-", slug).strip("-")
    return slug[:60]


def citation_resolution_step(
    state: QuickState,
    citation_model: str = "haiku",
    output_dir: str = "docs/research/quick",
) -> dict[str, Any]:
    text = state.get("mcp_response", "")
    report = state.get("citation_report", {})

    patched = citation_resolution_node(text, report, model=citation_model)

    slug = _slugify(state.get("query", "query"))
    # Output filename date. Local is deliberate — the user expects the doc to be
    # dated the day they asked for it, not a UTC date that can be a day ahead of
    # or behind their evening. `.astimezone()` states that choice (DTZ005).
    date_str = datetime.now(UTC).astimezone().strftime("%Y-%m-%d")
    filename = f"{slug}-{date_str}.md"
    out_path = os.path.join(output_dir, filename)

    os.makedirs(output_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(patched)

    return {"output_text": patched, "output_path": out_path}


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------


def build_quick_graph(
    model: str | None = None,
    config_path: str | None = None,
    mcp_caller: Any | None = None,
) -> Any:
    """Build and return the compiled quick research graph.

    `mcp_caller` is injected for testing; production callers must provide it
    or the N2 node will raise MCPUnavailableError.
    """
    yaml_cfg = _load_yaml_config(config_path)
    _resolve_model(model, yaml_cfg)  # validates model choice; raises DepthUpgradeError if needed
    citation_model = _resolve_citation_model(yaml_cfg)
    output_dir = _resolve_output_dir(yaml_cfg)

    def n1(state: QuickState) -> dict[str, Any]:
        return template_render_node(state)

    def n2(state: QuickState) -> dict[str, Any]:
        return mcp_gemini_call_node(state, mcp_caller=mcp_caller)

    def n3(state: QuickState) -> dict[str, Any]:
        return citation_validation_step(state)

    def n4(state: QuickState) -> dict[str, Any]:
        return citation_resolution_step(state, citation_model=citation_model, output_dir=output_dir)

    builder: StateGraph = StateGraph(QuickState)
    builder.add_node("template_render", n1)
    builder.add_node("mcp_gemini_call", n2)
    builder.add_node("citation_validation", n3)
    builder.add_node("citation_resolution", n4)

    builder.add_edge(START, "template_render")
    builder.add_edge("template_render", "mcp_gemini_call")
    builder.add_edge("mcp_gemini_call", "citation_validation")
    builder.add_edge("citation_validation", "citation_resolution")
    builder.add_edge("citation_resolution", END)

    return builder.compile()
