"""Staleness guards and dynamic resolution tests for TASK-0."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC_AIDO = ROOT / "src" / "aido"

_MODEL_VERSION_RE = re.compile(
    r"\b(?:claude-(?:opus|sonnet|haiku|fable)-[0-9][a-z0-9._-]*"
    r"|gemini-[0-9][a-z0-9._-]*"
    r"|deep-research-pro-preview-[0-9][a-z0-9._-]*)\b"
)

_CLASSIFIED_MODEL_PIN_MODULES: dict[str, str] = {
    "src/aido/citation_validator/nli.py": "nli_haiku_default_model",
    "src/aido/cli.py": "legacy_cli_smoke_and_video_flags",
    "src/aido/cli_backends.py": "gemini_pricing_and_cli_alias_parser",
    "src/aido/depth.py": "gemini_depth_shorthand_and_3x_parser",
    "src/aido/gemini/client.py": "single_source_gemini_aliases_and_pricing",
    "src/aido/go_graph.py": "gemini_cli_override_fallback",
    "src/aido/graph_config.py": "gemini_default_model_list",
    "src/aido/graphs_research.py": "error_hint_and_gemini_fallback",
    "src/aido/model_registry.py": "canonical_claude_backend_registry",
    "src/aido/nodes/common.py": "foundry_haiku_registry_lookup",
    "src/aido/quota_api.py": "gemini_family_prefix_classifier",
    "src/aido/research/backends.py": "shared_alias_fallback_table",
    "src/aido/research/provenance_validate.py": "ledger_model_label",
    "src/aido/research_config.py": "gemini_critic_and_search_defaults",
    "src/aido/smoke_config.py": "smoke_test_pinned_model",
    "src/aido/tracking/usage_db.py": "claude_pricing_table",
    "src/aido/video/nodes/env_validate.py": "video_pipeline_default",
    "src/aido/video/nodes/llm_route.py": "video_pipeline_pricing_and_defaults",
}


def _ast_model_pin_files() -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for path in sorted(SRC_AIDO.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        docstring_ids: set[int] = set()
        for node in ast.walk(tree):
            if (
                isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                and node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                docstring_ids.add(id(node.body[0].value))
        matches: set[str] = set()
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in docstring_ids
            ):
                matches.update(_MODEL_VERSION_RE.findall(node.value))
        if matches:
            found[path.relative_to(ROOT).as_posix()] = sorted(matches)
    return found


def test_every_registered_claude_model_has_usage_db_pricing() -> None:
    from aido.model_registry import MODEL_BACKEND_REGISTRY
    from aido.tracking.usage_db import _PRICING

    claude_models = sorted(model for model in MODEL_BACKEND_REGISTRY if model.startswith("claude-"))
    missing = [model for model in claude_models if model not in _PRICING]
    assert not missing, f"MODEL_BACKEND_REGISTRY models missing from usage_db._PRICING: {missing}"
    for model in claude_models:
        rates = _PRICING[model]
        assert rates["input"] > 0 and rates["output"] > 0


def test_cmd_web_resolves_foundry_model_from_env_with_deployment_translation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aido.cmd_web import _resolve_foundry_model

    monkeypatch.delenv("ANTHROPIC_FOUNDRY_DEFAULT_HAIKU_MODEL", raising=False)
    monkeypatch.delenv("ANTHROPIC_DEFAULT_HAIKU_MODEL", raising=False)
    assert _resolve_foundry_model() == "claude-haiku-4-5"

    monkeypatch.setenv("ANTHROPIC_DEFAULT_HAIKU_MODEL", "claude-haiku-5-5")
    assert _resolve_foundry_model() == "claude-haiku-5-5"

    monkeypatch.setenv("ANTHROPIC_FOUNDRY_DEFAULT_HAIKU_MODEL", "claude-haiku-4-5-20251001")
    assert _resolve_foundry_model() == "claude-haiku-4-5"


def test_web_search_backends_resolves_foundry_model_from_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aido.web_search_backends import _resolve_foundry_search_model

    monkeypatch.delenv("ANTHROPIC_FOUNDRY_DEFAULT_HAIKU_MODEL", raising=False)
    monkeypatch.delenv("ANTHROPIC_DEFAULT_HAIKU_MODEL", raising=False)
    assert _resolve_foundry_search_model() == "claude-haiku-4-5"

    monkeypatch.setenv("ANTHROPIC_DEFAULT_HAIKU_MODEL", "claude-haiku-5-5")
    assert _resolve_foundry_search_model() == "claude-haiku-5-5"

    monkeypatch.setenv("ANTHROPIC_FOUNDRY_DEFAULT_HAIKU_MODEL", "claude-haiku-4-5-20251001")
    assert _resolve_foundry_search_model() == "claude-haiku-4-5"


def test_guided_research_and_quick_graph_track_gemini_named_aliases() -> None:
    from aido.gemini.client import _NAMED_ALIASES
    from aido.graphs_guided_research import _model_to_gemini_id
    from aido.research.graphs import quick_graph

    assert _model_to_gemini_id("pro") == _NAMED_ALIASES["pro"][0]
    assert _model_to_gemini_id("flash") == _NAMED_ALIASES["flash"][0]
    assert _NAMED_ALIASES["pro"][0] == quick_graph._DEFAULT_MODEL
    assert _NAMED_ALIASES["flash"][0] == quick_graph._FALLBACK_MODEL


def test_src_aido_hardcoded_model_literals_match_classified_inventory() -> None:
    found = _ast_model_pin_files()
    unexpected = sorted(set(found) - set(_CLASSIFIED_MODEL_PIN_MODULES))
    stale = sorted(set(_CLASSIFIED_MODEL_PIN_MODULES) - set(found))
    assert not unexpected, (
        f"New unclassified hardcoded model literals in src/aido: "
        f"{ {k: found[k] for k in unexpected} }"
    )
    assert not stale, f"Remove migrated modules from _CLASSIFIED_MODEL_PIN_MODULES: {stale}"
    for migrated in (
        "src/aido/cmd_web.py",
        "src/aido/web_search_backends.py",
        "src/aido/graphs_guided_research.py",
        "src/aido/research/graphs/quick_graph.py",
    ):
        assert migrated not in found
