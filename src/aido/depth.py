from __future__ import annotations

import re

from aido.provider_config import METERED_API_ROUTE

# --- Mode constants ---
MODE_SOLO = "solo"
MODE_DUAL = "dual"

# --- Depth constants ---
DEPTH_QUICK = "quick"  # 4-node MCP graph
DEPTH_DUAL = "dual"  # dual-mode multi-agent research (renamed from quick)
DEPTH_NORMAL = "normal"
DEPTH_THOROUGH = "thorough"
DEPTH_DEEP = "deep"

PRESETS: dict[str, dict] = {
    DEPTH_QUICK: {"graph_type": "quick"},  # 4-node MCP graph — no Claude/Gemini chain params
    DEPTH_DUAL: {"claude": "sonnet", "gemini": "gemini-3-flash-medium", "rounds": 1},
    DEPTH_NORMAL: {"claude": "sonnet", "gemini": "gemini-3-flash-medium", "rounds": 1},
    DEPTH_THOROUGH: {"claude": "opus", "gemini": "gemini-3.1-pro-medium", "rounds": 2},
    DEPTH_DEEP: {"claude": "opus", "gemini": "gemini-3.1-pro-medium", "rounds": 3},
}

# Map depth presets to their corresponding YAML config files.
# When -d is used without --config, the config file is auto-selected.
DEPTH_CONFIG_MAP: dict[str, str] = {
    DEPTH_QUICK: "configs/research_quick.yaml",
    DEPTH_DUAL: "configs/research_dual.yaml",
    DEPTH_NORMAL: "configs/research_normal.yaml",
    DEPTH_THOROUGH: "configs/research_thorough.yaml",
    DEPTH_DEEP: "configs/research_deep.yaml",
}

# Maps (depth, machine_profile) pairs to YAML config files.
# personal-cli: Claude Max + Gemini CLI (zero marginal cost)
# Metered API: Claude API key only (billable, no Gemini CLI)
DEPTH_PROFILE_CONFIG_MAP: dict[tuple[str, str], str] = {
    (DEPTH_QUICK, "personal-cli"): "configs/research_quick.yaml",
    (DEPTH_QUICK, METERED_API_ROUTE): "configs/research_quick_api.yaml",
    (DEPTH_NORMAL, "personal-cli"): "configs/research_normal.yaml",
    (DEPTH_NORMAL, METERED_API_ROUTE): "configs/research_normal_api.yaml",
    (DEPTH_THOROUGH, "personal-cli"): "configs/research_thorough.yaml",
    (DEPTH_THOROUGH, METERED_API_ROUTE): "configs/research_thorough_api.yaml",
    (DEPTH_DEEP, "personal-cli"): "configs/research_deep.yaml",
    (DEPTH_DEEP, METERED_API_ROUTE): "configs/research_deep_api.yaml",
}

# --- Graduated chain builders ---
#
# Build depth-aware fallback chains: thinking level matches depth preset.
# Circuit breaker in invoke_with_fallback handles quota saturation — chains
# are kept short (2-3 entries) instead of exhausting all CLI models.
#
# 3.1-pro REST API is NEVER in default chains — reserved for ad-hoc use
# with explicit user approval before the run starts.

DEPTH_THINKING_MAP: dict[str, str] = {
    DEPTH_QUICK: "medium",  # N2 MCP model uses medium by default
    DEPTH_DUAL: "medium",
    "default": "medium",
    DEPTH_NORMAL: "medium",
    DEPTH_THOROUGH: "medium",
    DEPTH_DEEP: "medium",  # high is available via --thinking high but too slow/costly for auto
}


def build_search_chain(depth: str) -> list[str]:
    """Build a depth-appropriate search fallback chain.

    Returns 3 entries: 3-flash CLI at configured level → lower level → API fallback.
    Only Gemini 3.x models — no 2.5 models.
    """
    level = DEPTH_THINKING_MAP.get(depth, "medium")
    lower = {"high": "medium", "medium": "low", "low": "low"}[level]
    return [
        f"gemini-3-flash-{level}",
        f"gemini-3-flash-{lower}",
        f"api:gemini-3-flash-{level}",
    ]


def build_researcher_chain(depth: str) -> list[str]:
    """Build a depth-appropriate researcher fallback chain.

    quick:       MCP graph — no researcher chain (returns empty).
    all others:  deep-research (Interactions API) → pro CLI → flash CLI → api:pro-high (SDK).

    CLI-tier entries ("pro", "flash") use bare named aliases — the gemini CLI has no
    --thinking flag, so level suffixes are silently stripped there. ThinkingConfig(HIGH)
    only applies on the SDK tier (api:gemini-3.1-pro-high).
    """
    if depth == DEPTH_QUICK:
        return []

    return [
        "deep-research",  # Interactions API — multi-step web research
        "pro",  # CLI tier: gemini-3.1-pro-preview, no thinking config
        "flash",  # CLI tier: gemini-3-flash-preview, fast fallback
        "api:gemini-3.1-pro-high",  # SDK tier: ThinkingConfig(HIGH) actually applied
    ]


# Legacy static chains — kept for backward compatibility with existing tests.
# Prefer build_search_chain() / build_researcher_chain() for new code.
GEMINI_SEARCH_CHAIN: list[str] = build_search_chain(DEPTH_NORMAL)

GEMINI_RESEARCHER_CHAIN: list[str] = build_researcher_chain(DEPTH_NORMAL)

DEPTH_SHORTCUTS: dict[str, str] = {
    "q": DEPTH_QUICK,
    "du": DEPTH_DUAL,
    "n": DEPTH_NORMAL,
    "t": DEPTH_THOROUGH,
    "d": DEPTH_DEEP,
}

CLAUDE_SHORTCUTS: dict[str, str] = {
    "h": "haiku",
    "s": "sonnet",
    "o": "opus",
}

GEMINI_SHORTCUTS: dict[str, str] = {
    "f": "gemini-3-flash-low",
    "p": "gemini-3.0-pro-low",
    "3f": "gemini-3-flash-low",
    "3fl": "gemini-3-flash-low",
    "3fm": "gemini-3-flash-medium",
    "3fh": "gemini-3-flash-high",
    "3p": "gemini-3.1-pro-low",
    "3pl": "gemini-3.1-pro-low",
    "3pm": "gemini-3.1-pro-medium",
    "3ph": "gemini-3.1-pro-high",
}

THINKING_LEVELS: tuple[str, ...] = ("minimal", "low", "medium", "high")

# Minimum Gemini timeout (seconds) per thinking level.
# Applied when --thinking overrides a lighter config's timeout.
THINKING_TIMEOUT_MINIMUMS: dict[str, int] = {
    "high": 300,
    "medium": 180,
    "low": 120,
}


class UnknownModelError(ValueError):
    """Raised when a model is not in any known fallback chain."""


def _strip_api_prefix(model: str) -> str:
    """Strip api: prefix from a model name."""
    return model.removeprefix("api:")


# All known Gemini models — union of all depth chains plus shortcuts (api: stripped).
# Named aliases (pro, flash, deep-research) are included explicitly since they don't
# start with "gemini-" and would otherwise be invisible to validate_gemini_model.
# DEPTH_QUICK uses the MCP graph (no chain params); excluded from chain iteration.
_NAMED_MODEL_ALIASES: frozenset[str] = frozenset(["pro", "flash", "deep-research", "deep-think"])

KNOWN_GEMINI_MODELS: frozenset[str] = frozenset(
    [
        _strip_api_prefix(m)
        for depth in (DEPTH_DUAL, DEPTH_NORMAL, DEPTH_THOROUGH, DEPTH_DEEP)
        for m in build_search_chain(depth) + build_researcher_chain(depth)
    ]
    + list(GEMINI_SHORTCUTS.values())
    + list(_NAMED_MODEL_ALIASES)
)


def _format_model_help() -> str:
    """Format a human-readable list of valid models and shortcuts."""
    # Group models by family for readability
    models_3_1_pro = sorted(m for m in KNOWN_GEMINI_MODELS if m.startswith("gemini-3.1-pro"))
    models_3_0_pro = sorted(m for m in KNOWN_GEMINI_MODELS if m.startswith("gemini-3.0-pro"))
    models_3_flash = sorted(m for m in KNOWN_GEMINI_MODELS if m.startswith("gemini-3-flash"))

    lines = ["Valid Gemini model IDs (must be passed explicitly):"]
    if models_3_1_pro:
        lines.append(f"  3.1-pro:  {', '.join(models_3_1_pro)}")
    if models_3_0_pro:
        lines.append(f"  3.0-pro:  {', '.join(models_3_0_pro)}")
    if models_3_flash:
        lines.append(f"  3-flash:  {', '.join(models_3_flash)}")
    lines.append(
        f"  Shortcuts: {', '.join(f'{k}→{v}' for k, v in sorted(GEMINI_SHORTCUTS.items()))}"
    )
    return "\n".join(lines)


def validate_gemini_model(model: str) -> None:
    """Raise UnknownModelError if model is not in any known chain or shortcut."""
    bare = _strip_api_prefix(model)
    if bare not in KNOWN_GEMINI_MODELS:
        raise UnknownModelError(f"Unknown Gemini model '{model}'.\n\n{_format_model_help()}")


def slice_fallback_chain(chain: list[str], start_model: str) -> list[str]:
    """Return the fallback chain starting from ``start_model``.

    Matches by bare model name (ignoring api: prefix). The returned slice
    preserves any api: prefixes from the chain.
    """
    bare = _strip_api_prefix(start_model)
    for i, entry in enumerate(chain):
        if _strip_api_prefix(entry) == bare:
            return chain[i:]
    raise UnknownModelError(
        f"Model '{start_model}' not in fallback chain.\n\n{_format_model_help()}"
    )


# minimal is only supported by flash models, not pro
_PRO_UNSUPPORTED_LEVELS: frozenset[str] = frozenset({"minimal"})

# Regex to match Gemini 3.x model names (raw preview or alias)
_GEMINI_3X_RE = re.compile(r"^gemini-3[\.\d]*-(flash|pro)")


def _is_gemini_3x(model: str) -> bool:
    """Check if a model is a Gemini 3.x variant."""
    return bool(_GEMINI_3X_RE.match(model))


def _gemini_3x_base(model: str) -> str | None:
    """Extract the base name (e.g. 'gemini-3-flash' or 'gemini-3.1-pro') from a 3.x model string.

    Returns None if not a 3.x model.
    """
    m = _GEMINI_3X_RE.match(model)
    if not m:
        return None
    # Match up to and including the family (flash/pro)
    return model[: m.end()]


def _clamp_thinking_for_model(base: str, level: str) -> str:
    """Clamp unsupported thinking levels for specific model families.

    3.1-pro doesn't support 'minimal' — fall back to 'low'.
    """
    if "pro" in base and level in _PRO_UNSUPPORTED_LEVELS:
        return "low"
    return level


def resolve_gemini_thinking(model: str, thinking: str | None, depth: str) -> str:
    """Resolve a Gemini model name to the correct thinking-level alias.

    For 2.5 models: returns unchanged.
    For 3.x models:
      - If thinking is explicitly set, use that level.
      - If model is already a level alias (e.g. gemini-3-flash-low) and no explicit thinking, keep it.
      - If model is a raw preview name, use depth→thinking map.
    """
    if thinking is not None and thinking not in THINKING_LEVELS:
        raise ValueError(
            f"Invalid thinking level '{thinking}'. Valid: {', '.join(THINKING_LEVELS)}"
        )

    if not _is_gemini_3x(model):
        return model

    base = _gemini_3x_base(model)
    if base is None:
        return model

    # Check if model already has a thinking level suffix
    suffix = model[len(base) + 1 :] if len(model) > len(base) + 1 else ""
    has_level_suffix = suffix in THINKING_LEVELS

    if thinking is not None:
        # Guard: minimal not supported on pro models
        effective = _clamp_thinking_for_model(base, thinking)
        return f"{base}-{effective}"

    if has_level_suffix:
        # Already an alias like gemini-3-flash-low — keep it
        return model

    # Raw preview name — use depth mapping
    level = DEPTH_THINKING_MAP.get(depth, "low")
    return f"{base}-{level}"


COMPLEX_SIGNALS: list[str] = [
    "comprehensive",
    "compare",
    "analyze",
    "analysis",
    "architecture",
    "trade-offs",
    "tradeoffs",
    "systematic",
    "in-depth",
    "survey",
    "evaluate",
    "contrast",
    "implications",
    "strategies",
]


def _depth_score(query: str) -> float:
    """Score a query's complexity using weighted signals.

    Factors:
    - Complexity signal words (3 pts each)
    - Query length, capped at 4 pts (1 pt per 5 words)
    - Long words (>10 chars) as a technical density proxy (1.5 pts each)
    """
    words = query.split()
    query_lower = query.lower()

    signal_pts = sum(1 for s in COMPLEX_SIGNALS if s in query_lower) * 3
    length_pts = min(len(words) / 5, 4)
    long_word_pts = sum(1.5 for w in words if len(w) > 10)

    return signal_pts + length_pts + long_word_pts


def infer_depth(query: str) -> str:
    """Infer research depth from query complexity score.

    Score ranges: <3 → quick, 3-5.9 → normal, >=6 → deep.
    """
    score = _depth_score(query)
    if score < 3:
        return DEPTH_QUICK
    if score >= 6:
        return DEPTH_DEEP
    return DEPTH_NORMAL


def resolve_depth(depth_arg: str | None) -> str:
    """Resolve a depth shortcut or full name to a full depth name."""
    if depth_arg is None:
        raise ValueError("depth_arg must not be None")
    name = DEPTH_SHORTCUTS.get(depth_arg, depth_arg)
    if name not in PRESETS:
        raise ValueError(
            f"Invalid depth '{depth_arg}'. "
            f"Valid: {', '.join(sorted(PRESETS))} or shortcuts {', '.join(sorted(DEPTH_SHORTCUTS))}"
        )
    return name


def parse_config_string(config_str: str) -> dict:
    """Parse comma-delimited config like 'c:o,g:p,r:3'.

    Returns dict with only the keys that were specified.
    Keys: c/claude, g/gemini, r/rounds.
    """
    key_map = {
        "c": "claude",
        "claude": "claude",
        "g": "gemini",
        "gemini": "gemini",
        "r": "rounds",
        "rounds": "rounds",
        "t": "thinking",
        "thinking": "thinking",
    }
    result: dict = {}

    for part in config_str.split(","):
        segment = part.strip()
        if not segment:
            continue
        if ":" not in segment:
            raise ValueError(f"Invalid config segment '{segment}', expected key:value")
        key, value = segment.split(":", 1)
        key = key.strip()
        value = value.strip()

        full_key = key_map.get(key)
        if full_key is None:
            raise ValueError(
                f"Invalid config key '{key}'. Valid: c/claude, g/gemini, r/rounds, t/thinking"
            )

        if full_key == "claude":
            result["claude"] = CLAUDE_SHORTCUTS.get(value, value)
        elif full_key == "gemini":
            result["gemini"] = GEMINI_SHORTCUTS.get(value, value)
        elif full_key == "rounds":
            try:
                result["rounds"] = int(value)
            except ValueError as exc:
                raise ValueError(f"rounds must be an integer, got '{value}'") from exc
        elif full_key == "thinking":
            if value not in THINKING_LEVELS:
                raise ValueError(
                    f"Invalid thinking level '{value}'. Valid: {', '.join(THINKING_LEVELS)}"
                )
            result["thinking"] = value

    return result


def build_research_params(
    query: str,
    depth: str | None = None,
    custom: str | None = None,
    thinking: str | None = None,
) -> dict:
    """Build full research params dict with claude, gemini, rounds, depth, source.

    For Gemini 3.x models, also resolves thinking level (explicit or from depth).
    """
    inferred = infer_depth(query)

    # Extract thinking from custom string if present
    custom_thinking = None
    if custom is not None:
        overrides = parse_config_string(custom)
        custom_thinking = overrides.pop("thinking", None)
        all_specified = {"claude", "gemini", "rounds"}.issubset(overrides.keys())
        base = dict(PRESETS[inferred])
        base.update(overrides)
        base["depth"] = inferred
        base["source"] = "custom" if all_specified else "custom+auto"
        if depth is not None:
            resolved = resolve_depth(depth)
            preset = dict(PRESETS[resolved])
            preset.update(overrides)
            preset["depth"] = resolved
            preset["source"] = "custom"
            return _apply_thinking(preset, thinking or custom_thinking)
        return _apply_thinking(base, thinking or custom_thinking)

    if depth is not None:
        resolved = resolve_depth(depth)
        params = dict(PRESETS[resolved])
        params["depth"] = resolved
        params["source"] = "manual"
        return _apply_thinking(params, thinking)

    params = dict(PRESETS[inferred])
    params["depth"] = inferred
    params["source"] = "auto"
    return _apply_thinking(params, thinking)


def _apply_thinking(params: dict, thinking: str | None) -> dict:
    """Resolve thinking level for Gemini 3.x models and add to params.

    When no explicit thinking is given, uses depth→thinking map.
    This overrides any default level baked into shortcut aliases.
    """
    gemini = params.get("gemini", "")
    depth = params.get("depth", DEPTH_NORMAL)

    if _is_gemini_3x(gemini):
        # If no explicit thinking, derive from depth (overrides shortcut defaults)
        effective = thinking or DEPTH_THINKING_MAP.get(depth, "low")
        base = _gemini_3x_base(gemini)
        if base:
            params["gemini"] = f"{base}-{effective}"
        params["thinking"] = effective
    # For non-3.x models, don't add thinking key
    return params
