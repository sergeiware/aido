"""Single source of truth for the four research confidence-tier tags (TASK-0 D2 / AD-1c).

D2 renamed the long confidence-tier tags to short forms; AD-1(c) centralizes the
literals here so the rename (and any future change) is a one-line flip in this module
instead of a scattered find-replace across ~15 sites. Every consumer — the TASK-0
citation-enforcement gate (``citation_enforcement.py``), the synthesis + appendix
rendering (``provenance.py``), the verify tag-regex (``verify_and_remediate.py``), and
the synthesis prompt (``round_synthesis.py``) — imports these constants instead of
hard-coding the literal.

The flip (long -> short) lives ONLY here:
    old long forms were ``[VERIFIABLE FACT]`` / ``[INDUSTRY HEURISTIC]`` /
    ``[SYNTHESIZED INFERENCE]`` / ``[NO SOURCE FOUND]``.
"""

from __future__ import annotations

# The four confidence tiers — D2 short forms (the single flip point).
VERIFIABLE = "[VERIFIABLE]"
HEURISTIC = "[HEURISTIC]"
INFERENCE = "[INFERENCE]"
NO_SOURCE = "[NO SOURCE]"

# All tier tags, ordered strongest -> weakest.
TIER_TAGS: tuple[str, ...] = (VERIFIABLE, HEURISTIC, INFERENCE, NO_SOURCE)

# Bare inner tokens (no brackets), for building regex alternations from one source.
_TIER_TOKENS: tuple[str, ...] = tuple(tag[1:-1] for tag in TIER_TAGS)


def tier_tag_alternation() -> str:
    """Regex alternation of the bare tier tokens (``VERIFIABLE|HEURISTIC|...``).

    Consumers build their tag-matching regexes from this so the token set has a
    single definition. Tokens contain no regex metacharacters, so no escaping needed.
    """
    return "|".join(_TIER_TOKENS)


def is_tier_tag(text: str) -> bool:
    """True if ``text`` contains any of the four tier tags."""
    return any(tag in text for tag in TIER_TAGS)
