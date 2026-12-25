"""Shipped configs name Claude models by family alias, never by a versioned id.

A versioned id typed into a tracked config goes stale the day a newer model ships, and nobody
is told: configs/reflection.yaml carried `claude-haiku-4-5` for both reflection levels long
after newer Haiku and Sonnet models were the ones the aliases resolve to.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FILES = sorted(
    (*ROOT.joinpath("configs").rglob("*.yaml"), *ROOT.joinpath("src/aido/configs").glob("*.yaml"))
)
VERSIONED_CLAUDE_ID = re.compile(r"claude-(?:opus|sonnet|haiku|fable)-[0-9]")


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_given_a_shipped_config_when_read_then_it_names_no_versioned_claude_id(path):
    hits = VERSIONED_CLAUDE_ID.findall(path.read_text(encoding="utf-8"))

    assert not hits, f"{path.relative_to(ROOT)} pins a Claude version: {hits}"


def test_given_the_config_tree_when_enumerated_then_the_reflection_config_is_checked():
    assert ROOT / "configs/reflection.yaml" in FILES


def test_given_a_versioned_id_when_matched_then_the_pattern_finds_it():
    """Positive control: a pattern that matches nothing would pass every file above."""
    assert VERSIONED_CLAUDE_ID.search("model: claude-haiku-4-5")
    assert not VERSIONED_CLAUDE_ID.search("model: haiku")
