"""TASK-0 quick-slice: the decoupled web_search summarizer model is config-driven.

Before this fix, ``researcher.py`` read ``researcher_raw.get("web_search_model", "haiku")``
but ``web_search_model`` was not a field on ``ResearcherConfig``, so ``to_dict()`` never
emitted it and no yaml could change it — the decoupled web-search/summarizer model was
effectively pinned to Haiku. These tests assert the field exists, round-trips through
``to_dict()``, defaults to "haiku" (parity with the old hardcoded behavior), and is raised
to "sonnet" by the thorough/deep API depth configs.
"""

import os

from aido.research_config import ResearchConfig, ResearcherConfig, load_research_config


def test_default_web_search_model_is_haiku_parity():
    """Default preserves the prior hardcoded behavior (no regression for quick/normal)."""
    assert ResearcherConfig().web_search_model == "haiku"


def test_web_search_model_round_trips_through_to_dict():
    """to_dict() (asdict) emits the field so the node's cfg_dict['researcher'] read sees it."""
    cfg = ResearchConfig()
    cfg.researcher.web_search_model = "sonnet"
    d = cfg.to_dict()
    assert d["researcher"]["web_search_model"] == "sonnet"


def test_default_config_round_trips_haiku():
    d = ResearchConfig().to_dict()
    assert d["researcher"]["web_search_model"] == "haiku"


def test_deep_api_config_uses_sonnet_summarizer(preset_dir):
    """The deep API depth config raises the web_search summarizer to Sonnet."""
    cfg = load_research_config(os.path.join(preset_dir, "research_deep_api.yaml"))
    assert cfg.researcher.web_search_model == "sonnet"
    assert cfg.to_dict()["researcher"]["web_search_model"] == "sonnet"


def test_thorough_api_config_uses_sonnet_summarizer(preset_dir):
    """The thorough API depth config also raises the web_search summarizer to Sonnet."""
    cfg = load_research_config(os.path.join(preset_dir, "research_thorough_api.yaml"))
    assert cfg.researcher.web_search_model == "sonnet"
