"""TASK-0: native server-side web_search results harvested into provenance/coverage.

Native web_search (``web_search_20250305``) returns results as
``web_search_tool_result`` content blocks that never pass through
``_handle_tool_calls`` — so their URLs were never harvested into the
provenance/coverage substrate (``sources=0`` despite N native searches). These
tests pin (1) the harvest of native result URLs/titles from the response and
(2) their inclusion in the surfaced-URL path that ``provenance_fetch_node``
consumes, even when the draft has no inline URLs.
"""

from unittest.mock import MagicMock

from aido.nodes.provenance import _surfaced_urls
from aido.nodes.researcher import _harvest_native_search_urls


def _block(btype, **kw):
    b = MagicMock()
    b.type = btype
    for k, v in kw.items():
        setattr(b, k, v)
    return b


def _response(blocks):
    r = MagicMock()
    r.content = blocks
    return r


def _result_item(url, title=""):
    return _block("web_search_result", url=url, title=title)


class TestHarvestNativeSearchUrls:
    def test_extracts_urls_and_titles_from_web_search_tool_result(self):
        block = _block(
            "web_search_tool_result",
            content=[
                _result_item("https://a.com/x", "A"),
                _result_item("https://b.org/y", "B"),
            ],
        )
        out = _harvest_native_search_urls(_response([block]))
        assert out == [
            {"url": "https://a.com/x", "title": "A"},
            {"url": "https://b.org/y", "title": "B"},
        ]

    def test_dedupes_across_blocks(self):
        b1 = _block("web_search_tool_result", content=[_result_item("https://a.com", "A")])
        b2 = _block("web_search_tool_result", content=[_result_item("https://a.com", "A2")])
        out = _harvest_native_search_urls(_response([b1, b2]))
        assert [e["url"] for e in out] == ["https://a.com"]

    def test_ignores_non_result_blocks(self):
        blocks = [
            _block("text", text="thinking out loud"),
            _block("server_tool_use", name="web_search", id="s1", input={"query": "q"}),
        ]
        assert _harvest_native_search_urls(_response(blocks)) == []

    def test_error_result_block_does_not_crash(self):
        # An error comes back as content that is NOT a list (an error object).
        err = _block("web_search_tool_result_error", error_code="max_uses_exceeded")
        block = _block("web_search_tool_result", content=err)
        assert _harvest_native_search_urls(_response([block])) == []

    def test_none_and_empty(self):
        assert _harvest_native_search_urls(None) == []
        assert _harvest_native_search_urls(_response([])) == []


class TestSurfacedUrlsIncludesNative:
    def test_native_harvested_urls_surface_without_inline_text(self):
        # The draft has NO inline URLs (native mode: URLs live in result blocks).
        state = {
            "researcher_draft": "Findings with no inline links whatsoever.",
            "surfaced_search_urls": [
                {"url": "https://a.com/x", "title": "A"},
                {"url": "https://b.org/y", "title": "B"},
            ],
        }
        urls = _surfaced_urls(state)
        assert "https://a.com/x" in urls
        assert "https://b.org/y" in urls

    def test_dedupes_native_against_inline(self):
        state = {
            "researcher_draft": "See https://a.com/x for details.",
            "surfaced_search_urls": [{"url": "https://a.com/x", "title": "A"}],
        }
        assert _surfaced_urls(state).count("https://a.com/x") == 1

    def test_no_native_field_is_unchanged_behavior(self):
        state = {"researcher_draft": "Plain https://only-inline.com here."}
        assert _surfaced_urls(state) == ["https://only-inline.com"]
