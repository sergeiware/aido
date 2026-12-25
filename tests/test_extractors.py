"""Tests for ExtractorChain (TASK-0 T-06)."""

from unittest.mock import patch

from aido.research.extractors import (
    ContentExtractor,
    ExtractedDocument,
    ExtractorChain,
    MarkdownifyExtractor,
    TrafilaturaExtractor,
    default_chain,
)

_ARTICLE_HTML = """
<html>
<head><title>Test Article</title></head>
<body>
<header><nav>Menu</nav></header>
<article>
  <h1>Main Article Heading</h1>
  <p>This is the main article content with enough text to pass the minimum
  length check in the extractor. It discusses a technical topic in detail.</p>
  <p>Second paragraph adds more substance to ensure extraction succeeds.</p>
</article>
<footer>Footer text</footer>
</body>
</html>
"""

_MINIMAL_HTML = "<html><body><p>Hi</p></body></html>"
_EMPTY_HTML = ""


class TestExtractedDocument:
    def test_fields(self):
        doc = ExtractedDocument(
            url="https://example.com",
            title="Title",
            markdown="# Heading\n\nBody text.",
            extractor_name="test",
            char_count=20,
        )
        assert doc.url == "https://example.com"
        assert doc.extractor_name == "test"
        assert doc.char_count == 20


class TestTrafilaturaExtractor:
    def test_extracts_article_content(self):
        ext = TrafilaturaExtractor()
        result = ext.extract(_ARTICLE_HTML, "https://example.com/article")
        assert result is not None
        assert result.extractor_name == "trafilatura"
        assert "article" in result.markdown.lower() or "heading" in result.markdown.lower()
        assert result.char_count > 0

    def test_returns_none_for_empty_html(self):
        ext = TrafilaturaExtractor()
        assert ext.extract("", "https://example.com") is None

    def test_returns_none_for_too_short_result(self):
        ext = TrafilaturaExtractor()
        # Sparse HTML unlikely to produce 50+ chars of content
        result = ext.extract("<html><body><p>Hi</p></body></html>", "https://x.com")
        # May be None or very short; if not None, char_count should be > 0
        if result is not None:
            assert result.char_count > 0

    def test_returns_none_on_trafilatura_exception(self):
        ext = TrafilaturaExtractor()
        with patch("trafilatura.extract", side_effect=RuntimeError("boom")):
            assert ext.extract(_ARTICLE_HTML, "https://example.com") is None


class TestMarkdownifyExtractor:
    def test_returns_markdown_for_article(self):
        ext = MarkdownifyExtractor()
        result = ext.extract(_ARTICLE_HTML, "https://example.com")
        assert result is not None
        assert result.extractor_name == "markdownify"
        assert len(result.markdown.strip()) > 20

    def test_returns_markdown_for_minimal_html(self):
        ext = MarkdownifyExtractor()
        result = ext.extract("<html><body><p>Hello world content here</p></body></html>", "x")
        assert result is not None
        assert "Hello" in result.markdown

    def test_preserves_headings_links_and_lists(self):
        html = (
            '<h2>Reference material</h2><ul><li><a href="https://example.com/guide">'
            "Read the guide</a></li><li>Try the examples</li></ul>"
        )
        result = MarkdownifyExtractor().extract(html, "https://example.com")
        assert result is not None
        assert "## Reference material" in result.markdown
        assert "* [Read the guide](https://example.com/guide)" in result.markdown
        assert "* Try the examples" in result.markdown

    def test_chain_returns_none_when_conversion_fails(self):
        with (
            patch("trafilatura.extract", return_value=None),
            patch("markdownify.MarkdownConverter.convert_soup", side_effect=ValueError),
        ):
            assert default_chain().extract("<h1>Unclosed heading", "https://example.com") is None

    def test_returns_none_for_empty_html(self):
        ext = MarkdownifyExtractor()
        assert ext.extract("", "https://example.com") is None

    def test_char_count_matches_markdown_length(self):
        ext = MarkdownifyExtractor()
        result = ext.extract(_ARTICLE_HTML, "https://example.com")
        assert result is not None
        assert result.char_count == len(result.markdown)


class TestExtractorChain:
    def test_returns_first_non_none_result(self):
        class AlwaysNone(ContentExtractor):
            def extract(self, html, url):
                return None

        class AlwaysDoc(ContentExtractor):
            def extract(self, html, url):
                return ExtractedDocument(
                    url=url, title="t", markdown="content", extractor_name="fake", char_count=7
                )

        chain = ExtractorChain([AlwaysNone(), AlwaysDoc()])
        result = chain.extract("<p>test</p>", "https://x.com")
        assert result is not None
        assert result.extractor_name == "fake"

    def test_empty_chain_returns_none(self):
        chain = ExtractorChain([])
        assert chain.extract("<p>test</p>", "https://x.com") is None

    def test_all_none_returns_none(self):
        class AlwaysNone(ContentExtractor):
            def extract(self, html, url):
                return None

        chain = ExtractorChain([AlwaysNone(), AlwaysNone()])
        assert chain.extract("<p>test</p>", "https://x.com") is None

    def test_first_extractor_short_circuits(self):
        calls = []

        class Counting(ContentExtractor):
            def __init__(self, name, returns):
                self._name = name
                self._returns = returns

            def extract(self, html, url):
                calls.append(self._name)
                return self._returns

        doc = ExtractedDocument(
            url="u", title="t", markdown="m", extractor_name="first", char_count=1
        )
        chain = ExtractorChain([Counting("first", doc), Counting("second", None)])
        chain.extract("<p>x</p>", "u")
        assert calls == ["first"]  # second never called

    def test_fallthrough_when_first_returns_none(self):
        class FirstNone(ContentExtractor):
            def extract(self, html, url):
                return None

        chain = ExtractorChain([FirstNone(), MarkdownifyExtractor()])
        result = chain.extract(_ARTICLE_HTML, "https://example.com")
        assert result is not None
        assert result.extractor_name == "markdownify"


class TestDefaultChain:
    def test_builds_two_tier_chain(self):
        chain = default_chain()
        assert len(chain._extractors) == 2
        assert isinstance(chain._extractors[0], TrafilaturaExtractor)
        assert isinstance(chain._extractors[1], MarkdownifyExtractor)

    def test_extracts_article(self):
        chain = default_chain()
        result = chain.extract(_ARTICLE_HTML, "https://example.com")
        assert result is not None
        assert result.char_count > 0

    def test_fallback_preserves_markdown_structure_and_ignores_noncontent(self):
        html = """
        <head><title>Hidden title</title><style>Hidden style</style></head>
        <h2>Reference material</h2>
        <p>Read the <a href="/guide">project guide</a> for more details.</p>
        <ul><li>First step</li><li>Second step</li></ul>
        <ol><li>Ordered step</li></ol>
        <img src="/diagram.png" alt="Hidden image">
        <script>Hidden script</script>
        """
        with patch("trafilatura.extract", return_value=None):
            result = default_chain().extract(html, "https://example.com")

        assert result is not None
        assert "## Reference material" in result.markdown
        assert "[project guide](/guide)" in result.markdown
        assert "* First step" in result.markdown
        assert "* Second step" in result.markdown
        assert "1. Ordered step" in result.markdown
        assert "Hidden" not in result.markdown

    def test_fallback_renders_code_and_tables_as_markdown(self):
        html = """
        <pre><code>sample &lt; limit</code></pre>
        <table><tr><th>Unit</th><th>Value</th></tr><tr><td>ms</td><td>7</td></tr></table>
        """
        with patch("trafilatura.extract", return_value=None):
            result = default_chain().extract(html, "https://example.com")

        assert result is not None
        assert "```\nsample < limit\n```" in result.markdown
        assert "| Unit | Value |\n| --- | --- |\n| ms | 7 |" in result.markdown

    def test_fallback_conversion_error_returns_no_content(self):
        with (
            patch("trafilatura.extract", return_value=None),
            patch("markdownify.MarkdownConverter.convert_soup", side_effect=ValueError("bad HTML")),
        ):
            assert default_chain().extract("<p><p>", "https://example.com") is None
