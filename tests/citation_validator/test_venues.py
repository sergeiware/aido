"""Tests for venue URL classification and academic heuristic."""

from aido.citation_validator import venues


def test_classify_url_arxiv():
    assert venues.classify_url("https://arxiv.org/abs/2310.01798") == "arxiv"


def test_classify_url_arxiv_pdf():
    assert venues.classify_url("https://arxiv.org/pdf/2310.01798v1") == "arxiv"


def test_classify_url_openreview_forum():
    assert venues.classify_url("https://openreview.net/forum?id=abc123") == "openreview"


def test_classify_url_openreview_pdf():
    assert venues.classify_url("https://openreview.net/pdf?id=xyz789") == "openreview"


def test_classify_url_acl():
    assert venues.classify_url("https://aclanthology.org/2020.acl-main.703") == "acl"


def test_classify_url_doi():
    assert venues.classify_url("https://doi.org/10.1145/3442188.3445922") == "doi"


def test_classify_url_dx_doi():
    assert venues.classify_url("https://dx.doi.org/10.1038/nature12373") == "doi"


def test_classify_url_unknown_academic_venue():
    result = venues.classify_url("https://proceedings.mlr.press/v139/chen21b.html")
    assert result == "unknown"


def test_classify_url_github_is_unknown():
    assert venues.classify_url("https://github.com/openai/gpt-2") == "unknown"


def test_looks_academic_known_domain():
    assert venues.looks_academic("https://proceedings.mlr.press/v139/chen21b.html") is True


def test_looks_academic_springer():
    assert venues.looks_academic("https://springer.com/article/10.1007/s00000-000") is True


def test_looks_academic_strips_only_the_www_prefix():
    """`www.` is a prefix, not a character set.

    This was `netloc.lstrip("www.")`, which strips any leading run of {'w', '.'}
    characters. `www.wiley.com` became `iley.com` and then failed the exact-match
    test against `wiley.com`, so a real academic URL was classified as unknown.
    """
    assert venues.looks_academic("https://www.wiley.com/en-us/journal") is True
    assert venues.looks_academic("https://www.nature.com/articles/s41586") is True


def test_looks_academic_does_not_eat_leading_w_of_a_non_www_host():
    # `whoi.edu` -> `hoi.edu` and `web.mit.edu` -> `eb.mit.edu` under lstrip.
    # Neither is an academic domain in the list, so the observable assertion is
    # that the host is not mangled into something that accidentally matches.
    assert venues.looks_academic("https://whoi.edu/about") is False
    assert venues.looks_academic("https://web.mit.edu/index.html") is False


def test_looks_academic_github_is_not():
    assert venues.looks_academic("https://github.com/openai/gpt-2") is False


def test_looks_academic_blog_is_not():
    assert venues.looks_academic("https://medium.com/some-post") is False


def test_looks_academic_pdf_path_heuristic():
    # Path contains /paper/ — should be recognized as academic-looking
    assert venues.looks_academic("https://example.edu/paper/2024/main.pdf") is True


def test_unknown_venue_citation_has_correct_fields():
    c = venues.UnknownVenueCitation(
        url="https://proceedings.mlr.press/v139/chen21b.html",
        source_line=42,
        claim="This method achieves SOTA on CIFAR-10.",
    )
    assert c.url == "https://proceedings.mlr.press/v139/chen21b.html"
    assert c.source_line == 42
    assert c.claim == "This method achieves SOTA on CIFAR-10."
