"""Tests for DBLP CS paper metadata search client."""

from unittest.mock import patch

from aido.citation_validator import dblp_client


def _dblp_response(
    title="Attention Is All You Need", year="2017", doi="10.5555/test", venue="NeurIPS"
):
    return {
        "result": {
            "hits": {"hit": [{"info": {"title": title, "year": year, "doi": doi, "venue": venue}}]}
        }
    }


def test_given_cs_title_when_searched_then_returns_metadata():
    with patch("requests.get") as mock_get:
        mock_get.return_value.status_code = 200
        mock_get.return_value.json.return_value = _dblp_response()
        result = dblp_client.search("Attention Is All You Need")

    assert result.found is True
    assert result.title == "Attention Is All You Need"
    assert result.year == 2017
    assert result.venue == "NeurIPS"


def test_given_no_hits_when_searched_then_not_found():
    with patch("requests.get") as mock_get:
        mock_get.return_value.status_code = 200
        mock_get.return_value.json.return_value = {"result": {"hits": {"hit": []}}}
        result = dblp_client.search("Totally Obscure Nonexistent Paper")

    assert result.found is False


def test_given_http_error_when_searched_then_not_found():
    with patch("requests.get") as mock_get:
        mock_get.return_value.status_code = 503
        result = dblp_client.search("Any Title")

    assert result.found is False


def test_given_network_error_when_searched_then_not_found():
    with patch("requests.get", side_effect=ConnectionError("timeout")):
        result = dblp_client.search("Test Paper")

    assert result.found is False


def test_given_html_tags_in_title_when_returned_then_stripped():
    with patch("requests.get") as mock_get:
        mock_get.return_value.status_code = 200
        mock_get.return_value.json.return_value = _dblp_response(
            title="<i>Attention</i> Is All You Need"
        )
        result = dblp_client.search("Attention Is All You Need")

    assert result.found is True
    assert result.title == "Attention Is All You Need"
    assert "<" not in result.title


def test_given_missing_year_when_returned_then_year_is_none():
    with patch("requests.get") as mock_get:
        mock_get.return_value.status_code = 200
        mock_get.return_value.json.return_value = {
            "result": {"hits": {"hit": [{"info": {"title": "No Year Paper"}}]}}
        }
        result = dblp_client.search("No Year Paper")

    assert result.found is True
    assert result.year is None


def test_given_doi_in_result_when_returned_then_doi_field_populated():
    with patch("requests.get") as mock_get:
        mock_get.return_value.status_code = 200
        mock_get.return_value.json.return_value = _dblp_response(doi="10.1234/abc")
        result = dblp_client.search("Paper With DOI")

    assert result.doi == "10.1234/abc"
