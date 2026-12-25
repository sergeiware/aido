"""Tests for OpenReview API v2 client."""

from unittest.mock import patch

from aido.citation_validator import openreview_client


def test_given_valid_forum_id_when_called_then_returns_meta():
    with patch("requests.get") as mock_get:
        mock_get.return_value.status_code = 200
        mock_get.return_value.json.return_value = {
            "notes": [
                {
                    "content": {
                        "title": {"value": "Attention Is All You Need"},
                        "pdf": {"value": "/pdf?id=abc123"},
                    }
                }
            ]
        }
        result = openreview_client.get_paper("abc123")

    assert result.found is True
    assert result.title == "Attention Is All You Need"
    assert result.forum_id == "abc123"
    assert result.pdf_url == "https://openreview.net/pdf?id=abc123"


def test_given_empty_notes_when_called_then_not_found():
    with patch("requests.get") as mock_get:
        mock_get.return_value.status_code = 200
        mock_get.return_value.json.return_value = {"notes": []}
        result = openreview_client.get_paper("nonexistent")

    assert result.found is False


def test_given_http_500_when_called_then_not_found():
    with patch("requests.get") as mock_get:
        mock_get.return_value.status_code = 500
        result = openreview_client.get_paper("abc123")

    assert result.found is False


def test_given_network_error_when_called_then_not_found():
    with patch("requests.get", side_effect=ConnectionError("timeout")):
        result = openreview_client.get_paper("abc123")

    assert result.found is False


def test_extract_forum_id_from_forum_url():
    url = "https://openreview.net/forum?id=abc-123_xyz"
    assert openreview_client.extract_forum_id(url) == "abc-123_xyz"


def test_extract_forum_id_from_pdf_url():
    url = "https://openreview.net/pdf?id=XYZ789"
    assert openreview_client.extract_forum_id(url) == "XYZ789"


def test_extract_forum_id_from_non_openreview_url_returns_none():
    assert openreview_client.extract_forum_id("https://arxiv.org/abs/1234.5678") is None


def test_given_paper_without_pdf_when_called_then_pdf_url_is_none():
    with patch("requests.get") as mock_get:
        mock_get.return_value.status_code = 200
        mock_get.return_value.json.return_value = {
            "notes": [{"content": {"title": {"value": "No PDF Paper"}, "pdf": {}}}]
        }
        result = openreview_client.get_paper("nopdf")

    assert result.found is True
    assert result.pdf_url is None
