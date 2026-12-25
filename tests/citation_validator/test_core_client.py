"""Tests for CORE API v3 client."""

import os
from unittest.mock import patch

from aido.citation_validator import core_client


def test_given_valid_doi_and_api_key_when_called_then_returns_result():
    with patch.dict(os.environ, {"CORE_API_KEY": "test_key"}):
        with patch("requests.get") as mock_get:
            mock_get.return_value.status_code = 200
            mock_get.return_value.json.return_value = {
                "results": [
                    {
                        "title": "Test Paper",
                        "doi": "10.1234/test",
                        "downloadUrl": "https://core.ac.uk/download/123.pdf",
                        "links": [],
                    }
                ]
            }
            result = core_client.get_by_doi("10.1234/test")

    assert result.found is True
    assert result.title == "Test Paper"
    assert result.download_url == "https://core.ac.uk/download/123.pdf"


def test_given_no_api_key_when_called_then_not_found():
    env = {k: v for k, v in os.environ.items() if k != "CORE_API_KEY"}
    with patch.dict(os.environ, env, clear=True):
        result = core_client.get_by_doi("10.1234/test")

    assert result.found is False


def test_given_empty_results_when_called_then_not_found():
    with patch.dict(os.environ, {"CORE_API_KEY": "test_key"}):
        with patch("requests.get") as mock_get:
            mock_get.return_value.status_code = 200
            mock_get.return_value.json.return_value = {"results": []}
            result = core_client.get_by_doi("10.9999/missing")

    assert result.found is False


def test_given_http_error_when_called_then_not_found():
    with patch.dict(os.environ, {"CORE_API_KEY": "test_key"}):
        with patch("requests.get") as mock_get:
            mock_get.return_value.status_code = 403
            result = core_client.get_by_doi("10.1234/forbidden")

    assert result.found is False


def test_given_network_error_when_called_then_not_found():
    with patch.dict(os.environ, {"CORE_API_KEY": "test_key"}):
        with patch("requests.get", side_effect=ConnectionError("timeout")):
            result = core_client.get_by_doi("10.1234/test")

    assert result.found is False


def test_given_download_url_in_links_when_called_then_found():
    with patch.dict(os.environ, {"CORE_API_KEY": "test_key"}):
        with patch("requests.get") as mock_get:
            mock_get.return_value.status_code = 200
            mock_get.return_value.json.return_value = {
                "results": [
                    {
                        "title": "Linked Paper",
                        "doi": "10.1234/linked",
                        "downloadUrl": None,
                        "links": [
                            {"type": "download", "url": "https://core.ac.uk/download/456.pdf"}
                        ],
                    }
                ]
            }
            result = core_client.get_by_doi("10.1234/linked")

    assert result.found is True
    assert result.download_url == "https://core.ac.uk/download/456.pdf"
