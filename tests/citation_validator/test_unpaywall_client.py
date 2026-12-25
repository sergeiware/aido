"""Tests for Unpaywall OA PDF discovery client."""

from unittest.mock import patch

import pytest

from aido.aido_config import AidoConfigError
from aido.citation_validator import crossref_client, openalex_client, unpaywall_client


@pytest.fixture(autouse=True)
def contact_email(monkeypatch):
    host = "example.test"
    email = f"citation-contact@{host}"
    monkeypatch.setenv("AIDO_CITATION_CONTACT_EMAIL", email)
    return email


def test_requires_contact_before_request(monkeypatch):
    monkeypatch.delenv("AIDO_CITATION_CONTACT_EMAIL")
    with (
        patch("requests.get") as get,
        pytest.raises(AidoConfigError, match="Set AIDO_CITATION_CONTACT_EMAIL"),
    ):
        unpaywall_client.get_oa_pdf_url("10.1234/test")
    get.assert_not_called()


@pytest.mark.parametrize("configured", [False, True])
def test_crossref_contact_is_optional(configured, monkeypatch, contact_email):
    if not configured:
        monkeypatch.delenv("AIDO_CITATION_CONTACT_EMAIL")
    with patch("habanero.Crossref.works", autospec=True, return_value={"message": {}}) as works:
        assert crossref_client.get_by_doi("10.1234/test").found
    assert works.call_args.args[0].mailto == (contact_email if configured else None)


@pytest.mark.parametrize("configured", [False, True])
def test_openalex_contact_is_optional(configured, monkeypatch, contact_email):
    if not configured:
        monkeypatch.delenv("AIDO_CITATION_CONTACT_EMAIL")
    monkeypatch.setattr(openalex_client.pyalex.config, "email", None)
    with patch("pyalex.Works.get", return_value=[{"title": "Fixture work"}]):
        assert openalex_client.get_by_doi("10.1234/test").title == "Fixture work"
    assert openalex_client.pyalex.config.email == (contact_email if configured else None)


def test_given_doi_with_best_oa_location_when_called_then_returns_pdf_url(contact_email):
    with patch("requests.get") as mock_get:
        mock_get.return_value.status_code = 200
        mock_get.return_value.json.return_value = {
            "best_oa_location": {
                "url_for_pdf": "https://example.org/paper.pdf",
                "version": "acceptedVersion",
            },
            "oa_locations": [],
        }
        result = unpaywall_client.get_oa_pdf_url("10.1234/test")

    assert result.found is True
    assert result.pdf_url == "https://example.org/paper.pdf"
    assert result.version == "acceptedVersion"
    assert mock_get.call_args.kwargs["params"] == {"email": contact_email}


def test_given_no_best_oa_location_falls_back_to_oa_locations():
    with patch("requests.get") as mock_get:
        mock_get.return_value.status_code = 200
        mock_get.return_value.json.return_value = {
            "best_oa_location": None,
            "oa_locations": [
                {"url_for_pdf": "https://example.org/alt.pdf", "version": "submittedVersion"}
            ],
        }
        result = unpaywall_client.get_oa_pdf_url("10.1234/fallback")

    assert result.found is True
    assert "alt.pdf" in result.pdf_url


def test_given_no_oa_anywhere_when_called_then_not_found():
    with patch("requests.get") as mock_get:
        mock_get.return_value.status_code = 200
        mock_get.return_value.json.return_value = {
            "best_oa_location": None,
            "oa_locations": [],
        }
        result = unpaywall_client.get_oa_pdf_url("10.1234/closed")

    assert result.found is False
    assert result.pdf_url is None


def test_given_http_404_when_called_then_not_found():
    with patch("requests.get") as mock_get:
        mock_get.return_value.status_code = 404
        result = unpaywall_client.get_oa_pdf_url("10.9999/nonexistent")

    assert result.found is False


def test_given_network_error_when_called_then_not_found():
    with patch("requests.get", side_effect=ConnectionError("timeout")):
        result = unpaywall_client.get_oa_pdf_url("10.1234/test")

    assert result.found is False


def test_given_best_oa_location_with_only_url_not_url_for_pdf_when_called_then_uses_url():
    with patch("requests.get") as mock_get:
        mock_get.return_value.status_code = 200
        mock_get.return_value.json.return_value = {
            "best_oa_location": {
                "url": "https://example.org/paper-landing",
                "url_for_pdf": None,
                "version": "publishedVersion",
            },
            "oa_locations": [],
        }
        result = unpaywall_client.get_oa_pdf_url("10.1234/landing")

    assert result.found is True
    assert result.pdf_url == "https://example.org/paper-landing"
