"""Tests for --claims-file / claims_to_resolve in refine_analysis_node."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

# ---------------------------------------------------------------------------
# refine_analysis_node — claims_to_resolve path
# ---------------------------------------------------------------------------


class TestRefineAnalysisNodeClaimsPath:
    def _state(self, **overrides):
        base = {
            "report_content": "# My Doc\n\nSome content with claims.",
            "research_prompt": "",
            "claims_to_resolve": [],
            "research_config": {
                "backend": {"type": "api"},
                "synthesis": {
                    "model": "claude-haiku-4-5-20251001",
                    "gap_analysis_input_cap": 50000,
                },
                "claude_thinking": {"gap_analysis": "low"},
                "claude_api": {"thinking": {"gap_analysis": 1000}, "max_tokens": 4096},
                "retries": {"claude_gap_analysis": 1},
                "timeouts": {"claude_call_s": 60},
            },
        }
        base.update(overrides)
        return base

    def test_uses_claims_prompt_when_claims_present(self):
        from aido.nodes.research import refine_analysis_node

        claims = [
            {"ref": "2301.00001", "verdict": "WARN", "claim": "test claim", "notes": ["NLI error"]}
        ]
        mock_response = MagicMock()
        mock_response.success = True
        mock_response.content = "targeted research query"
        mock_response.model = "haiku"
        mock_response.usage = None

        with (
            patch(
                "aido.nodes.research._retry_claude_call", return_value=mock_response
            ) as mock_call,
            patch("aido.nodes.research.make_backend"),
            patch("aido.nodes.research._backends"),
        ):
            result = refine_analysis_node(self._state(claims_to_resolve=claims))

        prompt_used = mock_call.call_args[0][1]
        assert "2301.00001" in prompt_used
        assert "Flagged Citations" in prompt_used
        assert result["merged_search_prompt"] == "targeted research query"

    def test_falls_back_to_steered_when_no_claims_but_query(self):
        from aido.nodes.research import refine_analysis_node

        mock_response = MagicMock()
        mock_response.success = True
        mock_response.content = "steered query"
        mock_response.model = "haiku"
        mock_response.usage = None

        with (
            patch(
                "aido.nodes.research._retry_claude_call", return_value=mock_response
            ) as mock_call,
            patch("aido.nodes.research.make_backend"),
            patch("aido.nodes.research._backends"),
        ):
            refine_analysis_node(self._state(research_prompt="focus on X"))

        prompt_used = mock_call.call_args[0][1]
        assert "focus on X" in prompt_used
        assert "Flagged Citations" not in prompt_used

    def test_falls_back_to_auto_when_no_claims_no_query(self):
        from aido.nodes.research import refine_analysis_node

        mock_response = MagicMock()
        mock_response.success = True
        mock_response.content = "auto query"
        mock_response.model = "haiku"
        mock_response.usage = None

        with (
            patch(
                "aido.nodes.research._retry_claude_call", return_value=mock_response
            ) as mock_call,
            patch("aido.nodes.research.make_backend"),
            patch("aido.nodes.research._backends"),
        ):
            refine_analysis_node(self._state())

        prompt_used = mock_call.call_args[0][1]
        assert "Flagged Citations" not in prompt_used
        assert "Steering Direction" not in prompt_used

    def test_claims_prompt_includes_all_claims(self):
        from aido.nodes.research import refine_analysis_node

        claims = [
            {"ref": "10.1234/test", "verdict": "FAIL", "claim": "claim A", "notes": ["not found"]},
            {"ref": "2401.99999", "verdict": "WARN", "claim": "claim B", "notes": ["NLI error"]},
        ]
        mock_response = MagicMock()
        mock_response.success = True
        mock_response.content = "query"
        mock_response.model = "haiku"
        mock_response.usage = None

        with (
            patch(
                "aido.nodes.research._retry_claude_call", return_value=mock_response
            ) as mock_call,
            patch("aido.nodes.research.make_backend"),
            patch("aido.nodes.research._backends"),
        ):
            refine_analysis_node(self._state(claims_to_resolve=claims))

        prompt_used = mock_call.call_args[0][1]
        assert "10.1234/test" in prompt_used
        assert "2401.99999" in prompt_used
        assert "FAIL" in prompt_used
        assert "WARN" in prompt_used

    def test_simplified_format_notes_string_handled(self):
        """citation_report format has note as string, not list."""
        from aido.nodes.research import refine_analysis_node

        claims = [{"ref": "2301.00001", "verdict": "WARN", "claim": "", "notes": "NLI error"}]
        mock_response = MagicMock()
        mock_response.success = True
        mock_response.content = "query"
        mock_response.model = "haiku"
        mock_response.usage = None

        with (
            patch("aido.nodes.research._retry_claude_call", return_value=mock_response),
            patch("aido.nodes.research.make_backend"),
            patch("aido.nodes.research._backends"),
        ):
            result = refine_analysis_node(self._state(claims_to_resolve=claims))

        assert result["merged_search_prompt"] == "query"

    def test_returns_empty_when_no_report(self):
        from aido.nodes.research import refine_analysis_node

        result = refine_analysis_node(
            self._state(report_content="", claims_to_resolve=[{"ref": "x"}])
        )
        assert result == {}


# ---------------------------------------------------------------------------
# CLI --claims-file parsing
# ---------------------------------------------------------------------------


class TestClaimsFileParsing:
    def _make_doc_report(self, tmp_path):
        data = {
            "docs": [
                {
                    "citations": [
                        {
                            "id": "2301.00001",
                            "verdict": "WARN",
                            "claim": "some claim",
                            "notes": ["NLI error"],
                        },
                        {"id": "2302.00002", "verdict": "PASS", "claim": "good claim", "notes": []},
                        {
                            "id": "10.1234/x",
                            "verdict": "FAIL",
                            "claim": "bad claim",
                            "notes": ["not found"],
                        },
                        {"id": "deleted", "verdict": "DEAD", "claim": "", "notes": []},
                    ]
                }
            ]
        }
        p = tmp_path / "doc_report.json"
        p.write_text(json.dumps(data))
        return str(p)

    def _make_citation_report(self, tmp_path):
        data = {
            "citations": [
                {"ref": "2301.00001", "status": "WARN", "note": "NLI error"},
                {"ref": "2302.00002", "status": "PASS", "note": ""},
                {"ref": "10.1234/x", "status": "FAIL", "note": "not found"},
            ],
            "error": None,
        }
        p = tmp_path / "citation_report.json"
        p.write_text(json.dumps(data))
        return str(p)

    def _parse_claims_file(self, path):
        """Run just the parsing logic from cli.py."""
        import json as _json

        with open(path) as _f:
            _data = _json.load(_f)
        _skip = {"PASS", "DEAD"}
        claims = []
        if "docs" in _data:
            for _doc in _data.get("docs", []):
                for _c in _doc.get("citations", []):
                    if _c.get("verdict", "FAIL") not in _skip:
                        claims.append(
                            {
                                "ref": _c.get("id") or _c.get("raw", ""),
                                "verdict": _c.get("verdict", "FAIL"),
                                "claim": _c.get("claim", ""),
                                "notes": _c.get("notes", []),
                            }
                        )
        elif "citations" in _data:
            for _c in _data.get("citations", []):
                if _c.get("status", "FAIL") not in _skip:
                    claims.append(
                        {
                            "ref": _c.get("ref", ""),
                            "verdict": _c.get("status", "FAIL"),
                            "claim": "",
                            "notes": [_c.get("note", "")] if _c.get("note") else [],
                        }
                    )
        return claims

    def test_doc_report_format_filters_pass_and_dead(self, tmp_path):
        path = self._make_doc_report(tmp_path)
        claims = self._parse_claims_file(path)
        verdicts = {c["verdict"] for c in claims}
        assert "PASS" not in verdicts
        assert "DEAD" not in verdicts
        assert len(claims) == 2

    def test_doc_report_format_preserves_claim_and_notes(self, tmp_path):
        path = self._make_doc_report(tmp_path)
        claims = self._parse_claims_file(path)
        warn = next(c for c in claims if c["verdict"] == "WARN")
        assert warn["ref"] == "2301.00001"
        assert warn["claim"] == "some claim"
        assert "NLI error" in warn["notes"]

    def test_citation_report_format_filters_pass(self, tmp_path):
        path = self._make_citation_report(tmp_path)
        claims = self._parse_claims_file(path)
        statuses = {c["verdict"] for c in claims}
        assert "PASS" not in statuses
        assert len(claims) == 2

    def test_citation_report_format_note_becomes_notes_list(self, tmp_path):
        path = self._make_citation_report(tmp_path)
        claims = self._parse_claims_file(path)
        fail = next(c for c in claims if c["verdict"] == "FAIL")
        assert fail["notes"] == ["not found"]
