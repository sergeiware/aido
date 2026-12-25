"""Tests for TASK-0: LLM Haiku fallback for NLI:ERROR citations."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from aido.citation_validator import nli
from aido.citation_validator.reporter import CitationResult, compute_verdict
from aido.citation_validator.validator_config import NLIConfig


class TestHaikuClassify:
    """Unit tests for nli.haiku_classify()."""

    def test_returns_supported_when_abstract_matches(self):
        mock_message = MagicMock()
        mock_message.content = [MagicMock(text="SUPPORTED")]
        with patch("anthropic.Anthropic") as mock_client_cls:
            mock_client_cls.return_value.messages.create.return_value = mock_message
            result = nli.haiku_classify("transformers improve NLP", "We propose transformers...")
        assert result.label == "LLM-HAIKU (SUPPORTED)"
        assert result.score == 0.0

    def test_normalises_unknown_verdict_to_unverifiable(self):
        mock_message = MagicMock()
        mock_message.content = [MagicMock(text="MAYBE")]
        with patch("anthropic.Anthropic") as mock_client_cls:
            mock_client_cls.return_value.messages.create.return_value = mock_message
            result = nli.haiku_classify("some claim", "some abstract")
        assert result.label == "LLM-HAIKU (UNVERIFIABLE)"

    def test_empty_abstract_returns_unverifiable_without_api_call(self):
        with patch("anthropic.Anthropic") as mock_client_cls:
            result = nli.haiku_classify("some claim", "")
        mock_client_cls.assert_not_called()
        assert result.label == "LLM-HAIKU (UNVERIFIABLE)"

    def test_empty_claim_returns_unverifiable_without_api_call(self):
        with patch("anthropic.Anthropic") as mock_client_cls:
            result = nli.haiku_classify("", "some abstract")
        mock_client_cls.assert_not_called()
        assert result.label == "LLM-HAIKU (UNVERIFIABLE)"

    def test_api_exception_surfaces_error_not_silent_unverifiable(self, capsys):
        # TASK-0: a technical failure must be visible, not silently recorded as a
        # content verdict. The label is a distinct ERROR (callers degrade it to
        # UNVERIFIABLE safely) and the failure is written to stderr.
        with patch("anthropic.Anthropic") as mock_client_cls:
            mock_client_cls.return_value.messages.create.side_effect = Exception("api error")
            result = nli.haiku_classify("claim", "abstract")
        assert result.label == "LLM-HAIKU (ERROR)"
        assert result.label != "LLM-HAIKU (UNVERIFIABLE)"
        assert "haiku_classify failed" in capsys.readouterr().err

    @pytest.mark.parametrize("verdict", ["SUPPORTED", "PLAUSIBLE", "UNVERIFIABLE", "CONTRADICTED"])
    def test_all_valid_verdicts_accepted(self, verdict):
        mock_message = MagicMock()
        mock_message.content = [MagicMock(text=verdict)]
        with patch("anthropic.Anthropic") as mock_client_cls:
            mock_client_cls.return_value.messages.create.return_value = mock_message
            result = nli.haiku_classify("claim", "abstract")
        assert result.label == f"LLM-HAIKU ({verdict})"


class TestComputeVerdictWithLLMHaiku:
    """Tests for compute_verdict() handling LLM-HAIKU labels."""

    def _arxiv_base(self, nli_label: str) -> CitationResult:
        r = CitationResult(
            citation_type="arxiv",
            id="2301.00001",
            claim="test claim",
            s2_found=True,
        )
        r.nli_label = nli_label
        return r

    def test_supported_gives_pass_when_no_other_issues(self):
        r = self._arxiv_base("LLM-HAIKU (SUPPORTED)")
        compute_verdict(r)
        assert r.verdict == "PASS"
        assert any("SUPPORTED" in n for n in r.notes)

    def test_plausible_gives_warn(self):
        r = self._arxiv_base("LLM-HAIKU (PLAUSIBLE)")
        compute_verdict(r)
        assert r.verdict == "WARN"

    def test_contradicted_gives_warn(self):
        r = self._arxiv_base("LLM-HAIKU (CONTRADICTED)")
        compute_verdict(r)
        assert r.verdict == "WARN"

    def test_unverifiable_gives_existence_only(self):
        r = self._arxiv_base("LLM-HAIKU (UNVERIFIABLE)")
        compute_verdict(r)
        assert r.verdict == "EXISTENCE_ONLY"

    def test_non_llm_no_snippet_still_fails_for_arxiv(self):
        r = CitationResult(
            citation_type="arxiv",
            id="2301.00001",
            claim="test claim",
            s2_found=True,
        )
        r.nli_label = "SKIPPED"
        compute_verdict(r)
        assert r.verdict == "FAIL"


class TestNLIConfig:
    def test_llm_fallback_enabled_by_default(self):
        cfg = NLIConfig()
        assert cfg.llm_fallback is True

    def test_llm_fallback_can_be_disabled(self):
        cfg = NLIConfig(llm_fallback=False)
        assert cfg.llm_fallback is False


class TestCitationValidationNodeNoLLM:
    """Test that --no-llm is passed through to the subprocess."""

    def test_no_llm_flag_added_to_subprocess_command(self, tmp_path):
        from aido.research.nodes.citation import citation_validation_node

        captured_cmd = []

        def fake_run(cmd, **kwargs):
            captured_cmd.extend(cmd)
            # Return a result that produces an empty report (no output dir)
            r = MagicMock()
            r.returncode = 0
            r.stderr = ""
            r.stdout = ""
            return r

        with (
            patch("aido.research.nodes.citation.subprocess.run", side_effect=fake_run),
            patch("aido.research.nodes.citation.shutil.rmtree"),
        ):
            citation_validation_node(
                "# Doc\n[paper](https://arxiv.org/abs/2301.00001)", no_llm=True
            )

        assert "--no-llm" in captured_cmd

    def test_no_llm_flag_absent_by_default(self):
        from aido.research.nodes.citation import citation_validation_node

        captured_cmd = []

        def fake_run(cmd, **kwargs):
            captured_cmd.extend(cmd)
            r = MagicMock()
            r.returncode = 0
            r.stderr = ""
            r.stdout = ""
            return r

        with (
            patch("aido.research.nodes.citation.subprocess.run", side_effect=fake_run),
            patch("aido.research.nodes.citation.shutil.rmtree"),
        ):
            citation_validation_node("# Doc\n[paper](https://arxiv.org/abs/2301.00001)")

        assert "--no-llm" not in captured_cmd
