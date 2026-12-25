"""Tests for _should_continue_search helper."""

from aido.nodes import _should_continue_search


class TestShouldContinueSearch:
    """Tests for the search continuation decision function."""

    def test_done_explicit(self):
        keep_going, _ = _should_continue_search("DONE: findings are comprehensive")
        assert keep_going is False

    def test_search_more_explicit(self):
        keep_going, payload = _should_continue_search("SEARCH_MORE: query1 | query2")
        assert keep_going is True
        assert "query1" in payload

    def test_fuzzy_done_in_body(self):
        keep_going, _ = _should_continue_search("The research is DONE because we have enough.")
        assert keep_going is False

    def test_fuzzy_search_more(self):
        keep_going, _ = _should_continue_search("We need to SEARCH_MORE for details on X")
        assert keep_going is True

    def test_default_to_done_when_no_action(self):
        keep_going, _ = _should_continue_search("Here are my thoughts on the findings...")
        assert keep_going is False

    def test_empty_response(self):
        keep_going, _ = _should_continue_search("")
        assert keep_going is False

    def test_multiline_payload(self):
        text = "SEARCH_MORE:\n1. query about X\n2. query about Y"
        keep_going, payload = _should_continue_search(text)
        assert keep_going is True
        assert "query about X" in payload

    def test_case_insensitive_first_line(self):
        keep_going, _ = _should_continue_search("done: all good")
        assert keep_going is False

    # --- Bug fix: search query handoff failure in rounds 2+ ---

    def test_search_more_description_plus_queries_preserves_queries(self):
        """Bug: when first line has description and queries follow on subsequent
        lines, only the description was captured and actual queries were lost."""
        text = (
            "SEARCH_MORE: The following gaps need more investigation\n"
            "1. LangGraph Command API conditional routing\n"
            "2. Claude Code agent patterns structured failure memory\n"
            "3. Reflexion verbal reinforcement learning 2025"
        )
        keep_going, payload = _should_continue_search(text)
        assert keep_going is True
        assert "LangGraph Command API" in payload
        assert "structured failure memory" in payload
        assert "Reflexion" in payload

    def test_fuzzy_search_more_extracts_queries_after_marker(self):
        """Bug: fuzzy SEARCH_MORE match returned entire analysis narrative
        instead of extracting queries after the marker."""
        text = (
            "The findings are incomplete. Several critical gaps remain:\n\n"
            "SEARCH_MORE:\n"
            '1. "flow engineering evaluator optimizer loop 2025"\n'
            '2. "LangGraph Send API fan-out parallel"\n'
        )
        keep_going, payload = _should_continue_search(text)
        assert keep_going is True
        assert "flow engineering" in payload
        assert "LangGraph Send API" in payload
        # Should NOT contain the narrative preamble
        assert "findings are incomplete" not in payload

    def test_search_more_empty_queries_returns_false(self):
        """If SEARCH_MORE is signaled but no actual queries can be extracted,
        should return False to avoid sending empty queries to Gemini."""
        text = "SEARCH_MORE:"
        keep_going, payload = _should_continue_search(text)
        # No queries to search for — stop instead of wasting a round
        assert keep_going is False

    def test_search_more_only_description_no_queries(self):
        """SEARCH_MORE with just a vague description but no parseable queries
        should still return the description as payload (Claude might embed queries
        in natural language)."""
        text = "SEARCH_MORE: need more info about LangGraph fallback patterns"
        keep_going, payload = _should_continue_search(text)
        assert keep_going is True
        assert "LangGraph fallback patterns" in payload
