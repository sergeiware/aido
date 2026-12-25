"""Regression guards for summarizer prompts (TASK-0 Option A).

The research graph compresses findings at several summarizer boundaries. If those
summarizers smooth away exact identifiers (env-var names, API field names, version
numbers) or sever a finding from its fetched-source URL, the downstream synthesizer
loses the evidence and downgrades verified facts (the false-downgrade that TASK-0
fixes). These guards fail if the verbatim-preservation directive is ever removed
from a summarizer prompt.

Note: these assert the *instruction* is present — true behavioral validation
(does the model actually preserve specifics?) is an eval concern tracked under
TASK-0 Option B / TASK-0, not a unit test.
"""

from pathlib import Path

import aido.prompts
from aido.web_search_backends import _FOUNDRY_SEARCH_SYSTEM

_PROMPTS_DIR = Path(aido.prompts.__file__).parent

# Every compressing summarizer must carry the preservation directive.
_SUMMARIZER_PROMPT_FILES = [
    "scratchpad_summarize.md",
    "cap_report_summarize.md",
    "summarize_history.md",
]


class TestSummarizerPreservesSpecifics:
    def test_prompt_files_exist(self):
        for name in _SUMMARIZER_PROMPT_FILES:
            assert (_PROMPTS_DIR / name).is_file(), name

    def test_each_summarizer_prompt_preserves_verbatim_identifiers(self):
        for name in _SUMMARIZER_PROMPT_FILES:
            text = (_PROMPTS_DIR / name).read_text(encoding="utf-8")
            assert "VERBATIM" in text, f"{name} lost the verbatim-preservation directive"
            # A concrete identifier example anchors the instruction for the model.
            assert "CLAUDE_CODE_ENABLE_TELEMETRY" in text or "gen_ai.usage" in text, name

    def test_each_summarizer_prompt_preserves_provenance(self):
        # scratchpad/cap/history must instruct keeping fetched-source URLs / not
        # downgrading verification status.
        for name in _SUMMARIZER_PROMPT_FILES:
            text = (_PROMPTS_DIR / name).read_text(encoding="utf-8").lower()
            assert ("fetched" in text) or ("verification" in text) or ("url" in text), name

    def test_decoupled_web_search_system_prompt_preserves_identifiers(self):
        assert "verbatim" in _FOUNDRY_SEARCH_SYSTEM.lower()
        assert "CLAUDE_CODE_ENABLE_TELEMETRY" in _FOUNDRY_SEARCH_SYSTEM
