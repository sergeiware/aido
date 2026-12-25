"""TASK-0 T-08: retrofit mechanism (`aido citations reformat`, D10-c hybrid)."""

from __future__ import annotations

import argparse

import pytest

from aido.nodes import citation_format
from aido.nodes.citation_format import reformat_doc


class TestReformatDoc:
    def test_going_forward_doc_normalizes_and_validates_clean(self):
        text = "Claim A [VERIFIABLE][^1].\n\n## Sources\n\n[^1]: [T1](https://t1) — note\n"
        out, issues = reformat_doc(text)
        assert issues == []
        assert "[^1]: [T1](https://t1). note" in out

    def test_bullet_doc_with_mapper_becomes_clean(self):
        text = "Claim A [VERIFIABLE].\n\n## Sources\n\n- [T1](https://t1)\n- [T2](https://t2)\n"

        def stub_map(work: str) -> str:  # the D10-c semantic step, stubbed in test
            return work.replace("[VERIFIABLE].", "[VERIFIABLE][^1][^2].", 1)

        out, issues = reformat_doc(text, map_refs=stub_map)
        assert issues == []
        assert "[VERIFIABLE][^1][^2]." in out
        assert "[^1]: [T1](https://t1)." in out

    def test_idempotent(self):
        text = "Claim A [VERIFIABLE][^1].\n\n## Sources\n\n[^1]: [T1](https://t1) — note\n"
        once, _ = reformat_doc(text)
        twice, _ = reformat_doc(once)
        assert once == twice

    def test_failure_path_orphan_reported(self):
        text = "Claim A [VERIFIABLE][^9].\n\n## Sources\n\n[^1]: [T1](https://t1).\n"
        out, issues = reformat_doc(text)
        assert issues, "orphan ref must be reported, not silently converted"
        assert any("[^9]" in i or "orphan" in i for i in issues)

    def test_bullet_doc_without_mapper_reports_unmapped(self):
        # No semantic mapper -> defs become orphans -> reported (not silently 'converted').
        text = "Claim A [VERIFIABLE].\n\n## Sources\n\n- [T1](https://t1)\n"
        out, issues = reformat_doc(text)
        assert issues

    def test_uses_same_deterministic_core_as_t04(self):
        # No duplicate reformat logic: reformat_doc lives in the same module as the T-04
        # core and delegates to renumber_footnotes / check_doc_citation_integrity.
        assert reformat_doc.__module__ == citation_format.renumber_footnotes.__module__
        assert hasattr(citation_format, "check_doc_citation_integrity")


class TestCitationsReformatCLI:
    def _args(self, path, apply=False):
        return argparse.Namespace(path=str(path), apply=apply)

    def test_dry_run_clean_doc_exits_zero(self, tmp_path):
        from aido.cli_doc_contract import cmd_citations_reformat

        doc = tmp_path / "d.md"
        doc.write_text(
            "Claim [VERIFIABLE][^1].\n\n## Sources\n\n[^1]: [T](https://t).\n", encoding="utf-8"
        )
        assert cmd_citations_reformat(self._args(doc)) == 0

    def test_orphan_doc_exits_nonzero(self, tmp_path):
        from aido.cli_doc_contract import cmd_citations_reformat

        doc = tmp_path / "d.md"
        doc.write_text(
            "Claim [VERIFIABLE][^9].\n\n## Sources\n\n[^1]: [T](https://t).\n", encoding="utf-8"
        )
        assert cmd_citations_reformat(self._args(doc)) == 1

    def test_apply_writes_file(self, tmp_path):
        from aido.cli_doc_contract import cmd_citations_reformat

        doc = tmp_path / "d.md"
        doc.write_text(
            "Claim [VERIFIABLE][^1].\n\n## Sources\n\n[^1]: [T](https://t) — n\n", encoding="utf-8"
        )
        assert cmd_citations_reformat(self._args(doc, apply=True)) == 0
        assert "[^1]: [T](https://t). n" in doc.read_text(encoding="utf-8")

    def test_missing_file_exits_one(self, tmp_path):
        from aido.cli_doc_contract import cmd_citations_reformat

        assert cmd_citations_reformat(self._args(tmp_path / "nope.md")) == 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
