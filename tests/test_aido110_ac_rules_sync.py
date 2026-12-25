"""AC-rules inline reminder ⇄ canonical-resource sync tests."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from aido import cli_doc_contract
from aido.canonical_resources import CanonicalResourceError, ResolvedCanonical
from aido.cli_doc_contract import (
    _extract_marked_block,
    _normalize_rules,
    _validate_one,
    check_ac_rules_sync,
    check_bugfix_rules_sync,
    cmd_stub_create,
    cmd_validate_doc,
)

_RULES = (
    "- Every AC is independently testable — a test can fail if only this AC is violated.\n"
    '- Every AC is falsifiable — "works correctly" is not an AC.\n'
    "- Phrase every AC with EARS keywords: `When <trigger>, the system shall <response>` "
    "(event-driven); `While <state>` / `Where <feature>` (state-driven / optional); "
    "`If <condition>, then the system shall <response>` (unwanted-behavior / failure path).\n"
    "- At least one failure-path AC — EARS `If <condition>, then the system shall …` — per "
    "public function changed.\n"
    "- Replacement/refactor tasks: inventory the existing behaviors, then a parity AC for each "
    "(preserved, or intentionally dropped + reason).\n"
)

_BUGFIX_RULES = (
    "1. No production edit before a reproduced failure and root-cause evidence.\n"
    "2. No production edit before a regression test fails, for the expected reason, on the unfixed code.\n"
    "3. The frozen regression test is not modified during the fix phase — changing it means the workflow returns to gate 2.\n"
    "4. No completion claim without fresh focused **and** repository-level verification (never trust an unrun or stale test result).\n"
    "5. If the bug cannot be reproduced, report that state and gather more evidence — never guess a patch against an unreproduced defect.\n"
    "6. After roughly three failed fix attempts, stop patching and return to root-cause — repeated failure usually means the causal model is wrong, not that the next attempt will land.\n"
    "7. No regression test may be tautological or mock the exact boundary the bug lives on — it must assert the real behavioral contract (a positive change **and**, where the defect is a contract violation, a negative constraint) and exercise a real boundary (parser, subprocess, filesystem, protocol fixture, live CLI) wherever the defect is boundary-dependent.\n"
    "8. No workaround substitutes for the confirmed causal fix — no compatibility shim, feature flag, silently widened permission, suppressed/skipped check, or disabled test. If the root cause can't be addressed directly, stop and report; don't paper over it.\n"
)


def _canonical_doc(rules: str = _RULES) -> str:
    prefix = "doc:"
    return (
        "# AC Writing Practices\n\n"
        f"<!-- {prefix}ac-rules:canonical:begin -->\n{rules}"
        f"<!-- {prefix}ac-rules:canonical:end -->\n"
    )


def _template_doc(rules: str = _RULES) -> str:
    prefix = "doc:"
    return (
        "---\ncategory: plan\n---\n\n"
        f"<!-- {prefix}ac-rules:mirror:begin -->\n{rules}"
        f"<!-- {prefix}ac-rules:mirror:end -->\n"
    )


def _resolved(tmp_path: Path, content: str) -> ResolvedCanonical:
    path = tmp_path / "canonical.md"
    path.write_text(content, encoding="utf-8")
    return ResolvedCanonical(path, "ai-harness", "procedures/task-authoring-standards.md")


def _bugfix_canonical_doc(rules: str = _BUGFIX_RULES) -> str:
    prefix = "doc:"
    return (
        "# Root-Cause Analysis and Robust Bug-Fix Procedure\n\n"
        f"<!-- {prefix}bugfix-rules:canonical:begin -->\n{rules}"
        f"<!-- {prefix}bugfix-rules:canonical:end -->\n"
    )


def _bugfix_skill_doc(rules: str = _BUGFIX_RULES) -> str:
    prefix = "doc:"
    return (
        "---\nname: bug-fix\n---\n\n"
        f"<!-- {prefix}bugfix-rules:mirror:begin -->\n{rules}"
        f"<!-- {prefix}bugfix-rules:mirror:end -->\n"
    )


def _resolved_bugfix(tmp_path: Path, content: str) -> ResolvedCanonical:
    path = tmp_path / "canonical.md"
    path.write_text(content, encoding="utf-8")
    return ResolvedCanonical(path, "ai-harness", "procedures/root-cause-and-fix.md")


class TestMarkerForms:
    def test_extracts_doc_markers(self):
        assert _extract_marked_block(_canonical_doc(), "canonical").strip() == _RULES.strip()

    def test_rejects_retired_marker_prefix(self):
        legacy_marker = "aido:" + "ac-rules"
        text = (
            f"<!-- {legacy_marker}:mirror:begin -->\n{_RULES}<!-- {legacy_marker}:mirror:end -->\n"
        )
        assert _extract_marked_block(text, "mirror") is None

    def test_normalizes_doc_marker_block(self):
        mixed = (
            "<!-- doc:ac-rules:mirror:begin -->\n  - one\n\n- two\n<!-- doc:ac-rules:mirror:end -->"
        )
        assert _normalize_rules(_extract_marked_block(mixed, "mirror") or "") == ["- one", "- two"]


class TestCheckAcRulesSync:
    def test_isolated_scaffold_validates_against_the_stub_creation_source(
        self, tmp_path, monkeypatch
    ):
        """A scaffold outside a repository must validate cleanly in the CLI environment."""
        monkeypatch.setenv("AIDO_PROJECT_ROOT", str(Path.cwd()))
        target = tmp_path / "spec.md"

        assert (
            cmd_stub_create(
                argparse.Namespace(
                    path=str(target),
                    kind="spec",
                    title="Isolated scaffold",
                    task="TEST-1",
                    jira=None,
                    force=False,
                )
            )
            == 0
        )

        assert cmd_validate_doc(argparse.Namespace(path=str(target), strict=False)) == 0

    def test_noop_without_mirror_does_not_resolve_canonical(self, tmp_path, monkeypatch):
        def unexpected(*args, **kwargs):
            raise AssertionError("resolver must not be called")

        monkeypatch.setattr("aido.cli_doc_contract.resolve_canonical", unexpected)
        assert check_ac_rules_sync(tmp_path / "plain.md", "---\ncategory: plan\n---\n") == []

    def test_uses_resolver_not_nearest_local_practices_file(self, tmp_path, monkeypatch):
        local = tmp_path / "docs" / "procedures"
        local.mkdir(parents=True)
        (local / "task-authoring-standards.md").write_text(
            _canonical_doc("- local\n"), encoding="utf-8"
        )
        template = tmp_path / "docs" / "plans" / "TEMPLATE.md"
        template.parent.mkdir(parents=True, exist_ok=True)
        raw = _template_doc()
        template.write_text(raw, encoding="utf-8")
        selected = _resolved(tmp_path, _canonical_doc())
        monkeypatch.setattr(
            "aido.cli_doc_contract.resolve_canonical", lambda *args, **kwargs: selected
        )

        assert check_ac_rules_sync(template, raw) == []

    def test_missing_canonical_is_error_inside_repo(self, tmp_path, monkeypatch):
        subprocess.run(["git", "init", str(tmp_path)], check=True, capture_output=True)
        monkeypatch.setattr(
            "aido.cli_doc_contract.resolve_canonical",
            lambda *args, **kwargs: (_ for _ in ()).throw(CanonicalResourceError("missing")),
        )
        finding = check_ac_rules_sync(tmp_path / "doc.md", _template_doc())[0]
        assert finding.severity == "ERROR"
        assert "task-authoring-standards.md was found" in finding.message

    def test_missing_canonical_is_warning_for_isolated_document(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "aido.cli_doc_contract.resolve_canonical",
            lambda *args, **kwargs: (_ for _ in ()).throw(CanonicalResourceError("missing")),
        )
        finding = check_ac_rules_sync(tmp_path / "doc.md", _template_doc())[0]
        assert finding.severity == "WARNING"

    def test_missing_canonical_marker_is_named_error(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "aido.cli_doc_contract.resolve_canonical",
            lambda *args, **kwargs: _resolved(tmp_path, "# no block\n"),
        )
        finding = check_ac_rules_sync(tmp_path / "doc.md", _template_doc())[0]
        assert finding.severity == "ERROR"
        assert "procedures/task-authoring-standards.md" in finding.message

    def test_divergence_is_named_error(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "aido.cli_doc_contract.resolve_canonical",
            lambda *args, **kwargs: _resolved(tmp_path, _canonical_doc()),
        )
        finding = check_ac_rules_sync(tmp_path / "doc.md", _template_doc(_RULES + "- extra\n"))[0]
        assert finding.severity == "ERROR"
        assert "diverges" in finding.message
        assert "procedures/task-authoring-standards.md" in finding.message

    def test_legacy_mirror_is_error_after_grace_removal(self, tmp_path, monkeypatch):
        assert not hasattr(cli_doc_contract, "_LEGACY_AC_RULES_CANONICAL_V1")
        monkeypatch.setattr(
            "aido.cli_doc_contract.resolve_canonical",
            lambda *args, **kwargs: _resolved(tmp_path, _canonical_doc("- corrected rule\n")),
        )

        findings = check_ac_rules_sync(tmp_path / "doc.md", _template_doc(_RULES))

        assert len(findings) == 1
        assert findings[0].severity == "ERROR"
        assert "diverges" in findings[0].message
        assert "procedures/task-authoring-standards.md" in findings[0].message

    def test_current_canonical_mirror_has_no_findings(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "aido.cli_doc_contract.resolve_canonical",
            lambda *args, **kwargs: _resolved(tmp_path, _canonical_doc()),
        )

        assert check_ac_rules_sync(tmp_path / "doc.md", _template_doc()) == []

    def test_unknown_mirror_is_error(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "aido.cli_doc_contract.resolve_canonical",
            lambda *args, **kwargs: _resolved(tmp_path, _canonical_doc("- corrected rule\n")),
        )

        findings = check_ac_rules_sync(tmp_path / "doc.md", _template_doc("- unrelated rule\n"))

        assert len(findings) == 1
        assert findings[0].severity == "ERROR"
        assert "diverges" in findings[0].message

    def test_doc_block_uses_normalized_comparison(self, tmp_path, monkeypatch):
        canonical = _canonical_doc("  - one\n\n- two\n")
        raw = "<!-- doc:ac-rules:mirror:begin -->\n- one\n- two\n<!-- doc:ac-rules:mirror:end -->\n"
        monkeypatch.setattr(
            "aido.cli_doc_contract.resolve_canonical",
            lambda *args, **kwargs: _resolved(tmp_path, canonical),
        )
        assert check_ac_rules_sync(tmp_path / "doc.md", raw) == []


class TestCheckBugfixRulesSync:
    def test_noop_without_mirror_does_not_resolve_canonical(self, tmp_path, monkeypatch):
        def unexpected(*args, **kwargs):
            raise AssertionError("resolver must not be called")

        monkeypatch.setattr("aido.cli_doc_contract.resolve_canonical", unexpected)
        assert check_bugfix_rules_sync(tmp_path / "plain.md", "---\nname: bug-fix\n---\n") == []

    def test_missing_canonical_is_error_inside_repo(self, tmp_path, monkeypatch):
        subprocess.run(["git", "init", str(tmp_path)], check=True, capture_output=True)
        monkeypatch.setattr(
            "aido.cli_doc_contract.resolve_canonical",
            lambda *args, **kwargs: (_ for _ in ()).throw(CanonicalResourceError("missing")),
        )
        finding = check_bugfix_rules_sync(tmp_path / "doc.md", _bugfix_skill_doc())[0]
        assert finding.severity == "ERROR"
        assert "root-cause-and-fix.md was found" in finding.message

    def test_missing_canonical_is_warning_for_isolated_document(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "aido.cli_doc_contract.resolve_canonical",
            lambda *args, **kwargs: (_ for _ in ()).throw(CanonicalResourceError("missing")),
        )
        finding = check_bugfix_rules_sync(tmp_path / "doc.md", _bugfix_skill_doc())[0]
        assert finding.severity == "WARNING"

    def test_missing_canonical_marker_is_named_error(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "aido.cli_doc_contract.resolve_canonical",
            lambda *args, **kwargs: _resolved_bugfix(tmp_path, "# no block\n"),
        )
        finding = check_bugfix_rules_sync(tmp_path / "doc.md", _bugfix_skill_doc())[0]
        assert finding.severity == "ERROR"
        assert "procedures/root-cause-and-fix.md" in finding.message

    def test_divergence_is_named_error(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "aido.cli_doc_contract.resolve_canonical",
            lambda *args, **kwargs: _resolved_bugfix(tmp_path, _bugfix_canonical_doc()),
        )
        finding = check_bugfix_rules_sync(
            tmp_path / "doc.md", _bugfix_skill_doc(_BUGFIX_RULES + "9. Extra gate.\n")
        )[0]
        assert finding.severity == "ERROR"
        assert "diverges" in finding.message
        assert "procedures/root-cause-and-fix.md" in finding.message

    def test_ac_legacy_text_does_not_get_grace_for_bugfix_rules(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "aido.cli_doc_contract.resolve_canonical",
            lambda *args, **kwargs: _resolved_bugfix(tmp_path, _bugfix_canonical_doc()),
        )

        findings = check_bugfix_rules_sync(tmp_path / "doc.md", _bugfix_skill_doc(_RULES))

        assert len(findings) == 1
        assert findings[0].severity == "ERROR"
        assert "diverges" in findings[0].message

    def test_doc_block_uses_normalized_comparison(self, tmp_path, monkeypatch):
        canonical = _bugfix_canonical_doc("  1. one\n\n2. two\n")
        raw = (
            "<!-- doc:bugfix-rules:mirror:begin -->\n1. one\n2. two\n"
            "<!-- doc:bugfix-rules:mirror:end -->\n"
        )
        monkeypatch.setattr(
            "aido.cli_doc_contract.resolve_canonical",
            lambda *args, **kwargs: _resolved_bugfix(tmp_path, canonical),
        )
        assert check_bugfix_rules_sync(tmp_path / "doc.md", raw) == []


class TestCategorylessRulesFamilyValidation:
    def test_categoryless_bugfix_mirror_is_checked_when_synced(self, tmp_path, monkeypatch):
        skill = tmp_path / "SKILL.md"
        skill.write_text(_bugfix_skill_doc(), encoding="utf-8")
        monkeypatch.setattr(
            "aido.cli_doc_contract.resolve_canonical",
            lambda *args, **kwargs: _resolved_bugfix(tmp_path, _bugfix_canonical_doc()),
        )

        assert _validate_one(skill) == []

    def test_categoryless_bugfix_mirror_reports_divergence(self, tmp_path, monkeypatch):
        skill = tmp_path / "SKILL.md"
        skill.write_text(_bugfix_skill_doc(_BUGFIX_RULES + "9. Extra gate.\n"), encoding="utf-8")
        monkeypatch.setattr(
            "aido.cli_doc_contract.resolve_canonical",
            lambda *args, **kwargs: _resolved_bugfix(tmp_path, _bugfix_canonical_doc()),
        )

        findings = _validate_one(skill)

        assert len(findings) == 1
        assert findings[0].severity == "ERROR"
        assert "diverges" in findings[0].message

    def test_categoryless_doc_without_mirror_remains_skipped(self, tmp_path, monkeypatch):
        skill = tmp_path / "SKILL.md"
        skill.write_text("---\nname: bug-fix\n---\n\n# Skill\n", encoding="utf-8")

        def unexpected(*args, **kwargs):
            raise AssertionError("resolver must not be called")

        monkeypatch.setattr("aido.cli_doc_contract.resolve_canonical", unexpected)
        assert _validate_one(skill) == []
