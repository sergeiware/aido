"""TASK-0 D-6: the Spec-Rigor reminder is a second scoped canonical/mirror family."""

from pathlib import Path

from aido.cli_doc_contract import check_ac_rigor_sync

AIDO_ROOT = Path(__file__).resolve().parents[2]
BUNDLED = AIDO_ROOT / "src/aido/_bundled_docs/procedures/task-authoring-standards.md"
CANONICAL = (
    "<!-- doc:ac-rigor:canonical:begin -->\n- one\n- two\n<!-- doc:ac-rigor:canonical:end -->\n"
)


def _doc(tmp_path: Path, body: str) -> tuple[Path, str]:
    doc = tmp_path / "plan.md"
    doc.write_text(body, encoding="utf-8")
    return doc, body


def test_a_mirror_matching_the_canonical_block_passes(tmp_path: Path):
    canonical = tmp_path / "task-authoring-standards.md"
    canonical.write_text(CANONICAL, encoding="utf-8")
    doc, raw = _doc(tmp_path, CANONICAL.replace("canonical", "mirror"))
    assert check_ac_rigor_sync(doc, raw, canonical_source=canonical) == []


def test_a_drifted_mirror_is_an_error(tmp_path: Path):
    canonical = tmp_path / "task-authoring-standards.md"
    canonical.write_text(CANONICAL, encoding="utf-8")
    doc, raw = _doc(tmp_path, CANONICAL.replace("canonical", "mirror").replace("two", "three"))
    findings = check_ac_rigor_sync(doc, raw, canonical_source=canonical)
    assert [f.severity for f in findings] == ["ERROR"]
    assert "ac-rigor" in findings[0].message and "diverges" in findings[0].message


def test_a_canonical_source_without_the_block_is_an_error(tmp_path: Path):
    canonical = tmp_path / "task-authoring-standards.md"
    canonical.write_text("no markers here\n", encoding="utf-8")
    doc, raw = _doc(tmp_path, CANONICAL.replace("canonical", "mirror"))
    findings = check_ac_rigor_sync(doc, raw, canonical_source=canonical)
    assert [f.severity for f in findings] == ["ERROR"]
    assert "no doc:ac-rigor:canonical block" in findings[0].message


def test_the_retired_aido_prefix_is_refused(tmp_path: Path):
    doc, raw = _doc(
        tmp_path, "<!-- aido:ac-rigor:mirror:begin -->\n- one\n<!-- aido:ac-rigor:mirror:end -->\n"
    )
    findings = check_ac_rigor_sync(doc, raw, canonical_source=BUNDLED)
    assert [f.severity for f in findings] == ["ERROR"]


def test_a_doc_without_a_mirror_is_not_checked(tmp_path: Path):
    doc, raw = _doc(tmp_path, "# plain doc\n")
    assert check_ac_rigor_sync(doc, raw, canonical_source=BUNDLED) == []


def test_the_bundled_procedure_carries_the_canonical_block():
    text = BUNDLED.read_text(encoding="utf-8")
    assert "<!-- doc:ac-rigor:canonical:begin -->" in text
    assert "<!-- doc:ac-rigor:canonical:end -->" in text
