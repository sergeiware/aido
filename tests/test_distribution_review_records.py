"""T-07R byte-bound distribution-review record checks."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import pytest
import yaml

from tests._upstream import has_upstream_commit, upstream_ai_harness

_MANIFEST = Path(__file__).parents[1] / "src" / "aido" / "_bundled_docs" / "vendor-manifest.yaml"
_PATHS = {
    "procedures/task-authoring-standards.md",
    "procedures/autonomous-completion-format.md",
    "procedures/claude-token-efficiency.md",
    "procedures/reasoning-checkpoints.md",
    "procedures/root-cause-and-fix.md",
    "procedures/task-batch-presentation-format.md",
    "procedures/ai-writing-anti-patterns.md",
}


def _manifest() -> dict:
    return yaml.safe_load(_MANIFEST.read_text(encoding="utf-8"))


def _record_is_stale(record: dict, *, oid: str, digest: str) -> bool:
    return record["upstream_oid"] != oid or record["raw_blob_sha256"] != digest


def test_distribution_review_records_are_complete_current_and_provisional():
    """Each record is a static, byte-bound attestation pinned to its own recorded
    OID — it is verified against that exact historical commit, never against
    ai-harness's live moving HEAD (that comparison is canonical-vendor
    freshness's job, T-04R, not this record-completeness check; a live-HEAD
    comparison would make this test fail every time an unrelated ai-harness
    commit lands, which is not what "stale" means for a byte-bound review).
    """
    manifest = _manifest()
    records = manifest["records"]

    assert manifest["review_set"]["status"] == "provisional-private"
    assert {record["source_path"] for record in records} == _PATHS

    upstream = upstream_ai_harness()
    if upstream is None:
        pytest.skip("no ai-harness checkout on this machine to verify recorded bytes against")

    for record in records:
        # Skip only on "this clone does not have the pinned commit"; a present commit
        # whose blob is missing or differs must still fail loudly below.
        if not has_upstream_commit(upstream, record["upstream_oid"]):
            pytest.skip(f"ai-harness clone lacks pinned commit {record['upstream_oid']}")
        show = subprocess.run(
            [
                "git",
                "-C",
                str(upstream),
                "show",
                f"{record['upstream_oid']}:docs/{record['source_path']}",
            ],
            check=False,
            capture_output=True,
        )
        assert show.returncode == 0, (
            f"{record['source_path']} is absent from pinned commit "
            f"{record['upstream_oid']}: {show.stderr.decode(errors='replace').strip()}"
        )
        blob = show.stdout
        digest = hashlib.sha256(blob).hexdigest()
        assert not _record_is_stale(record, oid=record["upstream_oid"], digest=digest)
        assert record["reviewer"] == "aido private-mode placeholder (not a human review)"
        assert record["date"] == "not-reviewed-private"
        assert record["license/provenance"] == "not-reviewed-private"
        assert record["privacy"] == "not-reviewed-private"
        assert record["secrets"] == "not-reviewed-private"
        assert record["third-party-text"] == "not-reviewed-private"
        assert record["verdict"] == "provisional-private"


def test_changed_oid_or_digest_makes_a_review_record_stale():
    record = _manifest()["records"][0]
    assert _record_is_stale(record, oid="0" * 40, digest=record["raw_blob_sha256"])
    assert _record_is_stale(record, oid=record["upstream_oid"], digest="0" * 64)
