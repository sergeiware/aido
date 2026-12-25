"""T-04R regression coverage for explicit canonical vendoring."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import yaml

from aido import canonical_vendor
from aido.canonical_resources import WRITING_PROCEDURE_PATHS, resolve_canonical
from aido.canonical_vendor import (
    _JINJA_RESOURCES,
    CanonicalVendorError,
    _resource_set_from_manifest,
    check_locked,
    freshness,
    update,
)

EXPECTED_D12_PATHS = (
    "procedures/task-authoring-standards.md",
    "procedures/autonomous-completion-format.md",
    "procedures/claude-token-efficiency.md",
    "procedures/reasoning-checkpoints.md",
    "procedures/root-cause-and-fix.md",
    "procedures/task-batch-presentation-format.md",
)
_FIXTURE_MANIFEST = "\n".join(
    [
        "# synthetic shared manifest",
        *[resource.source_path for resource in _JINJA_RESOURCES],
        "procedures/TEMPLATE.md",
        "procedures/STUB.md",
        *EXPECTED_D12_PATHS,
        "research/prompts/TEMPLATE.md",
        "research/TEMPLATE.md",
        "test/STUB.md",
        "?social/TEMPLATE.md",
        "# trailing comment",
        "",
    ]
)
_EXPECTED_RESOURCE_SET = _resource_set_from_manifest(_FIXTURE_MANIFEST.encode())
EXPECTED_RESOURCES = _EXPECTED_RESOURCE_SET.all


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def vendor_layout(tmp_path, monkeypatch):
    projects = tmp_path / "projects"
    consumer = projects / "consumer"
    harness = projects / "ai-harness"
    (consumer / ".git").mkdir(parents=True)
    harness.mkdir(parents=True)
    _git(harness, "init", "-b", "main")
    _git(harness, "config", "user.email", "test@example.invalid")
    _git(harness, "config", "user.name", "Test")
    _write(harness / "docs" / "shared-canonical-manifest.share.txt", _FIXTURE_MANIFEST)
    for resource in EXPECTED_RESOURCES:
        if resource.source_path == "shared-canonical-manifest.share.txt":
            continue
        _write(harness / "docs" / resource.source_path, f"upstream {resource.source_path}\n")
    _git(harness, "add", ".")
    _git(harness, "commit", "-m", "canonical resources")
    oid = _git(harness, "rev-parse", "HEAD")

    bundle = tmp_path / "bundle"
    manifest = bundle / "vendor-manifest.yaml"
    records = []
    for path in EXPECTED_D12_PATHS:
        import hashlib

        raw = (harness / "docs" / path).read_bytes()
        records.append(
            {
                "source_path": path,
                "upstream_oid": oid,
                "raw_blob_sha256": hashlib.sha256(raw).hexdigest(),
                "reviewer": "reviewer",
                "date": "2026-07-22",
                "license/provenance": "internal",
                "privacy": "none",
                "secrets": "none",
                "third-party-text": "none",
                "verdict": "pass",
            }
        )
    _write(manifest, yaml.safe_dump({"review_set": {"status": "approved"}, "records": records}))
    _write(
        consumer / ".aido" / "config.yaml",
        "canonical_vendor_published: true\n"
        f"ai_harness_source:\n  mode: git-ref\n  repository: {harness}\n  ref: refs/heads/main\n",
    )
    monkeypatch.setenv("AIDO_PROJECT_ROOT", str(consumer))
    monkeypatch.setattr("aido.canonical_vendor._bundle_root", lambda: bundle)
    monkeypatch.setattr(
        "aido.canonical_vendor._lock_path", lambda: bundle / "canonical-vendor-lock.json"
    )
    monkeypatch.setattr("aido.canonical_vendor._manifest_path", lambda: manifest)
    return consumer, harness, bundle, manifest, oid


def test_update_preflights_all_jinja_then_exact_copies_and_writes_deterministic_lock(vendor_layout):
    consumer, _harness, bundle, _manifest, oid = vendor_layout

    first = update(start=consumer)
    first_lock = (bundle / "canonical-vendor-lock.json").read_bytes()
    second = update(start=consumer)

    assert first == second
    assert (bundle / "canonical-vendor-lock.json").read_bytes() == first_lock
    assert first["source"] == {
        "requested_ref": "refs/heads/main",
        "resolved_oid": oid,
        "revision_timestamp": first["source"]["revision_timestamp"],
    }
    assert len(first["resources"]) == 22
    for resource in EXPECTED_RESOURCES:
        expected = (
            _FIXTURE_MANIFEST
            if resource.source_path == "shared-canonical-manifest.share.txt"
            else f"upstream {resource.source_path}\n"
        )
        assert (bundle / resource.destination_path).read_text() == expected


def test_update_missing_one_jinja_leaves_all_destinations_untouched(vendor_layout):
    consumer, harness, bundle, _manifest, _oid = vendor_layout
    (bundle / "analysis").mkdir(parents=True)
    (bundle / "analysis" / "STUB.md.jinja").write_text("old\n")
    (harness / "docs" / _JINJA_RESOURCES[0].source_path).unlink()
    _git(harness, "add", "-A")
    _git(harness, "commit", "-m", "remove one")

    with pytest.raises(CanonicalVendorError, match="unavailable"):
        update(start=consumer)

    assert (bundle / "analysis" / "STUB.md.jinja").read_text() == "old\n"
    assert not (bundle / "canonical-vendor-lock.json").exists()


def test_failed_d12_gate_rejects_the_entire_five_file_set_without_copying(vendor_layout):
    consumer, _harness, bundle, manifest, _oid = vendor_layout
    data = yaml.safe_load(manifest.read_text())
    data["records"][0]["verdict"] = "fail"
    manifest.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(CanonicalVendorError, match="stale or failed"):
        update(start=consumer)

    assert not any((bundle / path).exists() for path in EXPECTED_D12_PATHS)


def test_check_locked_compares_locked_oid_raw_blobs_manifest_and_vendored_bytes(vendor_layout):
    consumer, _harness, bundle, _manifest, _oid = vendor_layout
    update(start=consumer)
    check_locked(start=consumer)
    (bundle / "analysis" / "STUB.md.jinja").write_text("changed\n")

    with pytest.raises(CanonicalVendorError, match="--- locked:analysis/STUB.md.jinja"):
        check_locked(start=consumer)


def test_check_locked_never_resolves_moving_ref(vendor_layout, monkeypatch):
    consumer, _harness, _bundle, _manifest, _oid = vendor_layout
    update(start=consumer)
    original = __import__("aido.canonical_vendor", fromlist=["_resolve_commit"])._resolve_commit
    monkeypatch.setattr(
        "aido.canonical_vendor._resolve_commit",
        lambda *_args, **_kwargs: pytest.fail("check --locked resolved a moving ref"),
    )
    check_locked(start=consumer)
    assert original is not None


@pytest.mark.parametrize(
    "replacement, expected",
    [
        (lambda _harness, _oid: "refs/heads/main", "full object ID"),
        (lambda _harness, _oid: "--upload-pack=evil", "full object ID"),
        (lambda _harness, oid: oid[:12], "full object ID"),
        (
            lambda harness, _oid: _git(harness, "rev-parse", "HEAD^{tree}"),
            "locally available commit",
        ),
    ],
)
def test_locked_check_rejects_nonimmutable_or_noncommit_oid(vendor_layout, replacement, expected):
    consumer, harness, bundle, _manifest, oid = vendor_layout
    update(start=consumer)
    lock = json.loads((bundle / "canonical-vendor-lock.json").read_text())
    lock["source"]["resolved_oid"] = replacement(harness, oid)
    (bundle / "canonical-vendor-lock.json").write_text(json.dumps(lock))

    with pytest.raises(CanonicalVendorError, match=expected):
        check_locked(start=consumer)


def test_locked_check_rejects_bogus_commit_timestamp(vendor_layout):
    consumer, _harness, bundle, _manifest, _oid = vendor_layout
    update(start=consumer)
    lock = json.loads((bundle / "canonical-vendor-lock.json").read_text())
    lock["source"]["revision_timestamp"] = "not-a-timestamp"
    (bundle / "canonical-vendor-lock.json").write_text(json.dumps(lock))

    with pytest.raises(CanonicalVendorError, match="revision_timestamp"):
        check_locked(start=consumer)


def test_freshness_resolves_moving_ref_reports_drift_and_never_writes(vendor_layout):
    consumer, harness, bundle, _manifest, _oid = vendor_layout
    update(start=consumer)
    before = {path: (bundle / path).read_bytes() for path in EXPECTED_D12_PATHS}
    _write(harness / "docs" / "analysis" / "STUB.md.jinja", "new upstream\n")
    _git(harness, "add", ".")
    _git(harness, "commit", "-m", "new main")

    assert freshness(start=consumer, ref="refs/heads/main") is True
    assert {path: (bundle / path).read_bytes() for path in EXPECTED_D12_PATHS} == before


def test_freshness_ignores_unrelated_upstream_commit(vendor_layout):
    consumer, harness, _bundle, _manifest, _oid = vendor_layout
    update(start=consumer)
    _write(harness / "README.md", "unrelated\n")
    _git(harness, "add", ".")
    _git(harness, "commit", "-m", "unrelated")

    assert freshness(start=consumer, ref="refs/heads/main") is False


def test_published_unchanged_d12_re_stamps_stale_oid_without_new_review(vendor_layout):
    consumer, harness, bundle, manifest, _oid = vendor_layout
    update(start=consumer)
    _write(harness / "docs" / "analysis" / "STUB.md.jinja", "new upstream\n")
    _git(harness, "add", ".")
    _git(harness, "commit", "-m", "change jinja")
    new_oid = _git(harness, "rev-parse", "HEAD")

    assert freshness(start=consumer, ref="refs/heads/main") is True
    update(start=consumer)
    assert (bundle / "analysis" / "STUB.md.jinja").read_text() == "new upstream\n"
    records = yaml.safe_load(manifest.read_text())
    assert {record["upstream_oid"] for record in records["records"]} == {new_oid}


def test_private_no_prior_review_writes_provisional_records(vendor_layout):
    consumer, _harness, bundle, manifest, oid = vendor_layout
    _write(
        consumer / ".aido" / "config.yaml",
        yaml.safe_dump(
            {
                "canonical_vendor_published": False,
                "ai_harness_source": {
                    "mode": "git-ref",
                    "repository": str(_harness),
                    "ref": "refs/heads/main",
                },
            }
        ),
    )
    _write(manifest, yaml.safe_dump({"review_set": {"status": "missing"}, "records": []}))

    update(start=consumer)

    recorded = yaml.safe_load(manifest.read_text())
    assert recorded["review_set"]["status"] == "provisional-private"
    assert len(recorded["records"]) == len(EXPECTED_D12_PATHS)
    assert {record["upstream_oid"] for record in recorded["records"]} == {oid}
    assert {record["verdict"] for record in recorded["records"]} == {"provisional-private"}
    assert all("not a human review" in record["reviewer"] for record in recorded["records"])
    assert all((bundle / path).exists() for path in EXPECTED_D12_PATHS)


def test_published_no_prior_review_still_fails(vendor_layout):
    consumer, _harness, _bundle, manifest, _oid = vendor_layout
    _write(manifest, yaml.safe_dump({"review_set": {"status": "missing"}, "records": []}))

    with pytest.raises(CanonicalVendorError, match="absent, incomplete, stale, or failed"):
        update(start=consumer)


def test_private_provisional_records_fail_after_publication(vendor_layout):
    consumer, harness, _bundle, manifest, _oid = vendor_layout
    _write(
        consumer / ".aido" / "config.yaml",
        yaml.safe_dump(
            {
                "canonical_vendor_published": False,
                "ai_harness_source": {
                    "mode": "git-ref",
                    "repository": str(harness),
                    "ref": "refs/heads/main",
                },
            }
        ),
    )
    _write(manifest, yaml.safe_dump({"review_set": {"status": "missing"}, "records": []}))
    update(start=consumer)
    _write(
        consumer / ".aido" / "config.yaml",
        yaml.safe_dump(
            {
                "canonical_vendor_published": True,
                "ai_harness_source": {
                    "mode": "git-ref",
                    "repository": str(harness),
                    "ref": "refs/heads/main",
                },
            }
        ),
    )

    with pytest.raises(CanonicalVendorError, match="absent, incomplete, stale, or failed"):
        check_locked(start=consumer)


def test_d12_byte_drift_requires_review_before_update(vendor_layout):
    consumer, harness, bundle, _manifest, _oid = vendor_layout
    update(start=consumer)
    original = (bundle / EXPECTED_D12_PATHS[0]).read_bytes()
    _write(harness / "docs" / EXPECTED_D12_PATHS[0], "changed reviewed procedure\n")
    _git(harness, "add", ".")
    _git(harness, "commit", "-m", "change d12")

    assert freshness(start=consumer, ref="refs/heads/main") is True
    with pytest.raises(CanonicalVendorError, match="stale or failed"):
        update(start=consumer)
    assert (bundle / EXPECTED_D12_PATHS[0]).read_bytes() == original


def test_private_d12_byte_drift_after_real_review_requires_new_review(vendor_layout):
    consumer, harness, _bundle, _manifest, _oid = vendor_layout
    update(start=consumer)
    _write(
        consumer / ".aido" / "config.yaml",
        yaml.safe_dump(
            {
                "canonical_vendor_published": False,
                "ai_harness_source": {
                    "mode": "git-ref",
                    "repository": str(harness),
                    "ref": "refs/heads/main",
                },
            }
        ),
    )
    _write(harness / "docs" / EXPECTED_D12_PATHS[0], "changed reviewed procedure\n")
    _git(harness, "add", ".")
    _git(harness, "commit", "-m", "change d12")

    with pytest.raises(CanonicalVendorError, match="stale or failed"):
        update(start=consumer)


@pytest.mark.parametrize(
    "prepare, expected",
    [
        (lambda _bundle, _harness: None, "cannot resolve moving ref"),
        (
            lambda bundle, _harness: (bundle / "canonical-vendor-lock.json").unlink(),
            "required lock datum canonical-vendor-lock.json",
        ),
        (
            lambda _bundle, harness: _git(harness, "gc", "--prune=now"),
            "locally available commit",
        ),
    ],
)
def test_freshness_names_ref_lock_datum_or_missing_source_object(vendor_layout, prepare, expected):
    consumer, harness, bundle, _manifest, _oid = vendor_layout
    update(start=consumer)
    prepare(bundle, harness)
    ref = "not-a-ref" if expected == "cannot resolve moving ref" else "refs/heads/main"
    if expected == "locally available commit":
        lock = json.loads((bundle / "canonical-vendor-lock.json").read_text())
        lock["source"]["resolved_oid"] = "0" * 40
        (bundle / "canonical-vendor-lock.json").write_text(json.dumps(lock))
    with pytest.raises(CanonicalVendorError, match=expected):
        freshness(start=consumer, ref=ref)


def test_release_commands_refuse_runtime_working_tree_source(vendor_layout):
    consumer, harness, _bundle, _manifest, _oid = vendor_layout
    _write(
        consumer / ".aido" / "config.yaml",
        "ai_harness_source:\n  mode: working-tree\n  path: " + str(harness) + "\n",
    )
    with pytest.raises(CanonicalVendorError, match="ambiguous release source state"):
        update(start=consumer)
    with pytest.raises(CanonicalVendorError, match="ambiguous release source state"):
        check_locked(start=consumer)


def test_runtime_resolution_does_not_invoke_vendor_or_write_git_or_package(
    vendor_layout, monkeypatch
):
    consumer, harness, bundle, _manifest, _oid = vendor_layout
    _write(
        consumer / ".aido" / "config.yaml",
        "ai_harness_source:\n  mode: working-tree\n  path: " + str(harness) + "\n",
    )
    before = bundle.stat().st_mtime_ns
    monkeypatch.setattr(
        "aido.canonical_vendor.update", lambda: pytest.fail("runtime invoked update")
    )
    monkeypatch.setattr(
        "aido.canonical_resources._git_command",
        lambda *_args, **_kwargs: pytest.fail("working-tree resolution touched Git"),
    )
    monkeypatch.setattr(
        Path, "write_bytes", lambda *_args: pytest.fail("runtime wrote package bytes")
    )

    resolved = resolve_canonical("analysis/STUB.md.jinja", start=consumer)

    assert resolved.read_text() == "upstream analysis/STUB.md.jinja\n"
    assert bundle.stat().st_mtime_ns == before


def _use_private_vendor(consumer: Path, harness: Path) -> None:
    _write(
        consumer / ".aido" / "config.yaml",
        yaml.safe_dump(
            {
                "canonical_vendor_published": False,
                "ai_harness_source": {
                    "mode": "git-ref",
                    "repository": str(harness),
                    "ref": "refs/heads/main",
                },
            }
        ),
    )


def test_d12_paths_derives_from_shared_manifest_not_hardcoded_literal(vendor_layout):
    consumer, harness, bundle, _manifest, _oid = vendor_layout
    added = "procedures/derived-from-manifest.md"
    _write(harness / "docs" / added, "new procedure\n")
    manifest_path = harness / "docs" / "shared-canonical-manifest.share.txt"
    manifest_path.write_text(manifest_path.read_text() + f"{added}\n", encoding="utf-8")
    _git(harness, "add", ".")
    _git(harness, "commit", "-m", "add procedure to manifest")
    _use_private_vendor(consumer, harness)

    update(start=consumer)

    assert (bundle / added).read_text() == "new procedure\n"


def test_manifest_read_at_same_resolved_commit_as_vendored_content(vendor_layout):
    consumer, harness, bundle, _manifest, first_oid = vendor_layout
    added = "procedures/second-commit.md"
    _write(harness / "docs" / added, "second commit content\n")
    manifest_path = harness / "docs" / "shared-canonical-manifest.share.txt"
    manifest_path.write_text(manifest_path.read_text() + f"{added}\n", encoding="utf-8")
    _git(harness, "add", ".")
    _git(harness, "commit", "-m", "change manifest and content together")
    second_oid = _git(harness, "rev-parse", "HEAD")
    _use_private_vendor(consumer, harness)

    payload = update(start=consumer)

    assert payload["source"]["resolved_oid"] == second_oid != first_oid
    assert (bundle / added).read_text() == "second commit content\n"


def test_root_cause_and_fix_present_in_both_manifest_and_derived_d12_paths(vendor_layout):
    _consumer, harness, _bundle, _manifest, _oid = vendor_layout
    raw = (harness / "docs" / "shared-canonical-manifest.share.txt").read_bytes()

    assert b"procedures/root-cause-and-fix.md\n" in raw
    assert "procedures/root-cause-and-fix.md" in _resource_set_from_manifest(raw).d12_paths


def test_classification_predicates_are_deterministic_and_exhaustive(vendor_layout):
    _consumer, harness, _bundle, _manifest, _oid = vendor_layout
    resources = _resource_set_from_manifest(
        (harness / "docs" / "shared-canonical-manifest.share.txt").read_bytes()
    )

    assert resources.d12_paths == EXPECTED_D12_PATHS
    assert len(resources.jinja) == 14
    assert resources.prompts[0].source_path == "research/prompts/TEMPLATE.md"
    vendored = {resource.source_path for resource in resources.all}
    assert {
        "procedures/TEMPLATE.md",
        "procedures/STUB.md",
        "research/TEMPLATE.md",
        "test/STUB.md",
    }.isdisjoint(vendored)


def test_update_fails_when_resolved_manifest_is_missing(vendor_layout):
    consumer, harness, _bundle, _manifest, _oid = vendor_layout
    (harness / "docs" / "shared-canonical-manifest.share.txt").unlink()
    _git(harness, "add", "-A")
    _git(harness, "commit", "-m", "remove manifest")

    with pytest.raises(CanonicalVendorError, match="shared-canonical-manifest.share.txt"):
        update(start=consumer)


def test_manifest_comments_blanks_and_conditional_entries_are_noops():
    resources = _resource_set_from_manifest(
        b"\n# comment\n?procedures/conditional.md\nprocedures/kept.md # inline\n"
    )

    assert resources.d12_paths == ("procedures/kept.md",)


def test_compatibility_exports_match_current_bundled_manifest_on_disk():
    bundle = Path(canonical_vendor.__file__).parent / "_bundled_docs"
    bundled_manifest = (bundle / "shared-canonical-manifest.txt").read_bytes()
    bundled_writing = tuple(path for path in WRITING_PROCEDURE_PATHS if (bundle / path).is_file())

    assert (
        _resource_set_from_manifest(bundled_manifest).d12_paths + bundled_writing
        == canonical_vendor._D12_PATHS
    )


def test_update_from_linked_worktree_writes_worktree_and_leaves_main_tree_clean(
    tmp_path, monkeypatch
):
    projects = tmp_path / "projects"
    harness = projects / "ai-harness"
    harness.mkdir(parents=True)
    _git(harness, "init", "-b", "main")
    _git(harness, "config", "user.email", "test@example.invalid")
    _git(harness, "config", "user.name", "Test")
    _write(harness / "docs" / "shared-canonical-manifest.share.txt", _FIXTURE_MANIFEST)
    for resource in EXPECTED_RESOURCES:
        if resource.source_path == "shared-canonical-manifest.share.txt":
            continue
        _write(harness / "docs" / resource.source_path, f"v2 {resource.source_path}\n")
    _git(harness, "add", ".")
    _git(harness, "commit", "-m", "v2 canonical resources")
    expected_oid = _git(harness, "rev-parse", "HEAD")

    main_aido = projects / "aido"
    main_aido.mkdir(parents=True)
    _git(main_aido, "init", "-b", "main")
    _git(main_aido, "config", "user.email", "test@example.invalid")
    _git(main_aido, "config", "user.name", "Test")
    _write(main_aido / ".gitignore", ".worktrees/\n")
    _write(main_aido / "src" / "aido" / "canonical_vendor.py", "# stub\n")
    _write(
        main_aido / "src" / "aido" / "_bundled_docs" / "canonical-vendor-lock.json",
        '{"format": 1, "source": {"resolved_oid": "old"}}\n',
    )
    _write(
        main_aido / ".aido" / "config.yaml",
        yaml.safe_dump(
            {
                "canonical_vendor_published": False,
                "ai_harness_source": {
                    "mode": "git-ref",
                    "repository": str(harness),
                    "ref": "refs/heads/main",
                },
            }
        ),
    )
    _git(main_aido, "add", ".")
    _git(main_aido, "commit", "-m", "init aido checkout")

    (main_aido / ".git" / "info" / "exclude").write_text(".worktrees/\n", encoding="utf-8")
    worktree_aido = main_aido / ".worktrees" / "wt-vendor"
    _git(main_aido, "worktree", "add", "-b", "wt/vendor-test", str(worktree_aido))

    main_lock_before = (
        main_aido / "src" / "aido" / "_bundled_docs" / "canonical-vendor-lock.json"
    ).read_bytes()

    monkeypatch.delenv("AIDO_PROJECT_ROOT", raising=False)
    monkeypatch.setattr(
        canonical_vendor, "__file__", str(main_aido / "src" / "aido" / "canonical_vendor.py")
    )
    monkeypatch.chdir(worktree_aido)

    payload = update()

    assert payload["source"]["resolved_oid"] == expected_oid
    wt_lock = json.loads(
        (worktree_aido / "src" / "aido" / "_bundled_docs" / "canonical-vendor-lock.json").read_text(
            encoding="utf-8"
        )
    )
    assert wt_lock["source"]["resolved_oid"] == expected_oid
    assert (
        worktree_aido / "src" / "aido" / "_bundled_docs" / "analysis" / "STUB.md.jinja"
    ).read_text(encoding="utf-8") == "v2 analysis/STUB.md.jinja\n"
    assert (
        main_aido / "src" / "aido" / "_bundled_docs" / "canonical-vendor-lock.json"
    ).read_bytes() == main_lock_before
    assert _git(main_aido, "status", "--porcelain") == ""


def test_update_outside_aido_checkout_fails_loudly_without_touching_package_tree(
    tmp_path, monkeypatch
):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    fake_pkg = tmp_path / "editable-main" / "src" / "aido"
    _write(fake_pkg / "canonical_vendor.py", "# stub\n")
    _write(fake_pkg / "_bundled_docs" / "canonical-vendor-lock.json", '{"old": true}\n')
    before = (fake_pkg / "_bundled_docs" / "canonical-vendor-lock.json").read_bytes()

    monkeypatch.delenv("AIDO_PROJECT_ROOT", raising=False)
    monkeypatch.setattr(canonical_vendor, "__file__", str(fake_pkg / "canonical_vendor.py"))
    monkeypatch.chdir(outside)

    with pytest.raises(CanonicalVendorError) as excinfo:
        update()

    msg = str(excinfo.value)
    assert "canonical-vendor-lock.json" in msg
    assert str(outside.resolve()) in msg
    assert str((tmp_path / "editable-main").resolve()) in msg
    assert (fake_pkg / "_bundled_docs" / "canonical-vendor-lock.json").read_bytes() == before
