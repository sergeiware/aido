"""TASK-0 T-06 — aido registers its platform integration substrate domains (D-6).

Unit-level: verifies the DomainSpec construction (authority, RetentionSpec) and
the registration fan-out without a live substrate — ``register_domain`` is mocked,
so no schema is provisioned. Live provisioning is an admin-DSN bootstrap action
run at cutover (human-gated).
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from aido import substrate_domains as sd


def test_schema_for_table_maps_each_domain():
    assert sd.schema_for_table("experience_bank") == "aido"
    assert sd.schema_for_table("research_prompts") == "aido"
    assert sd.schema_for_table("runs") == "aido_obs"
    assert sd.schema_for_table("token_events") == "aido_obs"
    assert sd.schema_for_table("loop_events") == "loop"
    assert sd.schema_for_table("loop_runs") == "loop"
    # unknown / not-yet-assigned table → no schema (SQLite path passes None)
    assert sd.schema_for_table("not_a_real_table") is None


def test_table_sets_are_disjoint():
    # A table must belong to exactly one domain schema (no cross-domain ambiguity).
    assert not (sd.AIDO_TABLES & sd.AIDO_OBS_TABLES)
    assert not (sd.AIDO_TABLES & sd.LOOP_TABLES)
    assert not (sd.AIDO_OBS_TABLES & sd.LOOP_TABLES)


@pytest.mark.requires_platform_integration
def test_build_specs_authorities_and_retention():
    specs = dict(sd._build_specs())
    assert set(specs) == {"aido", "aido_obs", "loop", "analyzer"}

    assert specs["aido"].authority == "system-of-record"
    assert specs["aido"].retention is None

    obs = specs["aido_obs"]
    assert obs.authority == "derived"
    assert obs.source_kind == "aido_runs"
    # audit AD-1 (a): one storage-pressure RetentionSpec on the range-partitioned
    # progress_events table (migration 0012 partitions it via pg_partman). The former
    # phantom `log_lines` target was obviated by D-5→(b).
    assert obs.retention is not None
    assert obs.retention.partitioned_table == "aido_obs.progress_events"
    assert obs.retention.partition_key == "ts"
    assert obs.retention.retention_mode == "storage_pressure"

    assert specs["loop"].authority == "system-of-record"
    loop = specs["loop"]
    assert loop.retention is not None
    assert loop.retention.partitioned_table == "loop.loop_events"
    assert loop.retention.partition_key == "ts"
    assert loop.retention.retention_mode == "storage_pressure"
    assert loop.retention.archive_target == "gdrive-crypt:substrate/loop"
    assert loop.retention.archive_format == "parquet"
    assert loop.retention.manifest_table == "loop_archive_manifest"
    assert loop.retention.priority == 0
    # A RetentionSpec is a *persisted* policy descriptor, so platform integration takes only a
    # registered ``identifier@x.y.z`` reference here and rejects a raw callable
    # outright (persisting code or a pickle is not safe). Asserting `callable(...)`
    # would now assert the exact shape platform integration refuses to construct.
    assert loop.retention.distilled_projection == "projection:aido.loop.distilled_projection@1.0.0"


@pytest.mark.requires_platform_integration
def test_analyzer_relations_declare_only_required_crud_operations():
    relations = {
        relation.name: relation for relation in dict(sd._build_specs())["analyzer"].relations
    }

    assert set(relations) == {
        "analyzer_events",
        "analyzer_findings",
        "analyzer_recommendations",
        "analyzer_batch_state",
        "analyzer_labels",
        "analyzer_themes",
    }
    assert relations["analyzer_events"].operations == frozenset({"select", "insert"})
    assert relations["analyzer_findings"].operations == frozenset({"insert"})
    assert relations["analyzer_labels"].operations == frozenset({"select", "insert"})
    assert relations["analyzer_themes"].operations == frozenset({"select", "insert", "update"})
    assert relations["analyzer_themes"].update_columns == frozenset({"bd_epic_ref"})
    assert relations["analyzer_recommendations"].update_columns == frozenset(
        {
            "severity",
            "confidence",
            "priority_score",
            "occurrence_count",
            "corroborated",
            "last_seen",
            "updated_at",
            "triage_state",
            "bd_ref",
            "theme_id",
            "parent_id",
        }
    )


@pytest.mark.requires_platform_integration
def test_loop_distilled_projection_reference_resolves_to_aidos_backstop():
    # The reference is only meaningful if it resolves back to the real summary
    # backstop (TASK-0 AD-2(b)): the substrate must be able to run it before
    # dropping raw loop events. An identifier that resolved to nothing would still
    # satisfy the string assertion above.
    from importlib.metadata import entry_points

    from aido.aido_config import load_platform_settings
    from aido.loop_retention import distilled_projection

    reference = dict(sd._build_specs())[sd.SCHEMA_LOOP].retention.distilled_projection
    (entry,) = entry_points(
        group=load_platform_settings().retention_entry_point_group,
        name=reference.removeprefix("projection:"),
    )
    assert entry.load() is distilled_projection


@pytest.mark.requires_platform_integration
def test_loop_retention_archive_target_can_be_configured(monkeypatch):
    monkeypatch.setenv(sd.LOOP_ARCHIVE_TARGET_ENV, "b2-crypt:substrate/loop")
    loop = dict(sd._build_specs())[sd.SCHEMA_LOOP]
    assert loop.retention is not None
    assert loop.retention.archive_target == "b2-crypt:substrate/loop"


@pytest.mark.requires_platform_integration
def test_register_domains_registers_each_domain():
    calls = []

    def _fake_register(domain, spec):
        calls.append((domain, spec))
        return f"handle:{domain}"

    with patch("example_platform.substrate.domains.register_domain", _fake_register):
        handles = sd.register_domains()

    assert [d for d, _ in calls] == ["aido", "aido_obs", "loop", "analyzer"]
    assert handles == ["handle:aido", "handle:aido_obs", "handle:loop", "handle:analyzer"]


@pytest.mark.requires_platform_integration
def test_register_domains_fails_fast_on_error():
    # AC4: a registration failure propagates (no silent fallback to local files).
    def _boom(domain, spec):
        raise RuntimeError("substrate unreachable")

    with (
        patch("example_platform.substrate.domains.register_domain", _boom),
        pytest.raises(RuntimeError, match="substrate unreachable"),
    ):
        sd.register_domains()


def test_is_substrate_configured(monkeypatch):
    monkeypatch.delenv("AIDO_PLATFORM_ADMIN_DATABASE_URL", raising=False)
    monkeypatch.delenv("AIDO_PLATFORM_DATABASE_URL", raising=False)
    monkeypatch.delenv("AIDO_DB_DSN", raising=False)
    assert sd.is_substrate_configured() is False
    monkeypatch.setenv("AIDO_PLATFORM_DATABASE_URL", "postgresql://app@host/platform")
    assert sd.is_substrate_configured() is True
    monkeypatch.delenv("AIDO_PLATFORM_DATABASE_URL")
    monkeypatch.setenv("AIDO_PLATFORM_ADMIN_DATABASE_URL", "postgresql://admin@host/platform")
    assert sd.is_substrate_configured() is True
