"""Tests for build manifest — cross-run state persistence for aido go."""

from aido.build_manifest import (
    BuildManifest,
    compute_status,
    inject_manifest_into_state,
    load_manifest,
    manifest_path,
    save_manifest,
    update_manifest_from_state,
)


class TestBuildManifestDefaults:
    """New manifest has sensible defaults."""

    def test_new_manifest_defaults(self):
        m = BuildManifest(task_id="test-task", spec="Do something")
        assert m.task_id == "test-task"
        assert m.spec == "Do something"
        assert m.status == "new"
        assert m.research_output is None
        assert m.plan_output is None
        assert m.implement_output is None
        assert m.runs == []
        assert m.created_at != ""
        assert m.updated_at != ""

    def test_manifest_path_correct(self):
        path = manifest_path("foundation-scaffold")
        assert path.replace("\\", "/").endswith("builds/foundation-scaffold.json")
        assert ".aido" in path


class TestManifestRoundtrip:
    """Save and load preserves all fields.

    TASK-0 T-03: manifests persist to aido.build_manifests (detail JSONB tail),
    not ~/.aido/builds/*.json. These round-trips run on the hermetic SQLite engine
    each test gets (get_engine() runs Alembic init_schema).
    """

    def test_roundtrip_empty(self):
        m = BuildManifest(task_id="rt-test", spec="test spec")
        save_manifest(m)
        loaded = load_manifest("rt-test")
        assert loaded is not None
        assert loaded.task_id == "rt-test"
        assert loaded.spec == "test spec"

    def test_roundtrip_with_outputs(self):
        m = BuildManifest(
            task_id="rt-full",
            spec="full test",
            research_output={"findings": "some findings"},
            plan_output={"targets": [{"file": "a.rs"}], "test_specs": ["test_a"]},
            runs=[{"thread_id": "abc", "phases": ["research", "plan"]}],
        )
        save_manifest(m)
        loaded = load_manifest("rt-full")
        assert loaded.research_output == {"findings": "some findings"}
        assert loaded.plan_output["targets"][0]["file"] == "a.rs"
        assert len(loaded.runs) == 1

    def test_roundtrip_preserves_iso_timestamps(self):
        # The naive-local ISO strings must round-trip verbatim (detail-JSONB hybrid).
        m = BuildManifest(task_id="rt-ts", spec="ts")
        save_manifest(m)
        loaded = load_manifest("rt-ts")
        assert loaded.created_at == m.created_at
        assert loaded.updated_at == m.updated_at

    def test_load_nonexistent_returns_none(self):
        assert load_manifest("nonexistent") is None

    def test_save_returns_store_identifier(self):
        m = BuildManifest(task_id="dir-test", spec="test")
        ident = save_manifest(m)
        assert "dir-test" in ident
        assert load_manifest("dir-test") is not None

    def test_save_overwrites(self):
        m1 = BuildManifest(task_id="overwrite", spec="v1")
        save_manifest(m1)
        m2 = BuildManifest(task_id="overwrite", spec="v2")
        save_manifest(m2)
        loaded = load_manifest("overwrite")
        assert loaded.spec == "v2"


class TestUpdateFromState:
    """update_manifest_from_state merges graph outputs into manifest."""

    def test_research_output_updated(self):
        m = BuildManifest(task_id="t", spec="s")
        state = {"research_output": {"findings": "found stuff", "relevant_files": ["a.rs"]}}
        updated = update_manifest_from_state(m, state, "thread-1", ["research"])
        assert updated.research_output == state["research_output"]

    def test_empty_output_preserves_existing(self):
        m = BuildManifest(
            task_id="t",
            spec="s",
            research_output={"findings": "existing"},
        )
        state = {"research_output": {}}
        updated = update_manifest_from_state(m, state, "thread-2", ["research"])
        assert updated.research_output == {"findings": "existing"}

    def test_multiple_phases_updated(self):
        m = BuildManifest(task_id="t", spec="s")
        state = {
            "research_output": {"findings": "f"},
            "plan_output": {"targets": [{"file": "b.rs"}]},
        }
        updated = update_manifest_from_state(m, state, "thread-3", ["research", "plan"])
        assert updated.research_output is not None
        assert updated.plan_output is not None

    def test_runs_list_appended(self):
        m = BuildManifest(task_id="t", spec="s")
        state = {"plan_output": {"targets": []}}
        updated = update_manifest_from_state(m, state, "thread-4", ["plan"])
        assert len(updated.runs) == 1
        assert updated.runs[0]["thread_id"] == "thread-4"
        assert updated.runs[0]["phases"] == ["plan"]
        assert "started_at" in updated.runs[0]

    def test_go_config_updated(self):
        m = BuildManifest(task_id="t", spec="s")
        state = {"go_config": {"base_branch": "build/v1"}}
        updated = update_manifest_from_state(m, state, "thread-5", [])
        assert updated.go_config == {"base_branch": "build/v1"}


class TestComputeStatus:
    """Status derived from which outputs are populated."""

    def test_no_outputs_is_new(self):
        m = BuildManifest(task_id="t", spec="s")
        assert compute_status(m) == "new"

    def test_research_only_is_researched(self):
        m = BuildManifest(task_id="t", spec="s", research_output={"findings": "f"})
        assert compute_status(m) == "researched"

    def test_plan_output_is_planned(self):
        m = BuildManifest(task_id="t", spec="s", plan_output={"targets": []})
        assert compute_status(m) == "planned"

    def test_implement_output_is_implemented(self):
        m = BuildManifest(task_id="t", spec="s", implement_output={"changed_files": []})
        assert compute_status(m) == "implemented"

    def test_verify_output_is_verified(self):
        m = BuildManifest(task_id="t", spec="s", verify_output={"build_pass": True})
        assert compute_status(m) == "verified"

    def test_review_output_is_reviewed(self):
        m = BuildManifest(task_id="t", spec="s", review_output={"approved": True})
        assert compute_status(m) == "reviewed"

    def test_pr_url_is_pr_created(self):
        m = BuildManifest(task_id="t", spec="s", pr_url="https://github.com/pr/1")
        assert compute_status(m) == "pr_created"


class TestInjectIntoState:
    """inject_manifest_into_state copies prior outputs into initial state."""

    def test_from_implement_injects_research_and_plan(self):
        m = BuildManifest(
            task_id="t",
            spec="s",
            research_output={"findings": "research data"},
            plan_output={"targets": [{"file": "a.rs"}], "intent_summary": "do stuff"},
        )
        state = {"start_from": "implement", "task_spec": "test"}
        injected = inject_manifest_into_state(m, state)
        assert injected["research_output"] == {"findings": "research data"}
        assert injected["plan_output"]["targets"][0]["file"] == "a.rs"
        assert "implement_output" not in injected

    def test_from_review_injects_all_prior(self):
        m = BuildManifest(
            task_id="t",
            spec="s",
            research_output={"findings": "f"},
            plan_output={"targets": []},
            implement_output={"changed_files": ["a.rs"]},
            verify_output={"build_pass": True},
        )
        state = {"start_from": "review"}
        injected = inject_manifest_into_state(m, state)
        assert "research_output" in injected
        assert "plan_output" in injected
        assert "implement_output" in injected
        assert "verify_output" in injected
        assert "review_output" not in injected

    def test_no_start_from_returns_unchanged(self):
        m = BuildManifest(task_id="t", spec="s", plan_output={"targets": []})
        state = {"task_spec": "test"}
        injected = inject_manifest_into_state(m, state)
        assert "plan_output" not in injected

    def test_none_manifest_field_skipped(self):
        m = BuildManifest(task_id="t", spec="s", research_output=None, plan_output={"targets": []})
        state = {"start_from": "implement"}
        injected = inject_manifest_into_state(m, state)
        assert "research_output" not in injected
        assert "plan_output" in injected

    def test_special_chars_in_task_id(self):
        m = BuildManifest(task_id="my-task-123", spec="test")
        save_manifest(m)
        loaded = load_manifest("my-task-123")
        assert loaded.task_id == "my-task-123"
