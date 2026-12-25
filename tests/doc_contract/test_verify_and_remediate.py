"""Tests for verify_and_remediate_node (T-1.4 + T-1.7 regression suite).

Covers:
- compute_metrics on synthetic pre/post bodies (each finding class)
- parse_verifier_output handles valid JSON + missing-key fallback
- apply_edits for each edit op type + per-op error capture
- render_ambiguous_block format
- resolve_verify_config: default missing-field → enabled + sonnet (D12)
- warn_if_verify_block_missing logs the WARNING
- Per-class planted issue → expected JSON edit op (D7 calibration anchors)
- Skip mechanisms: --skip flag, config disabled, smoke mode, empty post
- All 11 depth configs have an explicit verify_and_remediate block
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from aido.nodes.verify_and_remediate import (
    apply_edits,
    compute_metrics,
    parse_verifier_output,
    render_ambiguous_block,
    resolve_verify_config,
    warn_if_verify_block_missing,
)

# ---------------------------------------------------------------------------
# compute_metrics
# ---------------------------------------------------------------------------


def test_compute_metrics_counts_tags_urls_headers_refs():
    old = (
        "## Q1\n"
        "[VERIFIABLE] Sonnet 4.6 has 200k context (https://example.com/a).\n"
        "## Q2\n"
        "See D14.\n"
    )
    new = "## Q1\n[HEURISTIC] Sonnet 4.6 has 200k context.\n## Q2\nSee D9.\n"
    m = compute_metrics(old, new)
    assert m["old_tag_count"] == 1
    assert m["new_tag_count"] == 1
    assert m["old_url_count"] == 1
    assert m["new_url_count"] == 0
    assert m["old_headers"] == ["Q1", "Q2"]
    assert m["new_headers"] == ["Q1", "Q2"]
    assert "D14" in m["refs_in_new"] or "D9" in m["refs_in_new"]
    assert m["delta_pct"].endswith("%")


def test_compute_metrics_empty_old_does_not_divide_by_zero():
    m = compute_metrics("", "## H\nnew content\n")
    assert m["old_bytes"] == 0
    assert m["new_bytes"] > 0
    assert m["delta_pct"].endswith("%")


# ---------------------------------------------------------------------------
# parse_verifier_output
# ---------------------------------------------------------------------------


def test_parse_verifier_output_fenced_json():
    raw = (
        "preamble text\n\n"
        "```json\n"
        '{"edits": [{"type": "replace_in_section", "section": "Q1", '
        '"old": "a", "new": "b", "class": "stale_xref"}], '
        '"fix_log": [{"n": 1, "class": "stale_xref", "location": "§Q1", '
        '"action": "x", "reason": "y"}], '
        '"ambiguous_items": [], "summary": "1 fix"}'
        "\n```\n"
    )
    parsed = parse_verifier_output(raw)
    assert len(parsed["edits"]) == 1
    assert parsed["edits"][0]["type"] == "replace_in_section"
    assert parsed["fix_log"][0]["class"] == "stale_xref"
    assert parsed["summary"] == "1 fix"
    assert parsed["ambiguous_items"] == []


def test_parse_verifier_output_no_fence_still_parses():
    raw = '{"edits": [], "fix_log": [], "ambiguous_items": [], "summary": "ok"}'
    parsed = parse_verifier_output(raw)
    assert parsed["edits"] == []


def test_parse_verifier_output_missing_keys_default_empty():
    raw = '```json\n{"summary": "ok"}\n```'
    parsed = parse_verifier_output(raw)
    assert parsed["edits"] == []
    assert parsed["fix_log"] == []
    assert parsed["ambiguous_items"] == []


def test_parse_verifier_output_invalid_json_raises():
    with pytest.raises(json.JSONDecodeError):
        parse_verifier_output("```json\nnot valid json\n```")


# ---------------------------------------------------------------------------
# apply_edits — each op type + error capture
# ---------------------------------------------------------------------------


def test_apply_edits_replace_in_section():
    body = "## Q1\nSee D14.\n## Q2\nOther.\n"
    edits = [
        {
            "type": "replace_in_section",
            "section": "Q1",
            "old": "D14",
            "new": "D9",
            "class": "stale_xref",
        }
    ]
    reconciled, errors = apply_edits(body, edits)
    assert "See D9." in reconciled
    assert "D14" not in reconciled
    assert errors == []


def test_apply_edits_restore_tag():
    body = "## Q2\n[HEURISTIC] LangFuse is open-source.\n"
    edits = [
        {
            "type": "restore_tag",
            "section": "Q2",
            "claim_excerpt": "LangFuse is open-source.",
            "old_tag": "[HEURISTIC]",
            "new_tag": "[VERIFIABLE]",
            "class": "tag_downgrade",
        }
    ]
    reconciled, errors = apply_edits(body, edits)
    assert "[VERIFIABLE] LangFuse is open-source." in reconciled
    assert errors == []


def test_apply_edits_insert_inline_note():
    body = "Some claim that contradicts itself.\n"
    edits = [
        {
            "type": "insert_inline_note",
            "section": "Q1",
            "after_anchor": "contradicts itself.",
            "note": "(Reconciliation: prior wording differed.)",
            "class": "contradiction",
        }
    ]
    reconciled, errors = apply_edits(body, edits)
    assert "(Reconciliation: prior wording differed.)" in reconciled
    assert errors == []


def test_apply_edits_restore_from_prior():
    body = "## Q3\nNew content.\n"
    edits = [
        {
            "type": "restore_from_prior",
            "section": "Q3",
            "anchor_text": "## Q3",
            "position": "after",
            "pre_content_excerpt": "[VERIFIABLE] gVisor adds 15-25% latency overhead",
            "class": "dropped_content",
        }
    ]
    reconciled, errors = apply_edits(body, edits)
    assert "[VERIFIABLE] gVisor adds 15-25%" in reconciled
    assert errors == []


def test_apply_edits_flag_ambiguous_does_not_mutate():
    body = "unchanged\n"
    edits = [
        {
            "type": "flag_ambiguous",
            "class": "tag_downgrade",
            "section": "Q1",
            "claim_excerpt": "x",
            "default_action": "kept_new",
            "concern": "y",
            "recommended_action": "z",
        }
    ]
    reconciled, errors = apply_edits(body, edits)
    assert reconciled == body
    assert errors == []


def test_apply_edits_missing_text_captures_error():
    body = "nothing here\n"
    edits = [
        {
            "type": "replace_in_section",
            "section": "x",
            "old": "MISSING",
            "new": "y",
            "class": "stale_xref",
        }
    ]
    reconciled, errors = apply_edits(body, edits)
    assert reconciled == body
    assert len(errors) == 1
    assert "not found" in errors[0]


def test_apply_edits_unknown_op_type_captures_error():
    body = "x\n"
    edits = [{"type": "bogus_op", "class": "x"}]
    _, errors = apply_edits(body, edits)
    assert errors == ["op 1: unknown op type 'bogus_op'"]


def test_apply_edits_malformed_op_missing_field():
    body = "x\n"
    edits = [{"type": "replace_in_section"}]  # missing old/new
    _, errors = apply_edits(body, edits)
    assert "malformed" in errors[0]


# ---------------------------------------------------------------------------
# render_ambiguous_block
# ---------------------------------------------------------------------------


def test_render_ambiguous_block_formats_per_item():
    items = [
        {
            "class": "tag_downgrade",
            "location": "Q1E",
            "default_action": "kept_new",
            "concern": "Vague evidence",
            "recommended_action": "Confirm tag",
        }
    ]
    out = render_ambiguous_block(
        items, run_number=5, timestamp="2026-05-31T22:14:00", mode="refine", model="opus"
    )
    assert "### 2026-05-31T22:14:00 (Run 5, refine, opus)" in out
    assert "AMBIGUOUS [tag_downgrade]" in out
    assert "Vague evidence" in out


def test_render_ambiguous_block_empty_returns_empty_string():
    assert render_ambiguous_block([], run_number=1, timestamp="x", mode="y", model="z") == ""


# ---------------------------------------------------------------------------
# resolve_verify_config + missing-field warning (D12)
# ---------------------------------------------------------------------------


def test_resolve_verify_config_missing_returns_d12_default():
    enabled, model = resolve_verify_config({})
    assert enabled is True
    assert model == ["sonnet"]


def test_resolve_verify_config_explicit_disabled():
    enabled, _model = resolve_verify_config({"verify_and_remediate": {"enabled": False}})
    assert enabled is False


def test_resolve_verify_config_explicit_opus_list():
    enabled, model = resolve_verify_config(
        {"verify_and_remediate": {"enabled": True, "model": ["opus", "sonnet"]}}
    )
    assert enabled is True
    assert model == ["opus", "sonnet"]


def test_resolve_verify_config_string_model_promoted_to_list():
    _, model = resolve_verify_config({"verify_and_remediate": {"enabled": True, "model": "sonnet"}})
    assert model == ["sonnet"]


def test_warn_if_verify_block_missing_logs_warning(capsys):
    warn_if_verify_block_missing({}, config_path="/tmp/synthetic.yaml")
    captured = capsys.readouterr()
    assert "depth_config_missing_verify_field" in (captured.out + captured.err)
    assert "/tmp/synthetic.yaml" in (captured.out + captured.err)


def test_warn_if_verify_block_missing_silent_when_present(capsys):
    warn_if_verify_block_missing(
        {"verify_and_remediate": {"enabled": False}}, config_path="/tmp/ok.yaml"
    )
    captured = capsys.readouterr()
    assert "depth_config_missing_verify_field" not in (captured.out + captured.err)


# ---------------------------------------------------------------------------
# All 11 depth configs have explicit verify_and_remediate block
# ---------------------------------------------------------------------------


_CONFIGS_DIR = Path(__file__).resolve().parents[2] / "src" / "aido" / "configs"

_EXPECTED_CONFIGS = {
    "research_quick.yaml": {"enabled": False, "model": None},
    "research_quick_api.yaml": {"enabled": False, "model": None},
    "research_normal.yaml": {"enabled": True, "model": ["sonnet"]},
    "research_normal_api.yaml": {"enabled": True, "model": ["sonnet"]},
    "research_dual.yaml": {"enabled": True, "model": ["sonnet"]},
    "research_thorough.yaml": {"enabled": True, "model": ["opus", "sonnet"]},
    "research_thorough_api.yaml": {"enabled": True, "model": ["opus", "sonnet"]},
    "research_deep.yaml": {"enabled": True, "model": ["opus", "sonnet"]},
    "research_deep_api.yaml": {"enabled": True, "model": ["opus", "sonnet"]},
    "research_deep_max.yaml": {"enabled": True, "model": ["opus", "sonnet"]},
    "research_deep_max_api.yaml": {"enabled": True, "model": ["opus", "sonnet"]},
}


@pytest.mark.parametrize("name,expected", list(_EXPECTED_CONFIGS.items()))
def test_each_depth_config_has_explicit_verify_block(name, expected):
    path = _CONFIGS_DIR / name
    assert path.exists(), f"missing config: {path}"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    block = cfg.get("verify_and_remediate")
    assert block is not None, f"{name}: verify_and_remediate block missing"
    assert block["enabled"] is expected["enabled"]
    if expected["model"] is not None:
        assert block["model"] == expected["model"]


# ---------------------------------------------------------------------------
# Skip mechanisms — smoke / --skip / config-disabled / first-run / empty-post
# ---------------------------------------------------------------------------


from aido.nodes.verify_and_remediate import (
    _read_prior_body_from_disk,
    verify_and_remediate_node,
)


def test_verify_node_skips_in_smoke_mode():
    out = verify_and_remediate_node({"smoke_mode": True, "merged_report": "x"})
    assert out == {}


def test_verify_node_skips_when_cli_skip_flag_set():
    out = verify_and_remediate_node(
        {"smoke_mode": False, "merged_report": "x", "skip_nodes": ["verify_and_remediate_node"]}
    )
    assert out == {}


def test_verify_node_skips_when_config_disabled():
    out = verify_and_remediate_node(
        {
            "smoke_mode": False,
            "merged_report": "x",
            "research_config": {"verify_and_remediate": {"enabled": False}},
        }
    )
    assert out == {}


def test_verify_node_skips_when_post_body_empty():
    out = verify_and_remediate_node(
        {
            "smoke_mode": False,
            "merged_report": "",
            "research_config": {"verify_and_remediate": {"enabled": True, "model": ["sonnet"]}},
        }
    )
    assert out == {}


def test_verify_node_skips_when_first_run_no_prior_body():
    out = verify_and_remediate_node(
        {
            "smoke_mode": False,
            "merged_report": "synthesis content",
            "prior_body_for_verify": "",
            "research_config": {"verify_and_remediate": {"enabled": True, "model": ["sonnet"]}},
        }
    )
    assert out == {}


# ---------------------------------------------------------------------------
# _read_prior_body_from_disk
# ---------------------------------------------------------------------------


def test_read_prior_body_returns_empty_for_missing_file():
    assert _read_prior_body_from_disk({"report_path": "/nonexistent/x.md"}) == ""


def test_read_prior_body_returns_empty_for_unmarked_doc(tmp_path):
    doc = tmp_path / "legacy.md"
    doc.write_text("# legacy\nno markers\n", encoding="utf-8")
    assert _read_prior_body_from_disk({"report_path": str(doc)}) == ""


def test_read_prior_body_extracts_body_region_content(tmp_path):
    doc = tmp_path / "marked.md"
    doc.write_text(
        '---\ntitle: x\ncategory: research\ntemplate_version: "research-1.0.0"\n---\n'
        '<!-- doc:region name="body" kind="replaceable" -->\n'
        "Existing body content here.\n"
        '<!-- /doc:region name="body" -->\n',
        encoding="utf-8",
    )
    assert "Existing body content here." in _read_prior_body_from_disk({"report_path": str(doc)})


# ---------------------------------------------------------------------------
# TASK-0: verify_and_remediate_node runs without TypeError on _VertexBackend
# ---------------------------------------------------------------------------


def test_verify_and_remediate_node_runs_without_type_error_on_vertex_backend(monkeypatch):
    """Regression guard: backend.create() must not crash when backend is _VertexBackend.

    Prior to TASK-0 the call site omitted system=, which _VertexBackend.create()
    rejected with TypeError (keyword-only argument).  system="" is now passed
    explicitly, and _VertexBackend.create() has a default matching _APIBackend.
    """
    from unittest.mock import MagicMock, patch

    stub_response = MagicMock()
    text_block = MagicMock()
    text_block.type = "text"
    text_block.text = '{"edits": [], "fix_log": [], "ambiguous_items": [], "summary": "ok"}'
    stub_response.content = [text_block]
    stub_response.usage = MagicMock(input_tokens=10, output_tokens=20)

    mock_backend = MagicMock()
    mock_backend.create.return_value = stub_response

    with patch("aido.nodes.verify_and_remediate.make_backend", return_value=mock_backend):
        out = verify_and_remediate_node(
            {
                "smoke_mode": False,
                "merged_report": "## Q1\n[VERIFIABLE] Some claim.\n",
                "prior_body_for_verify": "## Q1\n[VERIFIABLE] Old claim.\n",
                "research_config": {"verify_and_remediate": {"enabled": True, "model": ["sonnet"]}},
                "thread_id": "test-thread",
            }
        )

    # The node must not raise and must call backend.create with system=""
    mock_backend.create.assert_called_once()
    call_kwargs = mock_backend.create.call_args.kwargs
    assert call_kwargs.get("system") == ""
    # Node returns a dict (may be empty on parse edge cases, but must not raise)
    assert isinstance(out, dict)
