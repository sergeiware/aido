"""T-04R consumption of T-07R's all-or-nothing D12 review gate."""

from __future__ import annotations

import hashlib

import pytest

from aido.canonical_vendor import _D12_PATHS, CanonicalVendorError, _validate_d12


def _records(raw: dict[str, bytes]) -> dict[str, dict]:
    return {
        path: {
            "source_path": path,
            "upstream_oid": "a" * 40,
            "raw_blob_sha256": hashlib.sha256(raw[path]).hexdigest(),
            "reviewer": "reviewer",
            "date": "2026-07-22",
            "license/provenance": "internal",
            "privacy": "none",
            "secrets": "none",
            "third-party-text": "none",
            "verdict": "pass",
        }
        for path in _D12_PATHS
    }


@pytest.mark.parametrize(
    "field, value", [("verdict", "fail"), ("reviewer", ""), ("raw_blob_sha256", "0" * 64)]
)
def test_each_invalid_distribution_review_record_rejects_the_complete_set(field, value):
    raw = {path: path.encode() for path in _D12_PATHS}
    records = _records(raw)
    records[_D12_PATHS[0]][field] = value

    with pytest.raises(CanonicalVendorError):
        _validate_d12(records, "a" * 40, raw)
