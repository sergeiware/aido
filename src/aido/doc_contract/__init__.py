"""Structured-doc mutation contract.

Public API:

- RegionKind / ModeDependentKind / RegionRegistry — data model.
- WriteResult — return value of write operations.
- write_region() / update_frontmatter_field() — writer entry points.
- parse_regions() — strict marker parser (also used by aido editor server).
- load_registry(kind, version) — version-aware schema loader.

Exceptions live in `aido.doc_contract.exceptions` and all inherit from
`DocContractError`.
"""

from __future__ import annotations

from .exceptions import (
    DocContractError,
    DocKindUnknown,
    KindViolation,
    MalformedMarker,
    MismatchedRegionName,
    MissingClosingMarker,
    MissingTemplateVersion,
    NestedRegionError,
    RefineGuardBlocked,
    RegionMarkersAbsent,
    RegionNotFound,
    UnknownTemplateVersion,
)
from .region_registry import (
    CURRENT_VERSION,
    ModeDependentKind,
    RegionEntry,
    RegionKind,
    RegionRegistry,
    WriteResult,
    known_kinds,
    known_versions,
    load_registry,
    resolve_kind,
)
from .region_writer import (
    ParsedRegion,
    extract_frontmatter,
    get_doc_kind,
    get_registry_for_doc,
    get_template_version,
    has_markers,
    has_retired_markers,
    immutable_regions,
    is_stub,
    merge_region_bodies,
    mutable_regions,
    parse_regions,
    region_names,
    rename_retired_markers,
    switch_region_kind,
    update_frontmatter_field,
    write_region,
)
from .stubs import (
    FileExists,
    StubTemplateNotFound,
    StubTemplateValidationFailed,
    UnknownDocKind,
    create_research_draft_stub,
    create_stub,
    find_stub_template,
    render_stub,
    template_and_stub_markers_match,
    valid_kinds,
)

__all__ = [
    "CURRENT_VERSION",
    "DocContractError",
    "DocKindUnknown",
    "FileExists",
    "KindViolation",
    "MalformedMarker",
    "MismatchedRegionName",
    "MissingClosingMarker",
    "MissingTemplateVersion",
    "ModeDependentKind",
    "NestedRegionError",
    "ParsedRegion",
    "RefineGuardBlocked",
    "RegionEntry",
    "RegionKind",
    "RegionMarkersAbsent",
    "RegionNotFound",
    "RegionRegistry",
    "StubTemplateNotFound",
    "StubTemplateValidationFailed",
    "UnknownDocKind",
    "UnknownTemplateVersion",
    "WriteResult",
    "create_research_draft_stub",
    "create_stub",
    "extract_frontmatter",
    "find_stub_template",
    "get_doc_kind",
    "get_registry_for_doc",
    "get_template_version",
    "has_markers",
    "has_retired_markers",
    "immutable_regions",
    "is_stub",
    "known_kinds",
    "known_versions",
    "load_registry",
    "merge_region_bodies",
    "mutable_regions",
    "parse_regions",
    "region_names",
    "rename_retired_markers",
    "render_stub",
    "resolve_kind",
    "switch_region_kind",
    "template_and_stub_markers_match",
    "update_frontmatter_field",
    "valid_kinds",
    "write_region",
]
