"""Exceptions for the structured-doc mutation contract.

Every exception inherits from `DocContractError` so callers can catch broadly.
"""

from __future__ import annotations


class DocContractError(Exception):
    """Base exception for all doc_contract errors."""


# ---------------------------------------------------------------------------
# Marker / parser errors (raised by region_writer.parse_regions)
# ---------------------------------------------------------------------------


class MalformedMarker(DocContractError):
    """Marker line does not match the strict syntax (e.g. wrong spacing, no name)."""


class MissingClosingMarker(DocContractError):
    """An opening `<!-- doc:region ... -->` has no matching `<!-- /doc:region ... -->`."""


class MismatchedRegionName(DocContractError):
    """The closing marker's `name=` does not match the opening marker's."""


class NestedRegionError(DocContractError):
    """A new opening marker appeared before the previous region closed."""


# ---------------------------------------------------------------------------
# Writer errors (raised by write_region)
# ---------------------------------------------------------------------------


class RegionMarkersAbsent(DocContractError):
    """Doc has no doc:region markers at all (Phase 4 hard-cutover blocker).

    Pre-Phase-4: write_region falls through to legacy strategies. Phase 4: raised.
    """


class RegionNotFound(DocContractError):
    """The named region is not present in the doc's markers."""


class KindViolation(DocContractError):
    """The requested write violates the region's kind invariant.

    Raised on:
    - Any write to an IMMUTABLE region.
    - APPEND_ONLY write where new content does not start with the existing content.
    """


class RefineGuardBlocked(DocContractError):
    """A refine/update write to a REPLACEABLE region would silently lose content.

    Raised by the D17 regression guard when a refine/update/merge write
    would shrink the region body past the configured threshold, drop an existing
    `[^N]:` footnote definition, or drop an existing `##`/`###` section heading.
    The message lists exactly what would be lost and how to override
    (`refine.shrink_guard` config / allow_shrink). Fail-loud per TASK-0: silent
    data-loss becomes a loud, safe failure.
    """


class DocKindUnknown(DocContractError):
    """Doc kind could not be determined (no `category:` in frontmatter)."""


class UnknownTemplateVersion(DocContractError):
    """The doc declares a `template_version` not registered for that kind."""


class MissingTemplateVersion(DocContractError):
    """The doc has no `template_version` field (after Phase 4 cutover this is an error)."""
