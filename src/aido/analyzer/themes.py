"""Human-curated theme hierarchy for analyzer recommendations (TASK-0 Phase 5).

Themes are deliberately an adjacency-only, epic-level view over similar-but-
distinct recommendations.  They do not merge recommendations or replace their
individual lifecycle: a similarity result is only a suggestion, and confirmation
sets ``theme_id`` on each original recommendation while preserving every other
field.  This makes a bad grouping reversible by re-parenting rows rather than
silently hiding evidence or an actionable recommendation.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from aido.analyzer.recommendations import Recommendation

ThemeOrigin = Literal["auto_suggested", "human_created"]


@dataclass(frozen=True)
class Theme:
    """A plain-data representation of one ``analyzer_themes`` row."""

    theme_id: str
    title: str
    description: str
    origin: ThemeOrigin
    bd_epic_ref: str | None
    created_at: datetime


@dataclass(frozen=True)
class ThemeSuggestion:
    """A similarity hypothesis that has not yet changed recommendation adjacency."""

    theme: Theme
    recommendation_ids: tuple[str, ...]


@dataclass(frozen=True)
class ThemeGroupingResult:
    """The human-confirmed theme and the intact recommendations linked to it."""

    theme: Theme
    recommendations: tuple[Recommendation, ...]


def _now() -> datetime:
    return datetime.now(UTC)


def _validate_distinct_recommendations(
    recommendations: Iterable[Recommendation],
) -> list[Recommendation]:
    """Materialize a complete distinct set; grouping must not collapse leaves."""
    items = list(recommendations)
    if not items:
        raise ValueError("a theme requires at least one distinct recommendation")
    ids = [recommendation.rec_id for recommendation in items]
    if len(ids) != len(set(ids)):
        raise ValueError("a theme may not merge duplicate recommendation identities")
    return items


def suggest_theme_grouping(
    recommendations: Iterable[Recommendation],
    *,
    title: str,
    description: str,
    theme_id_factory: Callable[[], str] | None = None,
    now: datetime | None = None,
) -> ThemeSuggestion:
    """Record a similarity suggestion without applying it to any recommendation.

    Call :func:`confirm_theme_grouping` only after an explicit human inspection;
    this function intentionally returns no modified recommendation rows.
    """
    items = _validate_distinct_recommendations(recommendations)
    if not title.strip():
        raise ValueError("a theme title must not be empty")
    timestamp = now or _now()
    return ThemeSuggestion(
        theme=Theme(
            theme_id=(theme_id_factory or (lambda: str(uuid4())))(),
            title=title,
            description=description,
            origin="auto_suggested",
            bd_epic_ref=None,
            created_at=timestamp,
        ),
        recommendation_ids=tuple(recommendation.rec_id for recommendation in items),
    )


def confirm_theme_grouping(
    suggestion: ThemeSuggestion,
    recommendations: Iterable[Recommendation],
    *,
    now: datetime | None = None,
) -> ThemeGroupingResult:
    """Apply an inspected suggestion by re-parenting, never deleting, its leaves.

    The supplied set must exactly match the suggestion.  Requiring that equality
    makes an accidental partial application or an attempt to smuggle extra leaves
    into a broad theme a hard failure rather than a hidden recommendation.
    """
    items = _validate_distinct_recommendations(recommendations)
    actual_ids = tuple(recommendation.rec_id for recommendation in items)
    if set(actual_ids) != set(suggestion.recommendation_ids) or len(actual_ids) != len(
        suggestion.recommendation_ids
    ):
        raise ValueError("theme confirmation may not hide or delete a distinct recommendation")
    timestamp = now or _now()
    return ThemeGroupingResult(
        theme=suggestion.theme,
        recommendations=tuple(
            replace(recommendation, theme_id=suggestion.theme.theme_id, updated_at=timestamp)
            for recommendation in items
        ),
    )
