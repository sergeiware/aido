"""Pydantic request/response models for the aido editor API."""

from __future__ import annotations

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str


class DocListItem(BaseModel):
    id: str
    path: str
    filename: str
    doc_type: str  # research | design | plan | other
    modified_at: float  # Unix timestamp
    feedback_count: int


class MetadataRange(BaseModel):
    name: str
    start_line: int
    end_line: int
    editable: bool


class DocContent(BaseModel):
    raw_string: str
    metadata_ranges: list[MetadataRange]
    etag: str
    # AD-4: server signals that this doc needs migration before the editor can
    # safely edit it. The React UI should render a migration-prompt screen
    # instead of the normal editor when this is True.
    needs_migration: bool = False
    migration_hint: str = ""


class DocSaveRequest(BaseModel):
    content: str


class FeedbackRow(BaseModel):
    id: int
    doc_path: str
    line_start: int | None = None
    line_end: int | None = None
    comment: str | None = None
    edited_text: str | None = None
    status: str
    created_at: str
    addressed_at: str | None = None


class FeedbackStatusUpdate(BaseModel):
    status: str  # addressed | dismissed


class SuggestionRow(BaseModel):
    id: int
    doc_path: str
    original_text: str
    suggested_text: str
    char_start: int
    char_end: int
    context_before: str | None = None
    context_after: str | None = None
    status: str
    created_at: str
    resolved_at: str | None = None


class SuggestionCreateRequest(BaseModel):
    original_text: str
    suggested_text: str
    char_start: int
    char_end: int
    context_before: str | None = None
    context_after: str | None = None


class SuggestionStatusUpdate(BaseModel):
    status: str  # accepted | rejected


class FeedbackCreateRequest(BaseModel):
    comment: str
    line_start: int | None = None
    line_end: int | None = None
    edited_text: str | None = None
