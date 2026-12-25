"""Add a ``detail`` JSONB tail to ``aido.build_manifests`` (TASK-0 T-03).

The ``BuildManifest`` dataclass stores ``created_at``/``updated_at`` as naive-local
ISO strings (``datetime.now().isoformat(timespec="seconds")``). Round-tripping those
through a ``timestamptz`` column shifts the value (naive→assumed-UTC→offset string),
breaking byte-for-byte parity. Following the ``run_status`` detail-JSONB hybrid, the
full ``asdict(manifest)`` is stored verbatim in a ``detail`` JSONB column and
``load_manifest`` reconstructs from it — zero timestamp drift — while the typed
columns stay populated for analyzer queryability.

Revision ID: 0010
Revises: 0009
Create Date: 2026-07-17
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

from aido.migrations._schema import has_table, is_pg, jsonb, table_schema

revision = "0010"
down_revision = "0009"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if not has_table("build_manifests"):
        return
    schema = table_schema("build_manifests")
    inspector = sa.inspect(op.get_bind())
    existing = {c["name"] for c in inspector.get_columns("build_manifests", schema=schema)}
    if "detail" not in existing:
        op.add_column(
            "build_manifests",
            sa.Column("detail", jsonb(), nullable=False, server_default="{}"),
            schema=schema,
        )


def downgrade() -> None:
    if not has_table("build_manifests"):
        return
    schema = table_schema("build_manifests")
    if is_pg():
        op.drop_column("build_manifests", "detail", schema=schema)
