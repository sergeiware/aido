"""Let ``aido.run_status.status`` record a paused or timed-out run.

A run that stops on ``aido pause``, a quota abort or its total timeout ends with
``status='paused'`` or ``'timed_out'``, the same value as its ``run_completed``
progress event, instead of ``'completed'``. A paused row is not ``'running'``, so
the orphan sweep never turns it ``'failed'``; ``aido resume`` re-registers it as
``'running'``.

SQLite cannot alter a CHECK constraint in place, so it rebuilds the table through
Alembic's batch mode. The downgrade maps both new values to ``'completed'`` (what
the pre-0019 code wrote for such a run) before restoring the narrower constraint.

Revision ID: 0019
Revises: 0018
Create Date: 2026-12-07
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

from aido.migrations._schema import has_table, table_schema

revision = "0019"
down_revision = "0018"
branch_labels = None
depends_on = None

_NAME = "ck_run_status_status"
_WIDE = "status IN ('running','completed','failed','paused','timed_out')"
_NARROW = "status IN ('running','completed','failed')"


def _replace_check(condition: str) -> None:
    with op.batch_alter_table("run_status", schema=table_schema("run_status")) as batch:
        batch.drop_constraint(_NAME, type_="check")
        batch.create_check_constraint(_NAME, condition)


def upgrade() -> None:
    if has_table("run_status"):
        _replace_check(_WIDE)


def downgrade() -> None:
    if not has_table("run_status"):
        return
    run_status = sa.table("run_status", sa.column("status"), schema=table_schema("run_status"))
    op.execute(
        run_status.update()
        .where(run_status.c.status.in_(("paused", "timed_out")))
        .values(status="completed")
    )
    _replace_check(_NARROW)
