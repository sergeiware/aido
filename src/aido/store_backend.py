"""Shared Postgres-backed store helpers (TASK-0 T-03).

The ``~/.aido`` JSON/file stores move into Postgres tables in the ``aido`` /
``aido_obs`` domain schemas. These helpers give each accessor a dialect-aware,
schema-qualified :class:`~sqlalchemy.Table` handle on the shared runtime engine,
plus a best-effort wrapper so a purely-observability write never crashes a run
when the substrate is unavailable — unreachable, or not configured at all
(independent-integrity, mirroring the RunTrace store). SQL/programming errors are NOT
swallowed, so a broken query still fails loudly in tests.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, datetime
from typing import TypeVar

from sqlalchemy import MetaData, Table
from sqlalchemy.exc import DBAPIError, InterfaceError, OperationalError

from aido.db_engine import SubstrateDSNMissing, get_engine
from aido.substrate_domains import schema_for_table

log = logging.getLogger("aido.store")

_T = TypeVar("_T")

_STATUS_DISPLAY_READS = frozenset({"run_status.read_running", "run_status.list_runs"})


class StoreUnavailable(list):
    """Marked empty result for status-display reads whose store is unreachable.

    ``run_status_store`` intentionally normalizes best-effort reads with ``or []``.
    This truthy empty list survives that normalization so ``aido status`` can tell an
    unreachable store apart from a confirmed empty result without changing other
    store-read fallback behavior.
    """

    def __init__(self, what: str) -> None:
        super().__init__()
        self.what = what

    def __bool__(self) -> bool:
        return True


# Reflected Table handles, keyed by (engine identity, table) so a test that swaps
# the engine gets a fresh reflection rather than a stale-schema handle.
_reflect_cache: dict[tuple[int, str], Table] = {}


def store_table(name: str) -> Table:
    """A reflected Table handle for ``name`` in its domain schema on the runtime engine.

    Postgres → the D-6 domain schema (``schema_for_table``); SQLite (tests) → unqualified.
    """
    engine = get_engine()
    key = (id(engine), name)
    if key not in _reflect_cache:
        schema = schema_for_table(name) if engine.dialect.name == "postgresql" else None
        _reflect_cache[key] = Table(name, MetaData(), schema=schema, autoload_with=engine)
    return _reflect_cache[key]


def utcnow() -> datetime:
    return datetime.now(UTC)


def best_effort(fn: Callable[[], _T], *, what: str) -> _T | StoreUnavailable | None:
    """Run a store op; on a **substrate-unavailable** failure, warn and degrade.

    Degrades on ``OperationalError`` / ``InterfaceError`` (substrate unreachable) and on
    :class:`~aido.db_engine.SubstrateDSNMissing` (no DSN configured at all — raised
    before any connection is attempted, so it is the same "substrate unavailable" case
    the earlier two cover; on a machine with no substrate it otherwise escaped and took
    the whole command down from a purely-observability write). A programming/SQL error
    still propagates so it surfaces in tests rather than hiding. The two reads displayed
    by ``aido status`` return a marked empty result so the CLI can report the degraded
    state rather than falsely reporting no active runs.
    """
    try:
        return fn()
    except (OperationalError, InterfaceError, SubstrateDSNMissing) as exc:
        log.warning("store write degraded (%s): %s", what, type(exc).__name__)
        return StoreUnavailable(what) if what in _STATUS_DISPLAY_READS else None
    except DBAPIError as exc:
        if getattr(exc, "connection_invalidated", False):
            log.warning("store write degraded (%s): %s", what, type(exc).__name__)
            return StoreUnavailable(what) if what in _STATUS_DISPLAY_READS else None
        raise
