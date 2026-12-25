"""Checkpoint-history recovery helpers for ``aido resume``.

LangGraph stores a durable checkpoint after every node.  A checkpoint immediately
before a node records that node in ``StateSnapshot.next``; its child checkpoint is
the state produced by that node.  Those parent/child pairs provide the saved input
and output previously duplicated in legacy state files.

``PostgresSaver`` also keeps the parent links when a newer row is unreadable.  The
small raw-ID query below deliberately reads only those links; state is still decoded
through LangGraph's public graph API.  This lets restore select an older healthy
checkpoint after a corrupt newest payload without inventing a second state store.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RecoveryPoint:
    """A durable checkpoint created by ``node_name`` and its preceding state."""

    node_name: str
    checkpoint_id: str
    state: dict[str, Any]
    config: dict[str, Any]
    parent_config: dict[str, Any]


def _checkpoint_id(config: dict[str, Any] | None) -> str | None:
    if not config:
        return None
    return config.get("configurable", {}).get("checkpoint_id")


def _history_from_graph(graph: Any, config: dict[str, Any]) -> list[RecoveryPoint]:
    """Build recovery points from LangGraph's public state-history API."""
    snapshots = list(graph.get_state_history(config))
    by_id = {_checkpoint_id(snapshot.config): snapshot for snapshot in snapshots}
    points: list[RecoveryPoint] = []
    for snapshot in snapshots:
        parent_id = _checkpoint_id(snapshot.parent_config)
        parent = by_id.get(parent_id)
        if not parent or len(parent.next) != 1:
            continue
        node_name = parent.next[0]
        if node_name == "__start__":
            continue
        checkpoint_id = _checkpoint_id(snapshot.config)
        if checkpoint_id is None:
            continue
        points.append(
            RecoveryPoint(
                node_name=node_name,
                checkpoint_id=checkpoint_id,
                state=dict(snapshot.values or {}),
                config=snapshot.config,
                parent_config=parent.config,
            )
        )
    return points


def _postgres_history(graph: Any, config: dict[str, Any]) -> list[RecoveryPoint]:
    """Read PostgresSaver's parent links before decoding candidate state.

    ``PostgresSaver.list`` and ``graph.get_state_history`` deserialize every row as
    they iterate.  If the newest row is corrupt that prevents discovery of older,
    healthy versions.  The saver owns the table and its history/version IDs, so read
    only its lightweight identity columns first, then ask LangGraph to decode each
    candidate checkpoint individually.  MemorySaver and third-party checkpointers
    simply use the public-history fallback.
    """
    saver = getattr(graph, "checkpointer", None)
    cursor = getattr(saver, "_cursor", None)
    if cursor is None:
        return []

    configurable = config.get("configurable", {})
    thread_id = configurable.get("thread_id")
    if not thread_id:
        return []
    checkpoint_ns = configurable.get("checkpoint_ns", "")
    try:
        with cursor() as cur:
            cur.execute(
                "SELECT checkpoint_id, parent_checkpoint_id "
                "FROM checkpoints WHERE thread_id = %s AND checkpoint_ns = %s "
                "ORDER BY checkpoint_id DESC",
                (thread_id, checkpoint_ns),
            )
            rows = cur.fetchall()
    except Exception:  # noqa: BLE001 — non-Postgres saver or unavailable checkpoint store returns empty recovery list
        return []

    points: list[RecoveryPoint] = []
    for row in rows:
        checkpoint_id = row["checkpoint_id"]
        parent_id = row["parent_checkpoint_id"]
        if not parent_id:
            continue
        child_config = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            }
        }
        parent_config = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": parent_id,
            }
        }
        try:
            parent = graph.get_state(parent_config)
            child = graph.get_state(child_config)
        except Exception:  # noqa: BLE001,S112 — corrupt checkpoint skipped; recovery continues with next older checkpoint
            # A corrupt child is deliberately skipped so an older healthy point can
            # repair it.  A corrupt parent cannot identify a node safely.
            continue
        if len(parent.next) != 1 or parent.next[0] == "__start__":
            continue
        points.append(
            RecoveryPoint(
                node_name=parent.next[0],
                checkpoint_id=checkpoint_id,
                state=dict(child.values or {}),
                config=child_config,
                parent_config=parent_config,
            )
        )
    return points


def list_recovery_points(graph: Any, config: dict[str, Any]) -> list[RecoveryPoint]:
    """Return newest-first node checkpoints available for replay, skip, and restore."""
    points = _postgres_history(graph, config)
    if points:
        return points
    try:
        return _history_from_graph(graph, config)
    except Exception:  # noqa: BLE001 — graph history fetch failure returns empty recovery list
        return []


def find_recovery_point(
    graph: Any,
    config: dict[str, Any],
    node_name: str,
    *,
    checkpoint_prefix: str | None = None,
) -> RecoveryPoint | None:
    """Find the newest healthy point for a node or an explicit checkpoint-ID prefix."""
    points = list_recovery_points(graph, config)
    if checkpoint_prefix:
        for point in points:
            if point.checkpoint_id.startswith(checkpoint_prefix):
                return point
    for point in points:
        if point.node_name == node_name:
            return point
    return None
