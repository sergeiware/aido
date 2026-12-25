"""TASK-0 T-10 — the LangGraph checkpointer targets the substrate app DSN + aido_checkpoints.

Unit-level (psycopg + PostgresSaver mocked, no live DB): the checkpointer resolves
the runtime app DSN (``resolve_app_url`` — ``AIDO_PLATFORM_DATABASE_URL`` primary, not the
raw ``AIDO_DB_DSN`` only) and connects with a ``search_path=aido_checkpoints`` (D-7),
and ``bootstrap_substrate`` provisions the carve-out under the admin DSN (N-08).
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from aido import graphs


def _reset():
    graphs._checkpointer_instance = None


def test_checkpointer_uses_app_dsn_and_checkpoints_schema(monkeypatch):
    _reset()
    monkeypatch.setenv("AIDO_PLATFORM_DATABASE_URL", "postgresql://app@host/platform")
    monkeypatch.delenv("AIDO_DB_DSN", raising=False)

    fake_conn = MagicMock()
    fake_saver = MagicMock()
    with (
        patch("psycopg.connect", return_value=fake_conn) as mock_connect,
        patch("langgraph.checkpoint.postgres.PostgresSaver", return_value=fake_saver),
    ):
        saver = graphs._get_checkpointer()

    assert saver is fake_saver
    # Connected once, with the aido_checkpoints search_path option (D-7).
    kwargs = mock_connect.call_args.kwargs
    assert "search_path=aido_checkpoints" in kwargs["options"]
    # Used the app-role DSN, prefix stripped for psycopg.
    assert mock_connect.call_args.args[0] == "postgresql://app@host/platform"
    _reset()


def test_checkpointer_falls_back_when_no_postgres(monkeypatch):
    # No substrate DSN → resolve_app_url yields the SQLite fallback → NOT the
    # Postgres branch (SqliteSaver/MemorySaver instead). psycopg.connect untouched.
    _reset()
    monkeypatch.delenv("AIDO_PLATFORM_DATABASE_URL", raising=False)
    monkeypatch.delenv("AIDO_DB_DSN", raising=False)
    with patch("psycopg.connect") as mock_connect:
        graphs._get_checkpointer()
    mock_connect.assert_not_called()
    _reset()


def test_checkpointer_degrades_to_memory_when_no_dsn_resolves(monkeypatch):
    """TASK-0: no DSN AT ALL must degrade, not raise.

    Distinct from the case above, which still has a resolvable (SQLite) DSN via the
    conftest's ``AIDO_TEST_DB_URL``. With every DSN var stripped, ``resolve_app_url``
    raises ``SubstrateDSNMissing``; letting that escape killed every ``aido research``
    run on a substrate-less machine inside ``build_research_graph``, before any node ran.
    Losing cross-process resume must not cost the run itself.
    """
    from langgraph.checkpoint.memory import MemorySaver

    _reset()
    for var in ("AIDO_PLATFORM_DATABASE_URL", "AIDO_DB_DSN", "AIDO_TEST_DB_URL"):
        monkeypatch.delenv(var, raising=False)
    with patch("psycopg.connect") as mock_connect:
        saver = graphs._get_checkpointer()
    assert isinstance(saver, MemorySaver)
    mock_connect.assert_not_called()
    _reset()


def test_build_research_graph_compiles_without_a_substrate_dsn(monkeypatch):
    """The end-to-end symptom: graph construction itself must survive no-DSN."""
    _reset()
    for var in ("AIDO_PLATFORM_DATABASE_URL", "AIDO_DB_DSN", "AIDO_TEST_DB_URL"):
        monkeypatch.delenv(var, raising=False)
    from aido.graphs_research import build_research_graph

    assert build_research_graph() is not None
    _reset()


def test_checkpointer_setup_failure_does_not_downgrade(monkeypatch):
    # A least-privilege role whose setup() raises (no CREATE) must still yield the
    # PostgresSaver — the tables were pre-created by bootstrap (N-08).
    _reset()
    monkeypatch.setenv("AIDO_PLATFORM_DATABASE_URL", "postgresql://app@host/platform")
    fake_saver = MagicMock()
    fake_saver.setup.side_effect = PermissionError("no CREATE")
    with (
        patch("psycopg.connect", return_value=MagicMock()),
        patch("langgraph.checkpoint.postgres.PostgresSaver", return_value=fake_saver),
    ):
        saver = graphs._get_checkpointer()
    assert saver is fake_saver
    _reset()


def test_bootstrap_substrate_registers_then_provisions_checkpoints(monkeypatch):
    # A Postgres admin DSN so the substrate-target preflight guard passes (the
    # conftest strips it by default); provisioning is mocked, so nothing runs live.
    monkeypatch.setenv("AIDO_PLATFORM_ADMIN_DATABASE_URL", "postgresql://admin@host/platform")
    calls = []
    with (
        patch("aido.substrate_domains.register_domains", lambda: calls.append("domains") or ["h"]),
        patch("aido.graphs.bootstrap_checkpoints_schema", lambda: calls.append("checkpoints")),
    ):
        from aido.substrate_domains import bootstrap_substrate

        handles = bootstrap_substrate()

    assert calls == ["domains", "checkpoints"]  # domains first, then the carve-out
    assert handles == ["h"]


def test_bootstrap_checkpoints_noop_without_postgres(monkeypatch):
    monkeypatch.delenv("AIDO_PLATFORM_ADMIN_DATABASE_URL", raising=False)
    monkeypatch.delenv("AIDO_PLATFORM_DATABASE_URL", raising=False)
    monkeypatch.delenv("AIDO_DB_DSN", raising=False)
    # admin resolves to the SQLite fallback → no-op, psycopg untouched.
    with patch("psycopg.connect") as mock_connect:
        graphs.bootstrap_checkpoints_schema()
    mock_connect.assert_not_called()
