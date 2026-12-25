"""Tests for checkpoint DB pruning (aido prune)."""

import argparse
import datetime
import sqlite3
import uuid as uuidlib

from aido.cli import _auto_prune_if_needed, _decode_checkpoint_uuid_time, cmd_prune


def _make_uuid_v6(dt: datetime.datetime) -> str:
    """Create a UUID v6 string whose decoded timestamp matches dt."""
    _UUID6_EPOCH_OFFSET_S = 12219292800
    ts_100ns = int((dt.timestamp() + _UUID6_EPOCH_OFFSET_S) * 1e7)
    field1 = ts_100ns >> 28
    field2 = (ts_100ns >> 12) & 0xFFFF
    field3_low = ts_100ns & 0xFFF
    uuid_int = (
        (field1 << 96)
        | (field2 << 80)
        | (6 << 76)
        | (field3_low << 64)
        | (0b10 << 62)
        | 0x1234567890AB
    )
    return str(uuidlib.UUID(int=uuid_int))


def _create_test_db(db_path: str, threads: dict[str, int]) -> None:
    """Create a test checkpoint DB with given thread_id → checkpoint_count mapping."""
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS checkpoints (
            thread_id TEXT NOT NULL,
            checkpoint_ns TEXT NOT NULL DEFAULT '',
            checkpoint_id TEXT NOT NULL,
            parent_checkpoint_id TEXT,
            type TEXT,
            checkpoint BLOB,
            metadata BLOB,
            PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS writes (
            thread_id TEXT NOT NULL,
            checkpoint_ns TEXT NOT NULL DEFAULT '',
            checkpoint_id TEXT NOT NULL,
            task_id TEXT NOT NULL,
            idx INTEGER NOT NULL,
            channel TEXT NOT NULL,
            type TEXT,
            value BLOB,
            PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
        )
    """)
    for tid, count in threads.items():
        for i in range(count):
            conn.execute(
                "INSERT INTO checkpoints (thread_id, checkpoint_ns, checkpoint_id, type, checkpoint) "
                "VALUES (?, '', ?, 'json', ?)",
                (tid, f"cp-{i}", b"x" * 100),
            )
            conn.execute(
                "INSERT INTO writes (thread_id, checkpoint_ns, checkpoint_id, task_id, idx, channel, type, value) "
                "VALUES (?, '', ?, 'task-0', 0, 'ch', 'json', ?)",
                (tid, f"cp-{i}", b"y" * 50),
            )
    conn.commit()
    conn.close()


def _create_test_db_with_timestamps(
    db_path: str, threads: dict[str, tuple[int, datetime.datetime]]
) -> None:
    """Create test DB with UUID v6 checkpoint IDs derived from given timestamps.

    threads: {thread_id: (checkpoint_count, last_checkpoint_time)}
    """
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS checkpoints (
            thread_id TEXT NOT NULL,
            checkpoint_ns TEXT NOT NULL DEFAULT '',
            checkpoint_id TEXT NOT NULL,
            parent_checkpoint_id TEXT,
            type TEXT,
            checkpoint BLOB,
            metadata BLOB,
            PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS writes (
            thread_id TEXT NOT NULL,
            checkpoint_ns TEXT NOT NULL DEFAULT '',
            checkpoint_id TEXT NOT NULL,
            task_id TEXT NOT NULL,
            idx INTEGER NOT NULL,
            channel TEXT NOT NULL,
            type TEXT,
            value BLOB,
            PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
        )
    """)
    for tid, (count, last_dt) in threads.items():
        for i in range(count):
            # Earlier checkpoints use earlier times; last checkpoint uses last_dt
            offset_s = (count - 1 - i) * 60
            cp_dt = last_dt - datetime.timedelta(seconds=offset_s)
            cp_id = _make_uuid_v6(cp_dt)
            conn.execute(
                "INSERT INTO checkpoints (thread_id, checkpoint_ns, checkpoint_id, type, checkpoint) "
                "VALUES (?, '', ?, 'json', ?)",
                (tid, cp_id, b"x" * 100),
            )
            conn.execute(
                "INSERT INTO writes (thread_id, checkpoint_ns, checkpoint_id, task_id, idx, channel, type, value) "
                "VALUES (?, '', ?, 'task-0', 0, 'ch', 'json', ?)",
                (tid, cp_id, b"y" * 50),
            )
    conn.commit()
    conn.close()


class TestCmdPrune:
    """Tests for the aido prune command."""

    def test_prune_removes_test_threads(self, tmp_path, monkeypatch, capsys):
        db_path = str(tmp_path / "checkpoints.db")
        _create_test_db(
            db_path,
            {
                "test-thread": 100,
                "test-impl-research": 50,
                "abcd1234": 10,
            },
        )
        monkeypatch.setenv("AIDO_CHECKPOINT_DB", db_path)

        args = argparse.Namespace(keep=5, dry_run=False)
        cmd_prune(args)

        # Verify test threads are gone, run thread remains
        conn = sqlite3.connect(db_path)
        remaining = conn.execute("SELECT DISTINCT thread_id FROM checkpoints").fetchall()
        conn.close()
        remaining_ids = {r[0] for r in remaining}
        assert "abcd1234" in remaining_ids
        assert "test-thread" not in remaining_ids
        assert "test-impl-research" not in remaining_ids

    def test_prune_dry_run_does_not_delete(self, tmp_path, monkeypatch, capsys):
        db_path = str(tmp_path / "checkpoints.db")
        _create_test_db(db_path, {"test-thread": 50, "abc123": 5})
        monkeypatch.setenv("AIDO_CHECKPOINT_DB", db_path)

        args = argparse.Namespace(keep=5, dry_run=True)
        cmd_prune(args)

        conn = sqlite3.connect(db_path)
        count = conn.execute("SELECT COUNT(*) FROM checkpoints").fetchone()[0]
        conn.close()
        assert count == 55  # nothing deleted

        assert "dry run" in capsys.readouterr().out

    def test_prune_keeps_n_recent_run_threads(self, tmp_path, monkeypatch, capsys):
        db_path = str(tmp_path / "checkpoints.db")
        # Create 4 "run" threads with varying checkpoint counts
        _create_test_db(
            db_path,
            {
                "aaaa1111": 20,
                "bbbb2222": 15,
                "cccc3333": 10,
                "dddd4444": 5,
            },
        )
        monkeypatch.setenv("AIDO_CHECKPOINT_DB", db_path)

        # Keep only 2 most recent (by checkpoint count = proxy for recency)
        args = argparse.Namespace(keep=2, dry_run=False)
        cmd_prune(args)

        conn = sqlite3.connect(db_path)
        remaining = conn.execute("SELECT DISTINCT thread_id FROM checkpoints").fetchall()
        conn.close()
        remaining_ids = {r[0] for r in remaining}
        # The 2 with most checkpoints kept
        assert "aaaa1111" in remaining_ids
        assert "bbbb2222" in remaining_ids
        assert len(remaining_ids) == 2

    def test_prune_no_db(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setenv("AIDO_CHECKPOINT_DB", str(tmp_path / "nope.db"))
        args = argparse.Namespace(keep=5, dry_run=False)
        cmd_prune(args)
        assert "No checkpoint database" in capsys.readouterr().out

    def test_prune_empty_db(self, tmp_path, monkeypatch, capsys):
        db_path = str(tmp_path / "checkpoints.db")
        _create_test_db(db_path, {})
        monkeypatch.setenv("AIDO_CHECKPOINT_DB", db_path)
        args = argparse.Namespace(keep=5, dry_run=False)
        cmd_prune(args)
        assert "No checkpoints" in capsys.readouterr().out


class TestDecodeCheckpointUuidTime:
    """Tests for _decode_checkpoint_uuid_time."""

    def test_valid_uuid_v6_decodes_to_correct_datetime(self):
        now = datetime.datetime.now(tz=datetime.UTC).replace(microsecond=0)
        uuid_str = _make_uuid_v6(now)
        result = _decode_checkpoint_uuid_time(uuid_str)
        assert result is not None
        assert abs((result - now).total_seconds()) < 1.0

    def test_non_uuid_string_returns_none(self):
        assert _decode_checkpoint_uuid_time("cp-0") is None
        assert _decode_checkpoint_uuid_time("not-a-uuid") is None

    def test_uuid_v4_returns_none(self):
        import uuid

        assert _decode_checkpoint_uuid_time(str(uuid.uuid4())) is None


class TestPruneOlderThan:
    """Tests for --older-than age-based pruning."""

    def test_older_than_removes_old_threads(self, tmp_path, monkeypatch, capsys):
        db_path = str(tmp_path / "checkpoints.db")
        now = datetime.datetime.now(tz=datetime.UTC)
        _create_test_db_with_timestamps(
            db_path,
            {
                "abcd1234": (5, now - datetime.timedelta(days=40)),  # old — should prune
                "ef567890": (5, now - datetime.timedelta(days=5)),  # recent — keep
            },
        )
        monkeypatch.setenv("AIDO_CHECKPOINT_DB", db_path)

        args = argparse.Namespace(keep=None, older_than=30, dry_run=False)
        cmd_prune(args)

        conn = sqlite3.connect(db_path)
        remaining = {
            r[0] for r in conn.execute("SELECT DISTINCT thread_id FROM checkpoints").fetchall()
        }
        conn.close()
        assert "ef567890" in remaining
        assert "abcd1234" not in remaining

    def test_older_than_keeps_recent_threads(self, tmp_path, monkeypatch, capsys):
        db_path = str(tmp_path / "checkpoints.db")
        now = datetime.datetime.now(tz=datetime.UTC)
        _create_test_db_with_timestamps(
            db_path,
            {
                "abcd1234": (5, now - datetime.timedelta(days=10)),
                "ef567890": (5, now - datetime.timedelta(days=2)),
            },
        )
        monkeypatch.setenv("AIDO_CHECKPOINT_DB", db_path)

        args = argparse.Namespace(keep=None, older_than=30, dry_run=False)
        cmd_prune(args)

        conn = sqlite3.connect(db_path)
        remaining = {
            r[0] for r in conn.execute("SELECT DISTINCT thread_id FROM checkpoints").fetchall()
        }
        conn.close()
        assert "abcd1234" in remaining
        assert "ef567890" in remaining

    def test_default_no_flags_uses_older_than_30(self, tmp_path, monkeypatch, capsys):
        """When neither --keep nor --older-than is given, default is --older-than 30."""
        db_path = str(tmp_path / "checkpoints.db")
        now = datetime.datetime.now(tz=datetime.UTC)
        _create_test_db_with_timestamps(
            db_path,
            {
                "old00001": (3, now - datetime.timedelta(days=60)),  # old
                "new00001": (3, now - datetime.timedelta(days=1)),  # recent
            },
        )
        monkeypatch.setenv("AIDO_CHECKPOINT_DB", db_path)

        args = argparse.Namespace(keep=None, older_than=None, dry_run=False)
        cmd_prune(args)

        conn = sqlite3.connect(db_path)
        remaining = {
            r[0] for r in conn.execute("SELECT DISTINCT thread_id FROM checkpoints").fetchall()
        }
        conn.close()
        assert "new00001" in remaining
        assert "old00001" not in remaining

    def test_keep_and_older_than_union(self, tmp_path, monkeypatch, capsys):
        """Threads are pruned if they satisfy EITHER --keep or --older-than."""
        db_path = str(tmp_path / "checkpoints.db")
        now = datetime.datetime.now(tz=datetime.UTC)
        _create_test_db_with_timestamps(
            db_path,
            {
                "aaa11111": (10, now - datetime.timedelta(days=60)),  # old + beyond keep
                "bbb22222": (8, now - datetime.timedelta(days=5)),  # recent + beyond keep
                "ccc33333": (6, now - datetime.timedelta(days=2)),  # recent + within keep
            },
        )
        monkeypatch.setenv("AIDO_CHECKPOINT_DB", db_path)

        # Keep 1 most recent AND prune older than 30 days
        args = argparse.Namespace(keep=1, older_than=30, dry_run=False)
        cmd_prune(args)

        conn = sqlite3.connect(db_path)
        remaining = {
            r[0] for r in conn.execute("SELECT DISTINCT thread_id FROM checkpoints").fetchall()
        }
        conn.close()
        # ccc33333 is within keep=1 (most recent) and recent — kept
        assert "ccc33333" in remaining
        # aaa11111 is old (>30d) and beyond keep — pruned
        assert "aaa11111" not in remaining
        # bbb22222 is beyond keep=1 — pruned
        assert "bbb22222" not in remaining


class TestAutoPrune:
    """Tests for _auto_prune_if_needed."""

    def test_auto_prune_skips_below_threshold(self, tmp_path, monkeypatch, capsys):
        db_path = str(tmp_path / "checkpoints.db")
        _create_test_db(db_path, {"abcd1234": 3})
        monkeypatch.setenv("AIDO_CHECKPOINT_DB", db_path)
        monkeypatch.setattr("aido.cli._AUTO_PRUNE_THRESHOLD_MB", 999999)

        _auto_prune_if_needed(threshold_mb=999999)

        # Nothing pruned — DB untouched
        conn = sqlite3.connect(db_path)
        count = conn.execute("SELECT COUNT(*) FROM checkpoints").fetchone()[0]
        conn.close()
        assert count == 3
        assert "auto-pruning" not in capsys.readouterr().out

    def test_auto_prune_triggers_above_threshold(self, tmp_path, monkeypatch, capsys):
        db_path = str(tmp_path / "checkpoints.db")
        now = datetime.datetime.now(tz=datetime.UTC)
        _create_test_db_with_timestamps(
            db_path,
            {
                "old00001": (5, now - datetime.timedelta(days=60)),  # old — will be pruned
                "new00001": (5, now - datetime.timedelta(days=1)),  # recent — kept
            },
        )
        monkeypatch.setenv("AIDO_CHECKPOINT_DB", db_path)

        # Threshold of 0 MB ensures trigger fires
        _auto_prune_if_needed(threshold_mb=0)

        conn = sqlite3.connect(db_path)
        remaining = {
            r[0] for r in conn.execute("SELECT DISTINCT thread_id FROM checkpoints").fetchall()
        }
        conn.close()
        assert "new00001" in remaining
        assert "old00001" not in remaining
        assert "auto-pruning" in capsys.readouterr().out
