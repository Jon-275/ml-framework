"""Concurrent first opens of a database must all succeed.

Switching a database to WAL needs an exclusive lock, and SQLite can answer
"database is locked" for that switch without waiting out the busy timeout. Many
threads (or processes) opening a database still in rollback-journal mode, such
as one created by an older version, used to fail at random.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

import pytest
from ml_contracts import sqlite as helper
from ml_contracts.sqlite import connect_sqlite


def _rollback_journal_db(path: Path) -> None:
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE t (a INTEGER)")
    conn.execute("INSERT INTO t VALUES (1)")
    conn.commit()
    conn.close()


def test_concurrent_first_opens_all_switch_to_wal(tmp_path: Path) -> None:
    errors: list[BaseException] = []
    lock = threading.Lock()
    for trial in range(40):
        db = tmp_path / f"db{trial}.sqlite"
        _rollback_journal_db(db)
        barrier = threading.Barrier(16)

        def open_db(path: Path = db, start: threading.Barrier = barrier) -> None:
            try:
                start.wait()
                conn = connect_sqlite(path)
                try:
                    mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
                    assert mode == "wal", mode
                finally:
                    conn.close()
            except BaseException as exc:  # collected and asserted below
                with lock:
                    errors.append(exc)

        threads = [threading.Thread(target=open_db) for _ in range(16)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    assert errors == []


def test_a_lock_held_past_the_timeout_still_fails(tmp_path: Path) -> None:
    # The retry is bounded by the busy timeout; it never waits forever.
    db = tmp_path / "held.sqlite"
    _rollback_journal_db(db)
    holder = sqlite3.connect(db, isolation_level=None)
    holder.execute("BEGIN EXCLUSIVE")
    try:
        try:
            connect_sqlite(db, timeout=0.3)
        except sqlite3.OperationalError as exc:
            assert "locked" in str(exc)
        else:
            raise AssertionError("expected 'database is locked'")
    finally:
        holder.execute("ROLLBACK")
        holder.close()


class _FlakyConnection:
    """Records statements; the WAL switch reports "locked" a set number of times."""

    def __init__(self, failures: int, error: str = "database is locked") -> None:
        self.failures = failures
        self.error = error
        self.statements: list[str] = []

    def execute(self, sql: str, /) -> object:
        self.statements.append(sql)
        if sql == "PRAGMA journal_mode = WAL" and self.failures > 0:
            self.failures -= 1
            raise sqlite3.OperationalError(self.error)
        return None


def test_locked_wal_switch_is_retried_until_it_succeeds() -> None:
    conn = _FlakyConnection(failures=3)
    helper._switch_to_wal(conn, timeout=5.0)
    assert conn.statements.count("PRAGMA journal_mode = WAL") == 4
    # The connection's own busy timeout is restored afterwards.
    assert conn.statements[-1] == "PRAGMA busy_timeout = 5000"


def test_each_attempt_waits_only_for_the_remaining_budget() -> None:
    conn = _FlakyConnection(failures=2)
    helper._switch_to_wal(conn, timeout=1.0)
    waits = [
        int(sql.rsplit(" ", 1)[1])
        for sql in conn.statements[:-1]
        if sql.startswith("PRAGMA busy_timeout")
    ]
    assert len(waits) == 3
    assert all(w <= 1000 for w in waits)
    assert waits == sorted(waits, reverse=True)  # the budget only shrinks


def test_other_errors_are_not_retried() -> None:
    conn = _FlakyConnection(failures=1, error="disk I/O error")
    with pytest.raises(sqlite3.OperationalError, match="disk I/O"):
        helper._switch_to_wal(conn, timeout=5.0)
    assert conn.statements.count("PRAGMA journal_mode = WAL") == 1


def test_retries_stop_at_the_deadline() -> None:
    conn = _FlakyConnection(failures=10_000)
    start = time.monotonic()
    with pytest.raises(sqlite3.OperationalError, match="locked"):
        helper._switch_to_wal(conn, timeout=0.3)
    assert time.monotonic() - start < 0.6
