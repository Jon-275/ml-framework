"""The one SQLite connection helper sets what it promises (ARC-10)."""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import TypedDict

import pytest
from ml_contracts.sqlite import DEFAULT_BUSY_TIMEOUT_S, connect_sqlite

_PARENT_CHILD = """
    CREATE TABLE parent (id INTEGER PRIMARY KEY);
    CREATE TABLE child (id INTEGER PRIMARY KEY, parent_id INTEGER REFERENCES parent(id));
"""


def _pragma(conn: sqlite3.Connection, name: str) -> object:
    """The value of ``PRAGMA name`` on ``conn``."""
    return conn.execute(f"PRAGMA {name}").fetchone()[0]


def _rollback_journal_db(path: Path) -> None:
    """A database file in SQLite's default (rollback journal) mode, with one row."""
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE t (a INTEGER)")
    conn.execute("INSERT INTO t VALUES (1)")
    conn.commit()
    conn.close()


def test_a_file_database_gets_wal_busy_timeout_and_foreign_keys(tmp_path: Path) -> None:
    """A writable file database is in WAL, waits for locks and enforces foreign keys."""
    conn = connect_sqlite(tmp_path / "a.db", timeout=2.5)
    try:
        assert _pragma(conn, "journal_mode") == "wal"
        assert _pragma(conn, "busy_timeout") == 2500
        assert _pragma(conn, "foreign_keys") == 1
        conn.executescript(_PARENT_CHILD)
        with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
            conn.execute("INSERT INTO child VALUES (1, 99)")
    finally:
        conn.close()


def test_defaults_match_the_standard_library(tmp_path: Path) -> None:
    """Without options: implicit transactions, one thread, synchronous left as is."""
    conn = connect_sqlite(str(tmp_path / "a.db"))
    try:
        assert _pragma(conn, "busy_timeout") == int(DEFAULT_BUSY_TIMEOUT_S * 1000)
        assert conn.isolation_level == "DEFERRED"
        assert _pragma(conn, "synchronous") == 2  # FULL, SQLite's default
        conn.execute("CREATE TABLE t (a INTEGER)")
        conn.execute("INSERT INTO t VALUES (1)")
        assert conn.in_transaction  # the insert opened an implicit transaction
        conn.rollback()
        errors: list[BaseException] = []

        def use() -> None:
            """Use the connection from another thread; collect the error it raises."""
            try:
                conn.execute("SELECT 1")
            except BaseException as exc:  # collected and asserted below
                errors.append(exc)

        thread = threading.Thread(target=use)
        thread.start()
        thread.join()
        assert len(errors) == 1 and isinstance(errors[0], sqlite3.ProgrammingError)
    finally:
        conn.close()


def test_autocommit_cross_thread_and_synchronous_options(tmp_path: Path) -> None:
    """``isolation_level=None``, ``check_same_thread=False`` and ``synchronous`` apply."""
    conn = connect_sqlite(
        tmp_path / "a.db", isolation_level=None, check_same_thread=False, synchronous="NORMAL"
    )
    try:
        assert conn.isolation_level is None
        assert _pragma(conn, "synchronous") == 1
        conn.execute("CREATE TABLE t (a INTEGER)")
        conn.execute("INSERT INTO t VALUES (1)")
        assert not conn.in_transaction  # autocommit
        result: list[object] = []
        thread = threading.Thread(target=lambda: result.append(_pragma(conn, "foreign_keys")))
        thread.start()
        thread.join()
        assert result == [1]
    finally:
        conn.close()


def test_wal_and_foreign_keys_can_be_left_alone(tmp_path: Path) -> None:
    """``wal=False`` keeps the file's journal mode; ``foreign_keys=False`` leaves them off."""
    db = tmp_path / "a.db"
    _rollback_journal_db(db)
    conn = connect_sqlite(db, wal=False, foreign_keys=False)
    try:
        assert _pragma(conn, "journal_mode") == "delete"
        assert _pragma(conn, "foreign_keys") == 0
    finally:
        conn.close()


def test_an_in_memory_database_is_not_switched_to_wal() -> None:
    """``:memory:`` keeps its memory journal and still enforces foreign keys."""
    conn = connect_sqlite(":memory:")
    try:
        assert _pragma(conn, "journal_mode") == "memory"
        assert _pragma(conn, "foreign_keys") == 1
    finally:
        conn.close()


def test_read_only_reads_but_refuses_writes(tmp_path: Path) -> None:
    """A read-only connection reads the file and refuses every write."""
    db = tmp_path / "a.db"
    _rollback_journal_db(db)
    conn = connect_sqlite(db, read_only=True)
    try:
        assert conn.execute("SELECT a FROM t").fetchall() == [(1,)]
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("INSERT INTO t VALUES (2)")
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("CREATE TABLE u (b INTEGER)")
    finally:
        conn.close()
    # The file was not switched to WAL (that would be a write).
    check = sqlite3.connect(db)
    try:
        assert _pragma(check, "journal_mode") == "delete"
    finally:
        check.close()


def test_read_only_never_creates_a_file(tmp_path: Path) -> None:
    """Opening a missing file read-only fails and leaves nothing behind."""
    missing = tmp_path / "missing.db"
    with pytest.raises(sqlite3.OperationalError):
        connect_sqlite(missing, read_only=True)
    assert not missing.exists()


def test_read_only_handles_paths_that_need_quoting(tmp_path: Path) -> None:
    """Spaces, ``#`` and ``?`` in the path are quoted into the read-only URI."""
    folder = tmp_path / "a dir #1?"
    folder.mkdir()
    db = folder / "my db.sqlite"
    _rollback_journal_db(db)
    conn = connect_sqlite(db, read_only=True)
    try:
        assert conn.execute("SELECT count(*) FROM t").fetchone() == (1,)
    finally:
        conn.close()


def test_a_caller_uri_is_passed_through(tmp_path: Path) -> None:
    """``uri=True`` opens the caller's URI with its own mode."""
    db = tmp_path / "a.db"
    _rollback_journal_db(db)
    conn = connect_sqlite(f"{db.as_uri()}?mode=ro", uri=True, wal=False)
    try:
        assert conn.execute("SELECT a FROM t").fetchall() == [(1,)]
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("INSERT INTO t VALUES (2)")
    finally:
        conn.close()


def test_an_in_memory_uri_is_not_switched_to_wal() -> None:
    """A ``file::memory:`` URI is recognised as in-memory."""
    conn = connect_sqlite("file::memory:?cache=shared", uri=True)
    try:
        assert _pragma(conn, "journal_mode") == "memory"
    finally:
        conn.close()


class _OpenFlags(TypedDict, total=False):
    """The ``connect_sqlite`` flags a contradiction test combines."""

    read_only: bool
    uri: bool


@pytest.mark.parametrize(
    ("database", "options"),
    [
        ("file:a.db?mode=ro", {"read_only": True, "uri": True}),
        (":memory:", {"read_only": True}),
    ],
)
def test_contradictory_options_are_refused(database: str, options: _OpenFlags) -> None:
    """``read_only`` builds its own URI, so it cannot be combined with one or with memory."""
    with pytest.raises(ValueError, match="read_only"):
        connect_sqlite(database, **options)


def test_a_negative_timeout_is_refused(tmp_path: Path) -> None:
    """The busy timeout cannot be negative."""
    with pytest.raises(ValueError, match="timeout"):
        connect_sqlite(tmp_path / "a.db", timeout=-1)
