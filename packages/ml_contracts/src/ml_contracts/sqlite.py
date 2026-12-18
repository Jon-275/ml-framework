"""The one way package code opens a SQLite database (ARC-10).

Every package opens SQLite through :func:`connect_sqlite`; a source scan
(``tests/audit_verification/test_sqlite_connect_call_sites.py``) fails on any
other ``sqlite3.connect``. It lives here because ``ml_contracts`` is the one
package every other package depends on, and it needs only the standard
library. ``import ml_contracts`` does not import it.

A connection gets:

* a busy timeout, so a writer waits for a lock instead of failing at once;
* foreign key enforcement (SQLite leaves it off unless asked, per connection);
* for a writable file database, WAL, so readers do not block the writer. The
  switch is retried while another opener holds the lock (see
  :func:`_switch_to_wal`). WAL is a property of the file and persists.

Options cover the legitimate variants: ``read_only`` (an existing file, opened
with ``mode=ro`` so it is never created, changed or switched to WAL),
``isolation_level=None`` for callers that open their own ``BEGIN IMMEDIATE``
transactions, ``check_same_thread=False`` for a connection shared across
threads behind a lock, ``synchronous``, and ``uri`` for a caller-built URI.
The defaults otherwise match :func:`sqlite3.connect`.
"""

from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path
from typing import Final, Literal, Protocol

__all__ = ["DEFAULT_BUSY_TIMEOUT_S", "connect_sqlite"]

#: How long a connection waits for a lock by default, in seconds.
DEFAULT_BUSY_TIMEOUT_S: Final = 30.0


def connect_sqlite(
    database: str | os.PathLike[str],
    *,
    timeout: float = DEFAULT_BUSY_TIMEOUT_S,
    read_only: bool = False,
    uri: bool = False,
    wal: bool = True,
    foreign_keys: bool = True,
    synchronous: Literal["NORMAL", "FULL"] | None = None,
    isolation_level: Literal["DEFERRED", "IMMEDIATE", "EXCLUSIVE"] | None = "DEFERRED",
    check_same_thread: bool = True,
) -> sqlite3.Connection:
    """Open ``database`` with a busy timeout, foreign keys on and, for a file, WAL.

    Args:
        database: A file path, ``":memory:"``, or (with ``uri=True``) a SQLite URI.
        timeout: Seconds to wait for a lock (``PRAGMA busy_timeout``).
        read_only: Open an existing file with ``mode=ro``: writes fail, a missing
            file is an error rather than created, and the file's journal mode is
            left as it is. Foreign keys are not set (nothing can be written).
        uri: ``database`` is a SQLite URI; its own parameters apply.
        wal: Switch a writable file database to WAL. Pass ``False`` for a file
            this code does not own (WAL persists in the file and adds ``-wal``
            and ``-shm`` files beside it). In-memory databases are never switched.
        foreign_keys: Enforce foreign key constraints (``PRAGMA foreign_keys``).
        synchronous: Set ``PRAGMA synchronous``; ``None`` keeps SQLite's default
            (``FULL``). ``NORMAL`` is safe from corruption in WAL mode but can
            lose the last commits on power loss.
        isolation_level: As for :func:`sqlite3.connect`: ``"DEFERRED"`` (the
            default, the same as the standard library's ``""``) opens a
            transaction implicitly before a write; ``None`` is autocommit, for
            callers that issue their own ``BEGIN IMMEDIATE``.
        check_same_thread: As for :func:`sqlite3.connect`; ``False`` lets a
            connection guarded by a lock be used from several threads.

    Returns:
        The open connection. If a setting fails, the connection is closed and
        the error raised.

    Raises:
        ValueError: ``timeout`` is negative, or ``read_only`` is combined with
            ``uri`` or an in-memory database.
        sqlite3.Error: SQLite cannot open the database or apply a setting (for
            example "database is locked" past ``timeout`` while switching to WAL).
    """
    if timeout < 0:
        raise ValueError(f"timeout must not be negative (got {timeout!r})")
    in_memory = _is_in_memory(database, uri=uri)
    if read_only and (uri or in_memory):
        raise ValueError("read_only opens a file path; it cannot be combined with uri or memory")
    target: str | os.PathLike[str] = database
    if read_only:
        target = f"{Path(database).resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(
        target,
        timeout=timeout,
        isolation_level=isolation_level,
        check_same_thread=check_same_thread,
        uri=uri or read_only,
    )
    try:
        conn.execute(f"PRAGMA busy_timeout = {int(timeout * 1000)}")
        if foreign_keys and not read_only:
            conn.execute("PRAGMA foreign_keys = ON")
        if wal and not read_only and not in_memory:
            _switch_to_wal(conn, timeout)
        if synchronous is not None:
            conn.execute(f"PRAGMA synchronous = {synchronous}")
    except BaseException:
        conn.close()
        raise
    return conn


def _is_in_memory(database: str | os.PathLike[str], *, uri: bool) -> bool:
    """Whether ``database`` names an in-memory (or private temporary) database."""
    name = os.fspath(database)
    if name in ("", ":memory:"):
        return True
    if not uri:
        return False
    path, _, query = name.partition("?")
    return path in ("file::memory:", "file:") or "mode=memory" in query.split("&")


class _ExecutesSQL(Protocol):
    """The one connection method ``_switch_to_wal`` needs (a test can stand in)."""

    def execute(self, sql: str, /) -> object: ...


def _switch_to_wal(conn: _ExecutesSQL, timeout: float) -> None:
    """Put the database in WAL mode, retrying while another opener holds the lock.

    Changing the journal mode needs an exclusive lock, and SQLite can report
    "database is locked" for it at once instead of honouring ``busy_timeout``,
    so concurrent first opens of a rollback-journal database (one created by an
    older version, say) failed at random. Once a database is in WAL the setting
    persists and this returns at the first attempt.
    """
    deadline = time.monotonic() + timeout
    delay = 0.005
    try:
        while True:
            # SQLite may also wait natively on each attempt; cap that wait at the
            # remaining budget so the whole switch never exceeds ``timeout``.
            remaining_ms = max(int((deadline - time.monotonic()) * 1000), 0)
            conn.execute(f"PRAGMA busy_timeout = {remaining_ms}")
            try:
                conn.execute("PRAGMA journal_mode = WAL")
                return
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc) or time.monotonic() + delay > deadline:
                    raise
            time.sleep(delay)
            delay = min(delay * 2, 0.25)
    finally:
        conn.execute(f"PRAGMA busy_timeout = {int(timeout * 1000)}")
