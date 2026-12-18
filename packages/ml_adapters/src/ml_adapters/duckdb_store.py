"""The one way the platform opens DuckDB files, and the shared run-output store.

Every package opens a DuckDB file through :func:`connect_duckdb`; a guard test
(``tests/audit_verification/test_duckdb_store_and_spacer.py``) fails if a
``duckdb.connect(`` call appears anywhere else.

:class:`RunOutputStore` is the pattern four output stores shared as copies
before ARC-10 (predictions, forecasts, serving forecasts, regression and
clustering outputs): a ``<name>_sets`` table holding one digest and row count
per ``(model_id, model_version, run_id)``, a ``<name>_rows`` table holding the
rows, a write that inserts both in one transaction, and a retry of the same
run that is accepted only when its digest, its row count and the digest of the
stored rows all match. The table layout is unchanged, so databases written
before ARC-10 open as they are.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import duckdb
import pandas as pd

#: A DuckDB configuration value (see ``duckdb.connect(config=...)``).
ConfigValue = str | bool | int | float | list[str]

_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}")
_SQL_TYPE = re.compile(r"[A-Z]+")
_RUN_COLUMNS = "model_id VARCHAR, model_version VARCHAR, run_id VARCHAR"
_RUN_KEY = "model_id, model_version, run_id"
_RUN_WHERE = "model_id=? AND model_version=? AND run_id=?"


def connect_duckdb(
    database: Path,
    *,
    read_only: bool = False,
    threads: int | None = None,
    config: Mapping[str, ConfigValue] | None = None,
) -> duckdb.DuckDBPyConnection:
    """Open ``database``; the only ``duckdb.connect`` call in the platform.

    Args:
        database: the database file. It is created when missing unless
            ``read_only`` is set.
        read_only: open without write access; a missing file is an error.
        threads: worker threads for this connection. ``None`` keeps DuckDB's
            default (one per core).
        config: further DuckDB settings, for example ``{"memory_limit": "1GB"}``.

    Raises:
        ValueError: ``threads`` is below 1.
        duckdb.Error: the file cannot be opened.
    """
    settings: dict[str, ConfigValue] = dict(config or {})
    if threads is not None:
        if threads < 1:
            raise ValueError("DuckDB threads must be at least 1")
        settings["threads"] = threads
    return duckdb.connect(str(database), read_only=read_only, config=settings)


@contextmanager
def transaction(connection: duckdb.DuckDBPyConnection) -> Iterator[duckdb.DuckDBPyConnection]:
    """Run the block in one transaction: commit on success, roll back on any exception."""
    connection.execute("BEGIN TRANSACTION")
    try:
        yield connection
        connection.execute("COMMIT")
    except BaseException:
        connection.execute("ROLLBACK")
        raise


def _check_identifier(name: str) -> str:
    """Return ``name`` when it is a plain SQL identifier.

    Raises:
        ValueError: it is not.
    """
    if _IDENTIFIER.fullmatch(name) is None:
        raise ValueError(f"invalid SQL identifier: {name!r}")
    return name


@dataclass(frozen=True)
class RunOutputLayout:
    """The two tables of one run-output store.

    Attributes:
        sets_table: one row per run: digest and row count.
        rows_table: the run's rows.
        columns: the row columns after ``model_id, model_version, run_id``,
            in table order, as ``(name, SQL type)``. Reads return them in
            this order.
        row_key: the columns that identify a row within a run; with the run
            columns they are the rows table's primary key, and reads are
            ordered by them.
        conflict_message: the ``ValueError`` text when a retry of a stored
            run differs from it (or the stored rows were changed).
    """

    sets_table: str
    rows_table: str
    columns: tuple[tuple[str, str], ...]
    row_key: tuple[str, ...]
    conflict_message: str

    def __post_init__(self) -> None:
        """Check every name, since they are written into SQL text.

        Raises:
            ValueError: a name is not a plain identifier, a type is not a
                plain SQL type name, or a row key column is not a column.
        """
        _check_identifier(self.sets_table)
        _check_identifier(self.rows_table)
        names = [_check_identifier(name) for name, _ in self.columns]
        for _, sql_type in self.columns:
            if _SQL_TYPE.fullmatch(sql_type) is None:
                raise ValueError(f"invalid SQL type: {sql_type!r}")
        if not self.row_key or not set(self.row_key) <= set(names):
            raise ValueError("every row key column must be one of the columns")

    @property
    def column_list(self) -> str:
        """The row columns, comma-separated, in table order."""
        return ",".join(name for name, _ in self.columns)

    def create_statements(self) -> tuple[str, str]:
        """``CREATE TABLE IF NOT EXISTS`` for the sets and rows tables."""
        columns = ", ".join(f"{name} {sql_type}" for name, sql_type in self.columns)
        key = ", ".join(self.row_key)
        return (
            f"CREATE TABLE IF NOT EXISTS {self.sets_table} ({_RUN_COLUMNS}, digest VARCHAR, "
            f"row_count BIGINT, PRIMARY KEY({_RUN_KEY}))",
            f"CREATE TABLE IF NOT EXISTS {self.rows_table} ({_RUN_COLUMNS}, {columns}, "
            f"PRIMARY KEY({_RUN_KEY}, {key}))",
        )

    def select_rows(self) -> str:
        """The query for one run's rows, ordered by the row key."""
        return (
            f"SELECT {self.column_list} FROM {self.rows_table} "  # nosec B608 - names checked in __post_init__
            f"WHERE {_RUN_WHERE} ORDER BY {','.join(self.row_key)}"
        )


class RunOutputStore:
    """Atomic, digest-checked output rows per ``(model_id, model_version, run_id)``.

    Subclasses give the layout and the digest (:meth:`digest`), and may
    normalize a frame before it is digested and stored (:meth:`prepare`).
    """

    def __init__(self, database: Path, layout: RunOutputLayout) -> None:
        """Create the tables in ``database`` when missing; existing tables are left as they are."""
        self.database = database
        self.layout = layout
        database.parent.mkdir(parents=True, exist_ok=True)
        with connect_duckdb(database) as connection:
            for statement in layout.create_statements():
                connection.execute(statement)

    def prepare(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Check and normalize ``frame`` before writing; the default keeps it as given."""
        return frame

    def digest(self, frame: pd.DataFrame) -> str:
        """The digest recorded for a run's rows.

        Raises:
            NotImplementedError: the subclass does not define it.
        """
        raise NotImplementedError

    def read(self, model_id: str, version: str, run_id: str) -> pd.DataFrame:
        """The stored rows of one run, ordered by the row key (empty when there are none)."""
        with connect_duckdb(self.database, read_only=True) as connection:
            return connection.execute(
                self.layout.select_rows(), [model_id, version, run_id]
            ).fetchdf()

    def write(
        self,
        model_id: str,
        version: str,
        run_id: str,
        frame: pd.DataFrame,
        *,
        replace: bool = False,
    ) -> str:
        """Store one run's rows and return their digest; a same-run retry must match exactly.

        With ``replace``, a run's stored rows are replaced instead (a run that
        is rebuilt on every attempt, whose rows may differ).

        Raises:
            ValueError: ``frame`` fails :meth:`prepare` or :meth:`digest`, or
                the run is stored with different rows (or its stored rows no
                longer match their digest).
            duckdb.Error: the insert failed; nothing of the run was written.
        """
        frame = self.prepare(frame)
        digest = self.digest(frame)
        layout = self.layout
        key = [model_id, version, run_id]
        with connect_duckdb(self.database) as connection, transaction(connection):
            existing = connection.execute(
                f"SELECT digest, row_count FROM {layout.sets_table} WHERE {_RUN_WHERE}",  # nosec B608 - names checked in RunOutputLayout
                key,
            ).fetchone()
            if existing is not None and replace:
                for table in (layout.rows_table, layout.sets_table):
                    connection.execute(f"DELETE FROM {table} WHERE {_RUN_WHERE}", key)  # nosec B608 - names checked in RunOutputLayout
                existing = None
            if existing is not None:
                stored = connection.execute(layout.select_rows(), key).fetchdf()
                if existing != (digest, len(frame)) or self.digest(stored) != digest:
                    raise ValueError(layout.conflict_message)
            else:
                connection.register("_run_output", frame)
                connection.execute(
                    f"INSERT INTO {layout.sets_table} VALUES (?, ?, ?, ?, ?)",  # nosec B608 - names checked in RunOutputLayout
                    [*key, digest, len(frame)],
                )
                connection.execute(
                    f"INSERT INTO {layout.rows_table} "  # nosec B608 - names checked in RunOutputLayout
                    f"SELECT ?, ?, ?, {layout.column_list} FROM _run_output",
                    key,
                )
        return digest
