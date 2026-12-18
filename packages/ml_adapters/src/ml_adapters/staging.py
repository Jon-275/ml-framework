"""Isolated staging tables. A write marker and its rows commit together."""

from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from sqlite3 import Connection
from typing import Protocol

from ml_contracts.sqlite import connect_sqlite
from ml_contracts.staging import Evidence, Receipt, Score, batch_digest


class Destination(Protocol):
    """An absent response differs from an unreadable destination."""

    def write(self, evidence: Evidence, rows: tuple[Score, ...], attempt_id: str) -> None:
        """Commit once per attempt, using the run as the stable batch key."""
        ...

    def read(self, evidence: Evidence, attempt_id: str) -> Receipt | None:
        """Read all persisted values. Return None only on confirmed absence."""
        ...


@contextmanager
def transaction(path: Path) -> Iterator[Connection]:
    """Serialize stage changes and decisions across processes."""
    with closing(connect_sqlite(path, synchronous="FULL")) as db, db:
        db.execute("BEGIN IMMEDIATE")
        yield db


def _read(db: Connection, evidence: Evidence, attempt_id: str) -> Receipt | None:
    marker = db.execute(
        "SELECT evidence FROM writes WHERE run=? AND attempt=?", (evidence.run_id, attempt_id)
    ).fetchone()
    if marker is None:
        return None
    entries = db.execute(
        "SELECT identity,payload FROM scores WHERE run=?", (evidence.run_id,)
    ).fetchall()
    rows = tuple(Score.model_validate_json(payload) for _, payload in entries)
    if (
        not rows
        or marker[0] != evidence.digest()
        or any(row.identity() != entry[0] for row, entry in zip(rows, entries, strict=True))
        or batch_digest(rows) != evidence.rows_digest
    ):
        raise ValueError("Destination readback does not match expected rows")
    return Receipt(
        evidence_digest=marker[0],
        attempt_id=attempt_id,
        rows_digest=batch_digest(rows),
        count=len(rows),
        distinct_keys=len({row.identity() for row in rows}),
    )


class SQLiteStage:
    """The rehearsal owns one isolated database per tenant and target."""

    def __init__(self, path: Path, *, initialize: bool) -> None:
        self.path = path
        if initialize:
            with transaction(path) as db:
                db.execute("""CREATE TABLE IF NOT EXISTS scores(
                    run TEXT, identity TEXT, payload TEXT NOT NULL, PRIMARY KEY(run, identity))""")
                db.execute("""CREATE TABLE IF NOT EXISTS writes(
                    run TEXT, attempt TEXT, evidence TEXT NOT NULL, PRIMARY KEY(run,attempt))""")
        elif not path.is_file():
            raise ValueError("Staging database missing. Reconcile before retrying.")

    def write(self, evidence: Evidence, rows: tuple[Score, ...], attempt_id: str) -> None:
        """Repeat certification writes without duplicating logical rows."""
        if batch_digest(rows) != evidence.rows_digest:
            raise ValueError("Wrong input batch")
        with transaction(self.path) as db:
            if _read(db, evidence, attempt_id) is not None:
                return
            prior = db.execute(
                "SELECT attempt FROM writes WHERE run=? LIMIT 1", (evidence.run_id,)
            ).fetchone()
            if prior:
                _read(db, evidence, prior[0])
                db.execute("DELETE FROM scores WHERE run=?", (evidence.run_id,))
            db.executemany(
                "INSERT INTO scores VALUES(?,?,?)",
                ((evidence.run_id, row.identity(), row.model_dump_json()) for row in rows),
            )
            db.execute(
                "INSERT INTO writes VALUES(?,?,?)", (evidence.run_id, attempt_id, evidence.digest())
            )
            _read(db, evidence, attempt_id)

    def read(self, evidence: Evidence, attempt_id: str) -> Receipt | None:
        """Use an independent connection and a consistent read snapshot."""
        with closing(connect_sqlite(self.path, read_only=True)) as db, db:
            db.execute("BEGIN")
            return _read(db, evidence, attempt_id)
