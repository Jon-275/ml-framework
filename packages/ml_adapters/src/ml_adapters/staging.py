"""Isolated staging tables. A write marker and its rows commit together."""

from collections.abc import Iterator
from contextlib import closing, contextmanager
from os import link
from pathlib import Path
from sqlite3 import Connection
from tempfile import TemporaryDirectory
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
def transaction(path: Path, *, existing: bool = False) -> Iterator[Connection]:
    """Serialize stage changes and decisions across processes."""
    target = path.resolve().as_uri() + "?mode=rw" if existing else path
    with closing(connect_sqlite(target, synchronous="FULL", uri=existing)) as db, db:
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


_SCORES = (
    "CREATE TABLE scores(run TEXT, identity TEXT, payload TEXT NOT NULL, "
    "PRIMARY KEY(run, identity))"
)
_WRITES = (
    "CREATE TABLE writes(run TEXT, attempt TEXT, evidence TEXT NOT NULL, PRIMARY KEY(run,attempt))"
)
_OWNER = "CREATE TABLE owner(token TEXT PRIMARY KEY)"


def _publish(path: Path, token: str) -> None:
    """A crash leaves either no stage or a complete, uniquely claimed database."""
    with TemporaryDirectory(dir=path.parent) as folder:
        draft = Path(folder) / "draft.sqlite"
        with closing(connect_sqlite(draft, wal=False, synchronous="FULL")) as db, db:
            db.execute("BEGIN IMMEDIATE")
            for statement in (_SCORES, _WRITES, _OWNER):
                db.execute(statement)
            db.execute("INSERT INTO owner VALUES(?)", (token,))
        link(draft, path)  # Never replace a pre-existing file.


def _check_setup(db: Connection, token: str | None, pending: bool = False) -> None:
    """Read the complete schema and binding before accepting a restart."""
    if token is None:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_schema WHERE type='table'")}
        if tables != {"scores", "writes"}:
            raise ValueError("Unclaimed stage. Reconcile before continuing.")
        return
    schema = {r[0] for r in db.execute("SELECT sql FROM sqlite_schema WHERE sql IS NOT NULL")}
    if schema != {_SCORES, _WRITES, _OWNER} or db.execute("SELECT token FROM owner").fetchall() != [
        (token,)
    ]:
        raise ValueError("Unclaimed stage. Reconcile before continuing.")
    if pending and (
        db.execute("SELECT 1 FROM scores").fetchone()
        or db.execute("SELECT 1 FROM writes").fetchone()
    ):
        raise ValueError("Pending stage is not empty. Reconcile before continuing.")


class SQLiteStage:
    """The rehearsal owns one isolated database per tenant and target."""

    def __init__(
        self, path: Path, *, initialize: bool, token: str | None = None, history_only: bool = False
    ) -> None:
        self.path = path
        self._token = token
        self._history_only = history_only
        if path.is_symlink():
            raise ValueError("Unclaimed stage. Reconcile before continuing.")
        if token is not None:
            if initialize:
                sidecars = (Path(str(path) + suffix) for suffix in ("-wal", "-shm", "-journal"))
                if any(item.exists() or item.is_symlink() for item in sidecars):
                    raise ValueError("Unclaimed stage sidecar. Reconcile before continuing.")
                if not path.exists():
                    _publish(path, token)
            if not path.is_file():
                raise ValueError("Staging database missing. Reconcile before retrying.")
            with closing(connect_sqlite(path, read_only=True)) as db, db:
                db.execute("BEGIN")
                _check_setup(db, token, initialize)
        elif initialize:
            with transaction(path) as db:
                for statement in (_SCORES, _WRITES):
                    db.execute(statement.replace("CREATE TABLE", "CREATE TABLE IF NOT EXISTS"))
        elif not path.is_file():
            raise ValueError("Staging database missing. Reconcile before retrying.")

    def verify_legacy(self) -> None:
        """A tokenized stage cannot be reopened as a pre-upgrade destination."""
        with closing(connect_sqlite(self.path, read_only=True)) as db:
            _check_setup(db, None)

    def write(self, evidence: Evidence, rows: tuple[Score, ...], attempt_id: str) -> None:
        """Repeat certification writes without duplicating logical rows."""
        if self._history_only:
            raise ValueError("Legacy staging history only. Start a fresh workspace.")
        if batch_digest(rows) != evidence.rows_digest:
            raise ValueError("Wrong input batch")
        with transaction(self.path, existing=True) as db:
            _check_setup(db, self._token)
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
            _check_setup(db, self._token)
            return _read(db, evidence, attempt_id)
