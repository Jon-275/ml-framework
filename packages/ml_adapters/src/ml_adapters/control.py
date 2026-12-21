"""Versioned SQLite run journal, lease fencing tokens and a nonblocking local coordinator lock."""

from __future__ import annotations

import fcntl
import json
import os
import re
import socket
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import IO

from ml_contracts import Contract
from ml_contracts.cli_convention import make_envelope
from ml_contracts.errors import WITHHELD, ErrorEnvelope
from ml_contracts.sqlite import connect_sqlite

from .run_inventory import AttemptInventory
from .workflow_ledger import bind_request as bind_request
from .workflow_ledger import claim_request as claim_request
from .workflow_ledger import finish_request as finish_request
from .workflow_ledger import request_status as request_status


def _describe_age(seconds: float) -> str:
    """Compact lock age such as ``45s``, ``3m 4s`` or ``2h 5m``."""
    whole = max(0, int(seconds))
    if whole < 60:
        return f"{whole}s"
    if whole < 3600:
        return f"{whole // 60}m {whole % 60}s"
    return f"{whole // 3600}h {whole % 3600 // 60}m"


def _lock_holder(stream: IO[bytes]) -> str:
    """Who holds the lock, from the owner note the holder wrote into the lock file."""
    stream.seek(0)
    try:
        note = json.loads(stream.read().decode() or "{}")
        pid, host = int(note["pid"]), str(note["host"])
        acquired = datetime.fromisoformat(str(note["acquired_at"]))
    except (ValueError, KeyError, TypeError, UnicodeDecodeError):
        return "holder unknown (the lock file has no owner note)"
    age = _describe_age((datetime.now(UTC) - acquired).total_seconds())
    return f"held by pid {pid} on host {host} for {age}, since {acquired.isoformat()}"


class LockBusyError(RuntimeError):
    """Another process holds the lock: contention, not a fault, so retrying later can succeed.

    A ``RuntimeError`` subclass, so code that caught the lock's ``RuntimeError``
    before this class existed still catches it.
    """


@contextmanager
def coordinator_lock(
    root: Path, *, scope: str = "this workspace", hint: str = ""
) -> Iterator[None]:
    """Nonblocking exclusive lock on ``root/coordinator.lock``.

    The holder records its pid, host and start time in the lock file so a
    blocked caller can say who owns the lock. The OS releases the lock when
    the holder exits, so a lock file left behind by a crash does not block.

    Raises:
        LockBusyError: another process holds the lock.
    """
    root.mkdir(parents=True, exist_ok=True)
    path = root / "coordinator.lock"
    with path.open("a+b") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise LockBusyError(
                f"another job owns {scope}: {_lock_holder(stream)} (lock file: {path}). "
                "Wait for that job to finish or stop it. The lock is released automatically "
                "when its process exits; if that process is gone and the lock persists (for "
                f"example on a network file system), delete {path}.{hint}"
            ) from error
        try:
            note = {
                "pid": os.getpid(),
                "host": socket.gethostname(),
                "acquired_at": datetime.now(UTC).isoformat(),
            }
            stream.truncate(0)
            stream.write(json.dumps(note).encode())
            stream.flush()
            yield
        finally:
            stream.truncate(0)
            stream.flush()
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


# Lock directories this process's current job context holds, keyed by pid so a
# forked child does not inherit its parent's holds.
_JOB_HOLDS: ContextVar[tuple[int, frozenset[Path]]] = ContextVar(
    "ml_model_job_holds", default=(0, frozenset())
)

JOB_LOCK_DIRNAME = ".job-lock"
"""Directory inside a workspace that holds that workspace's model job lock."""


def shared_job_lock_dir() -> Path | None:
    """The opt-in host-wide job cap directory from ``ML_JOB_LOCK_DIR``, if set.

    Raises:
        ValueError: ``ML_JOB_LOCK_DIR`` is set but not an absolute path.
    """
    configured = os.environ.get("ML_JOB_LOCK_DIR")
    if not configured:
        return None
    root = Path(configured)
    if not root.is_absolute():
        raise ValueError("ML_JOB_LOCK_DIR must be an absolute shared lock directory")
    return root


@contextmanager
def _held_once(root: Path, *, scope: str, hint: str, private: bool) -> Iterator[None]:
    """Take ``coordinator_lock(root)`` unless this job context already holds it."""
    key = root.resolve()
    pid, held = _JOB_HOLDS.get()
    if pid != os.getpid():
        held = frozenset()
    if key in held:
        yield
        return
    if private:
        key.mkdir(mode=0o700, parents=True, exist_ok=True)
    with coordinator_lock(key, scope=scope, hint=hint):
        token = _JOB_HOLDS.set((os.getpid(), held | {key}))
        try:
            yield
        finally:
            _JOB_HOLDS.reset(token)


@contextmanager
def model_job_lock(workspace: Path) -> Iterator[None]:
    """Admit one logical model job per workspace; reentrant inside that job.

    The lock file is ``workspace/.job-lock/coordinator.lock``. It makes a
    multi-step job (a scheduler tick, a GTM read-compute-commit) exclusive on
    its workspace, around the non-reentrant data lock
    ``coordinator_lock(workspace)``. Jobs in different workspaces do not
    wait for each other: everything a job reads or writes is under its
    workspace.

    When ``ML_JOB_LOCK_DIR`` names an absolute directory, every job also takes
    the lock in that directory first: a host-wide cap of one job at a time
    across all workspaces that share it (a CPU and memory limit, for example a
    shared ``/locks`` volume in containers). The workspace lock is still taken,
    so two runners with different ``ML_JOB_LOCK_DIR`` values cannot run on one
    workspace at once.

    Both locks are nonblocking: a job that cannot take one fails at once with
    ``RuntimeError`` naming the holder. A nested ``model_job_lock`` in the
    same thread and process is reentrant for a lock already held; another
    thread or process is a different job.

    Raises:
        LockBusyError: another job holds the workspace lock or the shared cap
            (a ``RuntimeError``).
        ValueError: ``ML_JOB_LOCK_DIR`` is set but not absolute.
    """
    shared = shared_job_lock_dir()
    root = workspace.resolve()
    with ExitStack() as stack:
        if shared is not None:
            stack.enter_context(
                _held_once(
                    shared,
                    scope=(
                        f"the host-wide ML job cap in ML_JOB_LOCK_DIR={shared} "
                        "(one model job at a time across every workspace sharing it)"
                    ),
                    hint=(
                        " Unset ML_JOB_LOCK_DIR to let jobs in different workspaces run "
                        "side by side; jobs on one workspace always serialise."
                    ),
                    private=True,
                )
            )
        stack.enter_context(
            _held_once(
                root / JOB_LOCK_DIRNAME,
                scope=f"the job lock of workspace {root} (one model job per workspace)",
                hint="",
                private=False,
            )
        )
        yield


#: Columns added by control database version 5: (table-info query, column, statement).
_RETRAINING_COLUMNS: tuple[tuple[str, str, str], ...] = (
    (
        "PRAGMA table_info(occurrences)",
        "lease_owner",
        "ALTER TABLE occurrences ADD COLUMN lease_owner TEXT",
    ),
    (
        "PRAGMA table_info(occurrences)",
        "lease_expires_at",
        "ALTER TABLE occurrences ADD COLUMN lease_expires_at TEXT",
    ),
    (
        "PRAGMA table_info(occurrences)",
        "next_attempt_at",
        "ALTER TABLE occurrences ADD COLUMN next_attempt_at TEXT",
    ),
    ("PRAGMA table_info(occurrences)", "code", "ALTER TABLE occurrences ADD COLUMN code TEXT"),
    (
        "PRAGMA table_info(occurrence_attempts)",
        "worker",
        "ALTER TABLE occurrence_attempts ADD COLUMN worker TEXT",
    ),
    (
        "PRAGMA table_info(occurrence_attempts)",
        "code",
        "ALTER TABLE occurrence_attempts ADD COLUMN code TEXT",
    ),
    (
        "PRAGMA table_info(schedules)",
        "last_labelled",
        "ALTER TABLE schedules ADD COLUMN last_labelled TEXT",
    ),
)


#: Columns added by control database version 6: the lease fencing token.
#: ``scheduler_state.lease_generation`` is the workspace-wide counter every claim
#: increments; ``occurrences.lease_generation`` is the generation of the claim
#: that holds (or last held) the occurrence. A row claimed before version 6 keeps
#: ``NULL``: no fence matches it, and its next claim gets a real generation.
_LEASE_GENERATION_COLUMNS: tuple[tuple[str, str, str], ...] = (
    (
        "PRAGMA table_info(occurrences)",
        "lease_generation",
        "ALTER TABLE occurrences ADD COLUMN lease_generation INTEGER",
    ),
    (
        "PRAGMA table_info(scheduler_state)",
        "lease_generation",
        "ALTER TABLE scheduler_state ADD COLUMN lease_generation INTEGER NOT NULL DEFAULT 0",
    ),
)

#: Tables added by control database version 7: the durable notice outbox.
#: Each scheduler notice is written here in the same transaction as the
#: attempt it describes, then delivered after commit and retried until sent
#: (at-least-once). ``state`` is ``pending`` (not yet delivered), ``sent`` or
#: ``dead`` (every delivery attempt failed); ``claimed_until`` is a short claim
#: a deliverer takes, so two processes do not send one notice at once.
_NOTICE_STATEMENTS: tuple[str, ...] = (
    """CREATE TABLE IF NOT EXISTS notices (notice_id TEXT PRIMARY KEY,
        created_at TEXT NOT NULL, payload TEXT NOT NULL,
        state TEXT NOT NULL CHECK(state IN ('pending','sent','dead')),
        attempts INTEGER NOT NULL DEFAULT 0, next_attempt_at TEXT, claimed_until TEXT,
        last_error TEXT, sent_at TEXT)""",
    "CREATE INDEX IF NOT EXISTS notices_by_state ON notices(state, next_attempt_at)",
)

#: Columns added by control database version 8: a version on the daemon switch.
#: Every write of ``scheduler_state.enabled`` increments ``switch_version``, so a
#: starting daemon can claim the switch only if no one (``schedule-stop``)
#: changed it since the daemon read it (compare and set).
_SWITCH_VERSION_COLUMNS: tuple[tuple[str, str, str], ...] = (
    (
        "PRAGMA table_info(scheduler_state)",
        "switch_version",
        "ALTER TABLE scheduler_state ADD COLUMN switch_version INTEGER NOT NULL DEFAULT 0",
    ),
)

#: The control database version this code writes.
CONTROL_VERSION = 8

#: A failure stored as ``"<ExceptionType>: <message>"`` by code before version 6.
_QUOTED_FAILURE = re.compile(r"^([A-Za-z_][A-Za-z0-9_.]*): ")

#: The tables and columns where earlier code stored exception messages.
_FAILURE_COLUMNS: tuple[tuple[str, str], ...] = (
    ("runs", "error"),
    ("attempts", "error"),
    ("occurrences", "error"),
    ("occurrence_attempts", "error"),
)


def _withhold_stored_messages(connection: sqlite3.Connection) -> None:
    """Replace each stored ``"<Type>: <message>"`` failure with its type alone.

    Code before version 6 stored an exception's message, which can quote the
    rows a job read (a customer email in a parse error, say). The type stays,
    the message is dropped. The fixed texts the scheduler writes itself
    (``abandoned worker``, ``interrupted: <Type>``, lease and activation
    messages) have no ``<Type>: `` prefix, or are kept explicitly, so they
    are left as they are. The caller holds the write transaction.
    """
    # Table and column names come from the constant _FAILURE_COLUMNS, never input.
    for table, column in _FAILURE_COLUMNS:
        rows = connection.execute(
            f"SELECT rowid,{column} FROM {table} WHERE {column} LIKE '%: %'"  # nosec B608
        ).fetchall()
        for rowid, text in rows:
            match = _QUOTED_FAILURE.match(str(text))
            if match is None or match.group(1) == "interrupted":
                continue
            connection.execute(
                f"UPDATE {table} SET {column}=? WHERE rowid=?",  # nosec B608
                [f"{match.group(1)} ({WITHHELD})", rowid],
            )


def _add_columns(
    connection: sqlite3.Connection,
    version: int,
    columns: tuple[tuple[str, str, str], ...],
    then: Callable[[sqlite3.Connection], None] | None = None,
) -> None:
    """Migrate to ``version`` by adding ``columns``, once, even when processes race.

    Two processes can both read the old version before either migrates. The
    version is therefore read again after ``BEGIN IMMEDIATE``, and each column
    is added only if it is missing, so the second process finds the work done.
    ``then``, if given, runs in the same transaction after the columns exist.
    """
    connection.execute("BEGIN IMMEDIATE")
    try:
        if connection.execute("PRAGMA user_version").fetchone()[0] < version:
            for info, column, statement in columns:
                if column not in {row[1] for row in connection.execute(info)}:
                    connection.execute(statement)
            if then is not None:
                then(connection)
            connection.execute(f"PRAGMA user_version={int(version)}")
        connection.execute("COMMIT")
    except BaseException:
        # SQLite ends the transaction itself on some errors (I/O, disk full); a
        # raw ROLLBACK would then raise and hide the original error, but
        # Connection.rollback() is a no-op when no transaction is open.
        connection.rollback()
        raise


class RunNotFoundError(LookupError):
    """No run with the requested id is recorded in the run journal.

    It carries its own ``RUN_NOT_FOUND`` envelope (field ``run-id``), the code
    every platform CLI uses for an unknown run, and the recent run ids, so a
    CLI can say which runs do exist.
    """

    def __init__(self, run_id: str, database: Path, recent: tuple[str, ...]) -> None:
        """Create the error for ``run_id`` in the journal at ``database``."""
        self.run_id = run_id
        self.workspace = database.parent
        self.recent = recent
        hint = "recent runs: " + ", ".join(recent) if recent else "no runs are recorded there yet"
        self.message = f"no run {run_id!r} in {self.workspace}; {hint}"
        super().__init__(self.message)

    def __str__(self) -> str:
        """The message (not ``LookupError``'s quoted form)."""
        return self.message

    @property
    def envelope(self) -> ErrorEnvelope:
        """The error as a ``RUN_NOT_FOUND`` envelope naming the ``run-id`` option."""
        return make_envelope("RUN_NOT_FOUND", self.message, "run-id", self.run_id[:128])


#: The table-creating steps to versions 1 to 4: (version reached, statements).
#: Every statement is idempotent, and :func:`_migrate` runs a step only while
#: the version it re-reads under the write lock is below the step's.
_CREATE_STEPS: tuple[tuple[int, tuple[str, ...]], ...] = (
    (
        1,
        (
            """CREATE TABLE IF NOT EXISTS runs (run_id TEXT PRIMARY KEY, binding TEXT NOT NULL,
                state TEXT NOT NULL CHECK(state IN ('running','succeeded','failed')),
                attempts INTEGER NOT NULL, result_json TEXT, error TEXT)""",
            """CREATE TABLE IF NOT EXISTS attempts(
                run_id TEXT NOT NULL,attempt INTEGER NOT NULL,
                state TEXT NOT NULL CHECK(state IN ('running','succeeded','failed')),
                started_at TEXT NOT NULL, finished_at TEXT, error TEXT,
                PRIMARY KEY(run_id, attempt), FOREIGN KEY(run_id) REFERENCES runs(run_id))""",
        ),
    ),
    (
        2,
        (
            """CREATE TABLE IF NOT EXISTS releases(
                release_id TEXT PRIMARY KEY, model_id TEXT NOT NULL,
                artifact TEXT NOT NULL, payload TEXT NOT NULL)""",
            """CREATE TABLE IF NOT EXISTS active_models (model_id TEXT PRIMARY KEY,
                generation INTEGER NOT NULL,
                release_id TEXT NOT NULL, predecessor_id TEXT,
                FOREIGN KEY(release_id) REFERENCES releases(release_id))""",
            """CREATE TABLE IF NOT EXISTS release_events (operation_id TEXT PRIMARY KEY,
                binding TEXT NOT NULL,
                payload TEXT NOT NULL)""",
            """CREATE TABLE IF NOT EXISTS schedules(
                schedule_id TEXT PRIMARY KEY, model_id TEXT NOT NULL,
                config TEXT NOT NULL, config_digest TEXT NOT NULL, enabled INTEGER NOT NULL,
                next_due TEXT NOT NULL, last_input TEXT)""",
            """CREATE UNIQUE INDEX IF NOT EXISTS one_enabled_schedule_per_model
                ON schedules(model_id) WHERE enabled=1""",
            """CREATE TABLE IF NOT EXISTS occurrences (occurrence_id TEXT PRIMARY KEY,
                schedule_id TEXT NOT NULL,
                config TEXT NOT NULL, due_at TEXT NOT NULL, observed_at TEXT NOT NULL,
                state TEXT NOT NULL, missed INTEGER NOT NULL, coalesced_into TEXT,
                attempts INTEGER NOT NULL DEFAULT 0, stage TEXT NOT NULL DEFAULT 'pending',
                snapshot_id TEXT, result TEXT, error TEXT)""",
            """CREATE TABLE IF NOT EXISTS scheduler_state(
                singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                enabled INTEGER NOT NULL)""",
            # Named columns: later versions add columns with defaults.
            "INSERT OR IGNORE INTO scheduler_state (singleton,enabled) VALUES (1,0)",
        ),
    ),
    (
        3,
        (
            """CREATE TABLE IF NOT EXISTS occurrence_attempts (occurrence_id TEXT NOT NULL,
                attempt INTEGER NOT NULL, started_at TEXT NOT NULL, finished_at TEXT,
                state TEXT NOT NULL, error TEXT,
                PRIMARY KEY(occurrence_id,attempt))""",
        ),
    ),
    (
        4,
        (
            """CREATE TABLE IF NOT EXISTS scoring_pins (run_id TEXT PRIMARY KEY,
                input_binding TEXT NOT NULL,active_json TEXT NOT NULL)""",
        ),
    ),
)


def _run_statements(statements: tuple[str, ...]) -> Callable[[sqlite3.Connection], None]:
    """A migration step that executes ``statements`` in the caller's transaction."""

    def run(connection: sqlite3.Connection) -> None:
        """Execute each statement in order."""
        for statement in statements:
            connection.execute(statement)

    return run


def _migrate(connection: sqlite3.Connection, version: int) -> None:
    """Bring a database last read at ``version`` to :data:`CONTROL_VERSION`.

    ``version`` may be stale: another process can finish some or all of the
    upgrade after it was read. Every step therefore re-reads the version under
    its own write lock (:func:`_add_columns`) and does nothing once the
    database has reached it, so no step runs twice and the version never goes
    down.
    """
    for target, statements in _CREATE_STEPS:
        if version < target:
            _add_columns(connection, target, (), _run_statements(statements))
    if version < 5:
        # Scheduled retraining (INT-7, INT-10): a lease per running
        # occurrence, a persisted backoff, a failure code per attempt and
        # the labelled rows of the last completed retrain.
        _add_columns(connection, 5, _RETRAINING_COLUMNS)
    if version < 6:
        # Lease fencing tokens: a workspace-wide generation counter and the
        # generation of each occurrence's claim, so activation can be
        # conditional on the lease still being current. Stored failures also
        # lose any exception message they quoted.
        _add_columns(connection, 6, _LEASE_GENERATION_COLUMNS, _withhold_stored_messages)
    if version < 7:
        # A durable outbox of scheduler notices, so a notice whose delivery
        # fails is kept and retried instead of being lost (F2).
        _add_columns(connection, 7, (), _run_statements(_NOTICE_STATEMENTS))
    if version < 8:
        # A version on the daemon switch, so a daemon still starting cannot
        # undo a schedule-stop that landed while it waited for the database.
        _add_columns(connection, 8, _SWITCH_VERSION_COLUMNS)


class LeaseLostError(RuntimeError):
    """This worker's lease on a scheduled job was taken over; it must stop writing."""


class StaleLeaseError(LeaseLostError):
    """A write fenced by a lease generation that is no longer current was refused.

    Raised from inside the write's own transaction, before anything is
    written, so a refused write leaves the database exactly as it was.

    Attributes:
        occurrence_id: The scheduled occurrence the lease was on.
        generation: The stale generation the writer presented.
    """

    def __init__(self, occurrence_id: str, generation: int) -> None:
        """Name the occurrence and the generation that is no longer current."""
        super().__init__(
            f"lease on {occurrence_id} (generation {generation}) is no longer current: "
            "another worker has taken the job over, so this write was refused"
        )
        self.occurrence_id = occurrence_id
        self.generation = generation


@dataclass(frozen=True)
class LeaseFence:
    """The fencing token of a scheduler lease: an occurrence and the claim's generation.

    Every claim draws the next value of one workspace-wide counter, so a
    takeover always holds a larger generation than the claim it replaced. A
    write guarded by this fence commits only while the occurrence is still
    running under exactly this generation.
    """

    occurrence_id: str
    generation: int

    def check(self, connection: sqlite3.Connection) -> None:
        """Raise unless this fence's lease is current, inside the caller's write transaction.

        The caller must already hold a write transaction (``BEGIN IMMEDIATE``)
        on ``connection`` and make its fenced write in that same transaction,
        so no takeover can commit between this check and the write.

        Raises:
            RuntimeError: ``connection`` has no open transaction.
            StaleLeaseError: the occurrence is no longer running under this
                generation (taken over, swept or finished).
        """
        if not connection.in_transaction:
            raise RuntimeError("a lease fence is checked inside the fenced write's transaction")
        current = connection.execute(
            "SELECT 1 FROM occurrences WHERE occurrence_id=? AND state='running' "
            "AND lease_generation=?",
            [self.occurrence_id, self.generation],
        ).fetchone()
        if current is None:
            raise StaleLeaseError(self.occurrence_id, self.generation)


def next_lease_generation(connection: sqlite3.Connection) -> int:
    """Draw the next lease generation from the workspace-wide counter.

    Call it inside the claim's write transaction: the counter only increases,
    so every claim, of any occurrence by any worker, gets a larger generation
    than every claim committed before it.

    Raises:
        RuntimeError: ``connection`` has no open transaction.
    """
    if not connection.in_transaction:
        raise RuntimeError("lease generations are drawn inside the claim's transaction")
    connection.execute(
        "UPDATE scheduler_state SET lease_generation=lease_generation+1 WHERE singleton=1"
    )
    return int(
        connection.execute(
            "SELECT lease_generation FROM scheduler_state WHERE singleton=1"
        ).fetchone()[0]
    )


@dataclass(frozen=True)
class RunStart:
    """A run attempt's number, and the stored result when the run already succeeded."""

    attempt: int
    cached_json: str | None


class RunJournal:
    """The versioned control database: runs, releases, schedules and leases.

    Opening it migrates an older database to :data:`CONTROL_VERSION`.
    """

    def __init__(self, database: Path) -> None:
        """Open ``database``, creating or migrating it to the current version.

        Raises:
            ValueError: the database has a version this code does not know.
        """
        self.database = database
        database.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version not in range(CONTROL_VERSION + 1):
                raise ValueError("unsupported control database version")
            _migrate(connection, version)

    @contextmanager
    def _connect(self, timeout: float = 10) -> Iterator[sqlite3.Connection]:
        """A connection that commits on success, rolls back on error and is closed after.

        Args:
            timeout: Seconds to wait for a lock held by another connection.
        """
        connection = connect_sqlite(self.database, timeout=timeout)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def begin(self, run_id: str, binding: str, *, reusable: bool = True) -> RunStart:
        """Start the next attempt of ``run_id``, or return its stored success.

        Args:
            run_id: The run.
            binding: The digest of everything the run is built from.
            reusable: ``False`` for a run whose stored success must never be
                returned (a model a registered factory builds): a succeeded
                run then starts a new attempt and is rebuilt.

        Raises:
            ValueError: ``run_id`` is already bound to different inputs.
        """
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            previous = connection.execute(
                "SELECT binding, state, attempts, result_json FROM runs WHERE run_id=?", [run_id]
            ).fetchone()
            now = datetime.now(UTC).isoformat()
            if previous is not None:
                old_binding, state, count, result = previous
                if old_binding != binding:
                    raise ValueError(
                        "run ID already binds another configuration, snapshot or environment"
                    )
                if state == "succeeded" and reusable:
                    return RunStart(int(count), str(result))
                # Caller holds the coordinator lock, so a running attempt is abandoned.
                connection.execute(
                    """UPDATE attempts SET state='failed', finished_at=?,
                    error='interrupted before reconciliation' WHERE run_id=? AND state='running'""",
                    [now, run_id],
                )
                attempt = int(count) + 1
                connection.execute(
                    """UPDATE runs SET state='running', attempts=?, error=NULL,
                    result_json=NULL WHERE run_id=?""",
                    [attempt, run_id],
                )
            else:
                attempt = 1
                connection.execute(
                    "INSERT INTO runs VALUES (?, ?, 'running', 1, NULL, NULL)", [run_id, binding]
                )
            connection.execute(
                "INSERT INTO attempts VALUES (?, ?, 'running', ?, NULL, NULL)",
                [run_id, attempt, now],
            )
            return RunStart(attempt, None)

    def finish(
        self,
        run_id: str,
        attempt: int,
        result_json: str | Contract,
        *,
        inventory: AttemptInventory | None = None,
        scoring: tuple[str, str, str] | None = None,
    ) -> None:
        """Commit a training contract and matching inventory, or a legacy string alone.

        For scoring, pass the run binding, input binding and original serialized pin.
        Pass the contract itself for training. A string lacks the type needed to
        check its digest. A mismatched pair raises ValueError before any write.
        """
        if scoring is not None and inventory is not None:
            raise ValueError("choose training inventory or scoring binding")
        if inventory is None:
            if not isinstance(result_json, str):
                raise ValueError("typed result requires an inventory")
            payload = result_json
        else:
            if not isinstance(result_json, Contract):
                raise ValueError("inventory requires a typed result")
            if (inventory.run_id, inventory.attempt) != (run_id, attempt):
                raise ValueError("inventory identifies another attempt")
            # Check the exact bytes being saved, including any mutable nested values.
            payload = result_json.model_dump_json()
            checked = type(result_json).model_validate_json(payload)
            if checked.model_dump().get("run_id") != run_id:
                raise ValueError("result belongs to another run")
            if checked.digest() != inventory.result_digest:
                raise ValueError("inventory result digest does not match")
        self._finish(run_id, attempt, "succeeded", payload, None, inventory, scoring)

    def fail(self, run_id: str, attempt: int, error: str) -> None:
        """Record ``attempt`` of ``run_id`` as failed with ``error`` (truncated)."""
        self._finish(run_id, attempt, "failed", None, error[:2048])

    def _finish(
        self,
        run_id: str,
        attempt: int,
        state: str,
        result: str | None,
        error: str | None,
        inventory: AttemptInventory | None = None,
        scoring: tuple[str, str, str] | None = None,
    ) -> None:
        """Close the current running ``attempt`` of ``run_id`` with ``state``.

        Raises:
            ValueError: ``attempt`` is not the current running attempt.
        """
        with self._connect() as connection:
            binding = inventory.binding if inventory is not None else None
            cursor = connection.execute(
                """UPDATE runs SET state=?, result_json=?, error=?
                WHERE run_id=? AND attempts=? AND state='running'
                AND (? IS NULL OR binding=?)""",
                [state, result, error, run_id, attempt, binding, binding],
            )
            if cursor.rowcount != 1:
                raise ValueError("run attempt is not current and running")
            detail = connection.execute(
                """UPDATE attempts SET state=?, finished_at=?, error=?
                WHERE run_id=? AND attempt=? AND state='running'
                AND finished_at IS NULL AND error IS NULL
                AND attempt=(SELECT max(attempt) FROM attempts WHERE run_id=?)""",
                [state, datetime.now(UTC).isoformat(), error, run_id, attempt, run_id],
            )
            if detail.rowcount != 1:
                raise ValueError("missing or inconsistent running attempt")
            if scoring is not None:
                expected_binding, input_binding, active = scoring
                pins = connection.execute(
                    "SELECT input_binding,active_json FROM scoring_pins WHERE run_id=?", [run_id]
                ).fetchmany(2)
                saved = connection.execute(SAVED_RUN, [run_id]).fetchmany(2)
                if pins != [(input_binding, active)] or saved != [
                    (run_id, expected_binding, attempt, result)
                ]:
                    raise ValueError("inconsistent scoring pin or completed attempt")
            if inventory is not None:
                # Only new training completions supply this record. Opening an older
                # workspace never fills its history from the current installation.
                connection.execute(
                    """CREATE TABLE IF NOT EXISTS run_inventories(
                       run_id TEXT NOT NULL, attempt INTEGER NOT NULL,
                       payload TEXT NOT NULL, digest TEXT NOT NULL,
                       PRIMARY KEY(run_id, attempt),
                       FOREIGN KEY(run_id, attempt) REFERENCES attempts(run_id, attempt))"""
                )
                expected = (run_id, attempt, inventory.model_dump_json(), inventory.digest())
                stored = connection.execute(
                    """INSERT INTO run_inventories(run_id, attempt, payload, digest)
                       VALUES (?, ?, ?, ?)""",
                    expected,
                )
                if stored.rowcount != 1:
                    raise ValueError("missing attempt inventory")
                # AFTER triggers can change either side without affecting the insert count.
                rows = connection.execute(
                    """SELECT run_id, attempt, payload, digest FROM run_inventories
                       WHERE run_id=? AND attempt=?""",
                    (run_id, attempt),
                ).fetchmany(2)
                completed = connection.execute(SAVED_RUN, (run_id,)).fetchmany(2)
                if rows != [expected] or completed != [(run_id, binding, attempt, result)]:
                    raise ValueError("inconsistent inventory or completed attempt")

    def status(self, run_id: str) -> dict[str, object]:
        """The state, attempt count and last error of run ``run_id``.

        Raises:
            RunNotFoundError: no run ``run_id`` is recorded in this journal.
        """
        with self._connect() as connection:
            row = connection.execute(
                "SELECT state, attempts, error FROM runs WHERE run_id=?", [run_id]
            ).fetchone()
        if row is None:
            raise RunNotFoundError(run_id, self.database, self.run_ids())
        return {"run_id": run_id, "state": row[0], "attempts": row[1], "error": row[2]}

    def run_ids(self, limit: int = 10) -> tuple[str, ...]:
        """Up to ``limit`` recorded run ids, the most recently started first."""
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT runs.run_id FROM runs LEFT JOIN attempts USING (run_id)
                GROUP BY runs.run_id ORDER BY MAX(attempts.started_at) DESC, runs.run_id
                LIMIT ?""",
                [limit],
            ).fetchall()
        return tuple(str(row[0]) for row in rows)

    def completed(self, run_id: str) -> str:
        """The stored result JSON of succeeded run ``run_id``.

        Raises:
            ValueError: the run has not succeeded.
        """
        with self._connect() as connection:
            row = connection.execute(
                "SELECT result_json FROM runs WHERE run_id=? AND state='succeeded'", [run_id]
            ).fetchone()
            if row is None or row[0] is None:
                raise ValueError("run is not successfully completed")
            return str(row[0])


@dataclass(frozen=True)
class SavedRun:
    """A committed result from a stopped, checkpointed journal copy."""

    run_id: str
    binding: str
    attempt: int
    result_json: str


SAVED_RUN = """
SELECT r.run_id, r.binding, r.attempts, r.result_json
FROM runs AS r JOIN attempts AS a ON a.run_id=r.run_id AND a.attempt=r.attempts
WHERE r.run_id=? AND r.state='succeeded' AND a.state='succeeded'
AND r.error IS NULL AND a.error IS NULL AND typeof(a.finished_at)='text'
AND length(trim(a.finished_at, char(9,10,11,12,13,32)))>0
AND r.attempts>0 AND typeof(r.attempts)='integer'
AND r.attempts=(SELECT max(attempt) FROM attempts WHERE run_id=r.run_id)
"""


@contextmanager
def _checkpoint(database: Path) -> Iterator[sqlite3.Connection]:
    """Read a private, stopped copy without creating journals or applying migrations."""
    from contextlib import closing

    if database.is_symlink() or not database.is_file():
        raise ValueError("expected a regular database copy")
    for suffix in ("-wal", "-shm", "-journal"):
        sibling = database.with_name(database.name + suffix)
        if sibling.is_symlink() or sibling.exists():
            raise ValueError("expected a checkpointed database copy")
    uri = database.resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(connect_sqlite(uri, uri=True, wal=False, timeout=1)) as db:
        if db.execute("PRAGMA user_version").fetchone()[0] not in range(1, CONTROL_VERSION + 1):
            raise ValueError("unsupported control database version")
        yield db


def saved_run(database: Path, run_id: str) -> SavedRun:
    """Read one finished attempt on a trusted offline copy without upgrading it.

    Never pass a live database. Immutable mode disables change detection
    and locking. Require a checkpointed copy with no adjacent journals.
    """
    with _checkpoint(database) as db:
        matches = db.execute(SAVED_RUN, (run_id,)).fetchmany(2)
        if len(matches) != 1:
            raise ValueError("missing or inconsistent completed attempt")
        key, binding, number, payload = matches[0]
        if (
            key != run_id
            or not isinstance(binding, str)
            or not isinstance(payload, str)
            or not payload
        ):
            raise ValueError("malformed completed attempt")
        return SavedRun(key, binding, number, payload)


def saved_inventory(database: Path, run_id: str, attempt: int) -> AttemptInventory | None:
    """Read the exact attempt record from a checkpoint. Legacy attempts may lack it."""
    if type(attempt) is not int or attempt < 1:
        raise ValueError("invalid inventory attempt")
    with _checkpoint(database) as db:
        relation = db.execute(
            "SELECT type FROM sqlite_schema WHERE name='run_inventories' COLLATE NOCASE"
        ).fetchall()
        if not relation:
            return None
        if relation != [("table",)]:
            raise ValueError("invalid inventory table")
        rows = db.execute(
            """SELECT payload, digest FROM run_inventories WHERE run_id=? AND attempt=?""",
            (run_id, attempt),
        ).fetchmany(2)
        if not rows:
            return None
        if len(rows) != 1:
            raise ValueError("ambiguous attempt inventory")
        payload, digest = rows[0]
        try:
            record = AttemptInventory.model_validate_json(payload)
            if (
                record.run_id != run_id
                or record.attempt != attempt
                or record.model_dump_json() != payload
                or record.digest() != digest
            ):
                raise ValueError
        except (TypeError, ValueError):
            raise ValueError("invalid attempt inventory") from None
        return record
