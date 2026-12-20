"""Fenced scheduler writes. Shared transactions belong to the calling Scheduler.

A claim draws the workspace generation in the transaction that checked the
stored schedule. A sweep retires an expired generation. Only the current
running generation can write a stage or terminal outcome. The caller appends
notice intent and any retraining baseline before committing those transitions.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from ml_adapters.control import LeaseFence, LeaseLostError, RunJournal
from ml_contracts.retraining import RetrainingCode

#: The error recorded on an attempt whose worker stopped renewing its lease.
ABANDONED = "abandoned worker"


@dataclass(frozen=True)
class Lease:
    """A worker's claim on one occurrence attempt.

    ``generation`` is the fencing token: every claim draws a larger one from
    the workspace-wide counter, so a write guarded by ``(occurrence_id,
    generation)`` fails once another worker has taken the job over, even if
    the same owner name or attempt number were ever reused. ``claimed_at`` (on
    the scheduler's clock) starts the attempt's ``max_runtime_seconds``.
    """

    occurrence_id: str
    schedule_id: str
    attempt: int
    owner: str
    seconds: int
    generation: int
    claimed_at: datetime | None = None

    @property
    def fence(self) -> LeaseFence:
        """This lease's fencing token, for writes made outside the scheduler."""
        return LeaseFence(self.occurrence_id, self.generation)


def _stamp(value: datetime) -> str:
    """A UTC timestamp as the ISO text the control database stores."""
    return value.astimezone(UTC).isoformat()


def _require_transaction(conn: sqlite3.Connection) -> None:
    """Never split a scheduler decision from its related writes."""
    if not conn.in_transaction:
        raise RuntimeError("lease transitions require a scheduler transaction")


@dataclass(frozen=True)
class _Attempt:
    """The two records that must move together under the scheduler write lock."""

    occurrence: dict[str, object]
    attempt: dict[str, object]

    def verify(
        self,
        conn: sqlite3.Connection,
        key: str,
        number: int,
        occurrence: dict[str, object],
        attempt: dict[str, object],
    ) -> None:
        """Compare the final rows, including fields the transition must preserve."""
        expected = _Attempt(self.occurrence | occurrence, self.attempt | attempt)
        if _read(conn, key, number) != expected:
            raise sqlite3.IntegrityError("scheduler transition was not stored")


def _read(conn: sqlite3.Connection, key: str, number: int) -> _Attempt:
    """Load one occurrence and its attempt, which may predate attempt history."""
    _require_transaction(conn)
    cursor = conn.cursor()
    cursor.row_factory = sqlite3.Row
    row = cursor.execute("SELECT * FROM occurrences WHERE occurrence_id=?", [key]).fetchone()
    attempt = cursor.execute(
        "SELECT * FROM occurrence_attempts WHERE occurrence_id=? AND attempt=?", [key, number]
    ).fetchone()
    return _Attempt(dict(row or ()), dict(attempt or ()))


@contextmanager
def preserve_attempt(conn: sqlite3.Connection, key: str, number: int) -> Iterator[None]:
    """Check that writing the baseline or notice did not invalidate the result."""
    before = _read(conn, key, number)
    yield
    before.verify(conn, key, number, {}, {})


def _generation(conn: sqlite3.Connection) -> int:
    """Read the workspace counter under the claim lock."""
    row = conn.execute("SELECT lease_generation FROM scheduler_state WHERE singleton=1").fetchone()
    if row is None:
        raise sqlite3.IntegrityError("missing lease counter")
    return int(row[0])


def _running(conn: sqlite3.Connection, lease: Lease) -> _Attempt | None:
    """Distinguish a superseded lease from a broken current attempt."""
    pair = _read(conn, lease.occurrence_id, lease.attempt)
    current = pair.occurrence
    if current.get("state") != "running" or current.get("lease_generation") != lease.generation:
        return None
    if (
        current["attempts"] != lease.attempt
        or current["schedule_id"] != lease.schedule_id
        or current["lease_owner"] != lease.owner
        or pair.attempt.get("state") != "running"
        or pair.attempt["worker"] != lease.owner
    ):
        raise sqlite3.IntegrityError("inconsistent running attempt")
    return pair


def claim(
    conn: sqlite3.Connection,
    key: str,
    schedule_id: str,
    attempts: int,
    owner: str,
    seconds: int,
    now: datetime,
    allocate: Callable[[sqlite3.Connection], int],
) -> Lease | None:
    """Claim an eligible attempt. Undo a lost race including the counter increment."""
    _require_transaction(conn)
    number = attempts + 1
    before = _read(conn, key, number)
    expected = _generation(conn) + 1
    generation = allocate(conn)
    expires = _stamp(now + timedelta(seconds=seconds))
    claimed = conn.execute(
        "UPDATE occurrences SET state='running',attempts=?,error=NULL,code=NULL,"
        "next_attempt_at=NULL,lease_owner=?,lease_expires_at=?,lease_generation=? "
        "WHERE occurrence_id=? AND attempts=? AND state IN ('pending','failed')",
        [
            number,
            owner,
            expires,
            generation,
            key,
            attempts,
        ],
    ).rowcount
    if claimed != 1:
        if (
            before.occurrence.get("state") in ("pending", "failed")
            and before.occurrence.get("attempts") == attempts
        ):
            raise sqlite3.IntegrityError("eligible lease claim was not stored")
        # The with-block commits on return; undo the drawn generation's
        # increment too, so a lost race leaves the database unchanged.
        conn.rollback()
        return None
    conn.execute(
        "INSERT INTO occurrence_attempts (occurrence_id,attempt,started_at,state,worker) "
        "VALUES (?,?,?,'running',?)",
        [key, number, _stamp(now), owner],
    )
    if generation != expected or _generation(conn) != expected:
        raise sqlite3.IntegrityError("lease counter did not advance once")
    before.verify(
        conn,
        key,
        number,
        {
            "state": "running",
            "attempts": number,
            "error": None,
            "code": None,
            "next_attempt_at": None,
            "lease_owner": owner,
            "lease_expires_at": expires,
            "lease_generation": generation,
            "schedule_id": schedule_id,
        },
        {
            "occurrence_id": key,
            "attempt": number,
            "started_at": _stamp(now),
            "state": "running",
            "worker": owner,
            "finished_at": None,
            "code": None,
            "error": None,
        },
    )
    return Lease(key, schedule_id, number, owner, seconds, generation, now)


def renew(journal: RunJournal, lease: Lease, now: datetime) -> bool:
    """Extend only the generation still running on this occurrence."""
    expires = _stamp(now + timedelta(seconds=lease.seconds))
    with journal._connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        current = _running(conn, lease)
        if current is None:
            return False
        renewed = conn.execute(
            "UPDATE occurrences SET lease_expires_at=? WHERE occurrence_id=? "
            "AND lease_generation=? AND state='running'",
            [expires, lease.occurrence_id, lease.generation],
        ).rowcount
        if renewed != 1:
            raise sqlite3.IntegrityError("lease renewal was not stored")
        current.verify(conn, lease.occurrence_id, lease.attempt, {"lease_expires_at": expires}, {})
    return True


def checkpoint(
    journal: RunJournal,
    lease: Lease,
    stage: str,
    snapshot_id: str | None,
) -> None:
    """Recheck ownership in the write itself after a successful heartbeat."""
    key = lease.occurrence_id
    # A takeover can also occur between the renewal and this update.
    with journal._connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        current = _running(conn, lease)
        if current is None:
            raise LeaseLostError(
                f"lease on {key} (attempt {lease.attempt}) was taken over by another worker"
            )
        written = conn.execute(
            "UPDATE occurrences SET stage=?,snapshot_id=COALESCE(?,snapshot_id) "
            "WHERE occurrence_id=? AND lease_generation=? AND state='running'",
            [stage, snapshot_id, key, lease.generation],
        ).rowcount
        if written != 1:
            raise sqlite3.IntegrityError("checkpoint was not stored")
        changes: dict[str, object] = {"stage": stage}
        if snapshot_id is not None:
            changes["snapshot_id"] = snapshot_id
        current.verify(conn, key, lease.attempt, changes, {})


def expire(
    conn: sqlite3.Connection,
    key: str,
    attempts: int,
    now: datetime,
    code: RetrainingCode,
    retry_at: datetime | None,
    *,
    retired: bool,
) -> None:
    """Retire the attempt observed under the sweep lock, including pre-lease rows."""
    current = _read(conn, key, attempts)
    if not current.attempt and current.occurrence["lease_generation"] is not None:
        raise sqlite3.IntegrityError("missing running attempt")
    state = "coalesced" if retired else "failed"
    error = "schedule replaced" if retired else ABANDONED
    retry = None if retry_at is None else _stamp(retry_at)
    conn.execute(
        "UPDATE occurrence_attempts SET state='failed',finished_at=?,error=?,"
        "code='lease_expired' WHERE occurrence_id=? AND attempt=? AND state='running'",
        [_stamp(now), ABANDONED, key, attempts],
    )
    conn.execute(
        "UPDATE occurrences SET state=?,error=?,code=?,lease_owner=NULL,"
        "lease_expires_at=NULL,next_attempt_at=? WHERE occurrence_id=? "
        "AND state='running' AND attempts=?",
        [state, error, code, retry, key, attempts],
    )
    current.verify(
        conn,
        key,
        attempts,
        {
            "state": state,
            "error": error,
            "code": code,
            "lease_owner": None,
            "lease_expires_at": None,
            "next_attempt_at": retry,
        },
        {
            "state": "failed",
            "finished_at": _stamp(now),
            "error": ABANDONED,
            "code": "lease_expired",
        }
        if current.attempt
        else {},
    )


def _close_lost(conn: sqlite3.Connection, lease: Lease, now: datetime, message: str) -> None:
    """Only close an abandoned earlier attempt. The current number may be reused."""
    key, number = lease.occurrence_id, lease.attempt
    prior = _read(conn, key, number)
    if (
        prior.attempt.get("state") != "running"
        or prior.attempt["worker"] != lease.owner
        or prior.occurrence.get("attempts") == number
    ):
        return
    conn.execute(
        "UPDATE occurrence_attempts SET state='failed',finished_at=?,error=?,"
        "code='lease_lost' WHERE occurrence_id=? AND attempt=? AND state='running'",
        [_stamp(now), message, key, number],
    )
    prior.verify(
        conn,
        key,
        number,
        {},
        {
            "state": "failed",
            "finished_at": _stamp(now),
            "error": message,
            "code": "lease_lost",
        },
    )


def finish(
    conn: sqlite3.Connection, lease: Lease, outcome: dict[str, object], now: datetime
) -> bool:
    """Store an outcome and attempt together. Never update a successor's result."""
    current = _running(conn, lease)
    if current is None:
        _close_lost(conn, lease, now, "lease lost before the result was recorded")
        return False
    state = str(outcome["state"])
    code = outcome.get("code")
    # An alert's safe message stays in status, on the occurrence and attempt.
    error = outcome.get("error") if state == "alert" else None
    finished = _stamp(now)
    result = json.dumps(outcome)
    owned = conn.execute(
        "UPDATE occurrences SET state=?,stage='complete',result=?,error=?,code=?,"
        "lease_owner=NULL,lease_expires_at=NULL WHERE occurrence_id=? "
        "AND lease_generation=? AND state='running'",
        [state, result, error, code, lease.occurrence_id, lease.generation],
    ).rowcount
    if owned != 1:
        raise sqlite3.IntegrityError("occurrence completion was not stored")
    conn.execute(
        "UPDATE occurrence_attempts SET state=?,finished_at=?,code=?,error=? WHERE "
        "occurrence_id=? AND attempt=?",
        [state, finished, code, error, lease.occurrence_id, lease.attempt],
    )
    current.verify(
        conn,
        lease.occurrence_id,
        lease.attempt,
        {
            "state": state,
            "stage": "complete",
            "result": result,
            "error": error,
            "code": code,
            "lease_owner": None,
            "lease_expires_at": None,
        },
        {"state": state, "finished_at": finished, "code": code, "error": error},
    )
    return True


def fail(
    conn: sqlite3.Connection,
    lease: Lease,
    now: datetime,
    message: str,
    code: RetrainingCode,
    recorded: RetrainingCode,
    retry_at: datetime | None,
    *,
    watchdog: bool = False,
) -> bool:
    """Release the current generation and record its failure or timeout.

    The watchdog does nothing on takeover. A returning worker still records
    lease loss against its own attempt if the sweep has not closed it already.
    """
    current = _running(conn, lease)
    if current is None:
        if not watchdog:
            _close_lost(conn, lease, now, message)
        return False
    retry = None if retry_at is None else _stamp(retry_at)
    owned = conn.execute(
        "UPDATE occurrences SET state='failed',error=?,code=?,next_attempt_at=?,"
        "lease_owner=NULL,lease_expires_at=NULL WHERE occurrence_id=? "
        "AND lease_generation=? AND state='running'",
        [message, recorded, retry, lease.occurrence_id, lease.generation],
    ).rowcount
    if owned != 1:
        raise sqlite3.IntegrityError("occurrence failure was not stored")
    conn.execute(
        "UPDATE occurrence_attempts SET state='failed',finished_at=?,error=?,code=? "
        "WHERE occurrence_id=? AND attempt=? AND state='running'",
        [_stamp(now), message, code, lease.occurrence_id, lease.attempt],
    )
    current.verify(
        conn,
        lease.occurrence_id,
        lease.attempt,
        {
            "state": "failed",
            "error": message,
            "code": recorded,
            "next_attempt_at": retry,
            "lease_owner": None,
            "lease_expires_at": None,
        },
        {"state": "failed", "finished_at": _stamp(now), "error": message, "code": code},
    )
    return True
