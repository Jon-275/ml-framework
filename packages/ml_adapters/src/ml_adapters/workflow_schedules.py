"""Fenced series updates in the same private transaction as each queued job."""

from collections.abc import Callable
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from sqlite3 import Connection
from typing import Literal

from ml_contracts.base import ContractBase, Digest
from ml_contracts.sqlite import connect_sqlite
from ml_contracts.workflow import Instant, Name, RequestBinding, Schedule

from . import workflow_ledger as ledger


class Occurrence(ContractBase):
    """Dispatch is an acceptance record only. Completion remains in the job journal."""

    due: Instant
    observed: Instant
    state: Literal["missed", "overlap", "queued"]
    job_id: Name | None = None


class Series(ContractBase):
    """Verified daily cursor and immutable submission template."""

    schedule_id: Name
    config: Digest
    calendar: Schedule
    template: RequestBinding
    config_bytes: Digest
    started: Instant
    due: Instant
    stopped: Instant | None = None
    stop_id: Name | None = None
    history: tuple[Occurrence, ...] = ()


def _read(db: Connection, workspace: str) -> tuple[Series, ...]:
    """Check persisted commitments before using a cursor or replaying a command."""
    if not db.execute(
        "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='workflow_series'"
    ).fetchone():
        return ()
    rows = db.execute(
        "SELECT id,start,stop,payload,digest FROM workflow_series WHERE workspace=?", (workspace,)
    )
    result = []
    for identity, start, stop, payload, digest in rows:
        item = Series.model_validate_json(payload)
        if (
            item.schedule_id,
            item.template.workspace,
            item.template.request_id,
            item.stop_id,
            item.digest(),
        ) != (identity, workspace, start, stop, digest):
            raise ValueError("Invalid schedule commitment.")
        result.append(item)
    return tuple(result)


def read(root: Path, workspace: str, authorize: ledger.Authorize) -> tuple[Series, ...]:
    """Return a consistent read without schema changes, host registration or claims."""
    with ledger._local():
        path = root / "workflow.sqlite"
        if not ledger._regular(path):
            return ()
        ledger._check(path, create=False)
        with closing(connect_sqlite(path, read_only=True, timeout=3)) as db, db:
            db.execute("BEGIN")
            ledger._version(db)
            result = _read(db, workspace)
            for item in result:
                ledger._allow(item.template, authorize)
            return result


def _unused(db: Connection, workspace: str, name: str) -> None:
    """Never confuse a control replay with ordinary job submission."""
    if (
        ledger._reserved(db, workspace, name)
        or ledger._command(db, workspace, name)
        or ledger._history(db, workspace, request_id=name)
    ):
        raise ledger.RequestConflict("Request ID already used.")


def _save(db: Connection, item: Series, authorize: ledger.Authorize) -> Series:
    """Update only the verified series selected by stop or advance."""
    changed = db.execute(
        """UPDATE workflow_series SET stop=?,payload=?,digest=?
        WHERE workspace=? AND id=? AND start=?""",
        (
            item.stop_id,
            item.model_dump_json(),
            item.digest(),
            item.template.workspace,
            item.schedule_id,
            item.template.request_id,
        ),
    )
    if changed.rowcount != 1:
        raise ValueError("Invalid schedule commitment.")
    ledger._allow(item.template, authorize)
    return item


def register(root: Path, item: Series, authorize: ledger.Authorize) -> Series:
    """Only this explicit call can install the additive schedule table."""
    binding = item.template
    ledger._allow(binding, authorize)
    with ledger._write(root, create=True) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS workflow_series(
            workspace TEXT NOT NULL,id TEXT NOT NULL,start TEXT NOT NULL,stop TEXT,
            payload TEXT NOT NULL,digest TEXT NOT NULL,
            PRIMARY KEY(workspace,id),UNIQUE(workspace,start),UNIQUE(workspace,stop)) STRICT""")
        rows = _read(db, binding.workspace)
        for row in rows:
            if binding.request_id == row.template.request_id:
                if (row.config, row.template) != (item.config, binding):
                    raise ledger.RequestConflict("Changed schedule request.")
                ledger._allow(row.template, authorize)
                return row
        for row in rows:
            if item.schedule_id == row.schedule_id:
                raise ledger.RequestConflict("Schedule ID already used.")
            if item.config == row.config and row.stopped is None:
                raise ledger.RequestConflict("Stop the existing schedule before replacement.")
        _unused(db, binding.workspace, binding.request_id)
        db.execute(
            "INSERT INTO workflow_series VALUES(?,?,?,?,?,?)",
            (
                binding.workspace,
                item.schedule_id,
                binding.request_id,
                item.stop_id,
                item.model_dump_json(),
                item.digest(),
            ),
        )
        ledger._allow(binding, authorize)
        return item


def _select(db: Connection, workspace: str, identity: str) -> Series:
    """Select one latest series by workspace and durable ID."""
    for item in _read(db, workspace):
        if item.schedule_id == identity:
            return item
    raise LookupError("Unknown schedule.")


def stop(
    root: Path, workspace: str, identity: str, name: str, now: datetime, authorize: ledger.Authorize
) -> Series:
    """Fence future dispatch and preserve existing links after a lost response."""
    with ledger._write(root, create=False) as db:
        item = _select(db, workspace, identity)
        ledger._allow(item.template, authorize)
        if name == item.stop_id:
            return item
        _unused(db, workspace, name)
        if item.stopped or now < (item.history[-1].observed if item.history else item.started):
            raise ledger.RequestConflict("Schedule stopped or clock reversed.")
        return _save(db, item.model_copy(update={"stopped": now, "stop_id": name}), authorize)


def _overlap(db: Connection, item: Series) -> bool:
    """A job that finished after the due instant still overlapped that occurrence."""
    for event in reversed(item.history):
        if event.job_id:
            jobs = ledger._history(db, item.template.workspace, job_id=event.job_id)
            if not jobs:
                raise ValueError("Missing scheduled job.")
            at_due = next((row for row in reversed(jobs) if row.updated_at <= item.due), jobs[0])
            return any(
                row.state in {"queued", "running", "cancelling"} for row in (at_due, jobs[-1])
            )
    return False


def advance(
    root: Path,
    expected: Series,
    following: datetime,
    submission: RequestBinding | None,
    clock: Callable[[], datetime],
    authorize: ledger.Authorize,
) -> Series:
    """Publish one occurrence and its job together, fencing disabled or stale plans."""
    key = expected.template.workspace
    with ledger._write(root, create=False) as db:
        item = _select(db, key, expected.schedule_id)
        ledger._allow(item.template, authorize)
        if item != expected or item.stopped:
            return item
        now = clock()
        if now < item.due or following <= item.due:
            raise ValueError("Invalid schedule clock.")
        if now >= item.due + timedelta(seconds=60):
            event = Occurrence(due=item.due, observed=now, state="missed")
        elif _overlap(db, item):
            event = Occurrence(due=item.due, observed=now, state="overlap")
        else:
            if (
                submission is None
                or submission.operation != "submit"
                or submission.cutoff > item.due
                or submission
                != item.template.model_copy(update={"request_id": submission.request_id})
            ):
                raise ledger.RequestConflict("Scheduled inputs changed.")
            ledger._allow(submission, authorize)
            _unused(db, key, submission.request_id)
            job = ledger._insert(db, submission, authorize)
            event = Occurrence(due=item.due, observed=now, state="queued", job_id=job.job_id)
        updated = item.model_copy(update={"due": following, "history": (*item.history, event)})
        return _save(db, updated, authorize)
