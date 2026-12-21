"""Recover execution requests in a trusted private workspace, independently of 1.x stores.

The service supplies a sealed binding and a current, nonblocking authorization predicate.
The latter runs inside short transactions and must never wait on external locks. Callers
acquire any host, job and workspace locks before entering this adapter. The sidecar uses
rollback journaling so a read-only connection never needs to create WAL companions.
"""

from __future__ import annotations

import os
import sqlite3
import stat
import tempfile
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from typing import Literal
from uuid import uuid4

from ml_contracts.base import ContractBase, Digest, canonical_digest
from ml_contracts.sqlite import connect_sqlite
from ml_contracts.workflow import Instant, Name, RequestBinding

type Authorize = Callable[[RequestBinding], bool]
type Failure = Literal["INTERRUPTED", "EXECUTION_FAILED"]
type State = Literal["queued", "running", "analysis_committed", "failed", "interrupted"]


class RequestConflict(ValueError):
    """This ID already refers to different inputs. Review the fields and choose a new ID."""


class StaleClaim(RuntimeError):
    """The request can no longer be changed with this receipt."""


class ExecutionInventory(ContractBase):
    """Trusted pointer supplied after the owner verifies the staged analysis bytes."""

    binding: Digest
    run_id: Name
    attempt_id: Name
    digest_sha256: Digest


class RequestReceipt(ContractBase):
    """Private control record. Expose only authorized identifiers in client responses."""

    binding: RequestBinding
    job_id: Name
    created_at: Instant
    updated_at: Instant
    state: State
    generation: int = 0
    run_id: Name | None = None
    attempt_id: Name | None = None
    owner: Name | None = None
    lease_until: Instant | None = None
    inventory: ExecutionInventory | None = None
    error: Failure | None = None


def _now() -> datetime:
    """Read the current trusted wall clock inside the transaction."""
    return datetime.now(UTC)


def _allow(binding: RequestBinding, authorize: Authorize) -> None:
    """Require explicit, current authorization even for a replay."""
    if authorize(binding) is not True:
        raise PermissionError("workflow access unavailable")


_SCHEMA = (
    """CREATE TABLE workflow_requests(
        workspace TEXT NOT NULL, request_id TEXT NOT NULL, job_id TEXT NOT NULL UNIQUE,
        run_id TEXT UNIQUE, attempt_id TEXT UNIQUE,
        sequence INTEGER NOT NULL DEFAULT 0, head TEXT NOT NULL DEFAULT '',
        PRIMARY KEY(workspace,request_id)) STRICT""",
    """CREATE TABLE workflow_events(
        workspace TEXT NOT NULL, request_id TEXT NOT NULL,
        sequence INTEGER NOT NULL, payload TEXT NOT NULL, digest TEXT NOT NULL,
        PRIMARY KEY(workspace,request_id,sequence),
        FOREIGN KEY(workspace,request_id) REFERENCES workflow_requests(workspace,request_id)
    ) STRICT""",
    "PRAGMA user_version=1",
)


def _initialize(path: Path) -> None:
    """Publish a complete private schema without ever replacing an existing database."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        staged.touch(mode=0o600)
        with closing(connect_sqlite(staged, wal=False, synchronous="FULL")) as db, db:
            db.execute("BEGIN IMMEDIATE")
            for sql in _SCHEMA:
                db.execute(sql)
        try:
            os.link(staged, path)
        except FileExistsError:
            # A concurrent initializer won. The opener checks its schema and identity.
            return
        handle = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(handle)
        finally:
            os.close(handle)


def _regular(path: Path) -> bool:
    """Distinguish absence from unreadable, linked or special paths."""
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(mode):
        raise ValueError("invalid workflow ledger path")
    return True


def _check(path: Path, *, create: bool) -> None:
    """Refuse incomplete or incompatible files before opening SQLite."""
    if path.parent.is_symlink():
        raise ValueError("invalid workspace")
    for suffix in ("-wal", "-shm", "-journal"):
        if _regular(path.with_name(path.name + suffix)) and suffix != "-journal":
            raise ValueError("unexpected workflow sidecar")
    if not _regular(path):
        if _regular(path.with_name(path.name + "-journal")):
            raise ValueError("orphaned workflow journal")
        if not create:
            raise LookupError("workflow request unavailable")
        _initialize(path)
    if not _regular(path):
        raise ValueError("missing workflow ledger")
    with path.open("rb") as stream:
        header = stream.read(20)
    if header[:16] != b"SQLite format 3\x00" or header[18:] != b"\x01\x01":
        raise ValueError("invalid workflow ledger")


def _version(db: sqlite3.Connection) -> None:
    """Reject unknown versions and missing tables rather than repairing them."""
    if db.execute("PRAGMA user_version").fetchone() != (1,) or db.execute(
        "SELECT count(*) FROM sqlite_schema WHERE type='table' AND name IN "
        "('workflow_requests','workflow_events')"
    ).fetchone() != (2,):
        raise ValueError("unsupported workflow ledger")
    if db.execute("PRAGMA foreign_key_check(workflow_events)").fetchone():
        raise ValueError("inconsistent workflow linkage")


# Closing a raw descriptor can drop POSIX locks held by another connection
# in this process. Serialize the header probe with local ledger transactions.
_LOCAL = Lock()


@contextmanager
def _local() -> Iterator[None]:
    """Take the process guard before opening the database, with bounded contention."""
    if not _LOCAL.acquire(timeout=3):
        raise TimeoutError("workflow ledger busy")
    try:
        yield
    finally:
        _LOCAL.release()


@contextmanager
def _write(root: Path, *, create: bool) -> Iterator[sqlite3.Connection]:
    """Serialize the current-state check and its effect in the same transaction."""
    with _local():
        path = root / "workflow.sqlite"
        _check(path, create=create)
        uri = path.resolve().as_uri() + "?mode=rw"
        with (
            closing(connect_sqlite(uri, uri=True, wal=False, synchronous="FULL", timeout=3)) as db,
            db,
        ):
            db.execute("BEGIN EXCLUSIVE")
            _version(db)
            yield db


def _chain(previous: str, receipt: RequestReceipt) -> str:
    """Bind each event to the complete preceding history."""
    return canonical_digest([previous, receipt.digest()])


def _history(
    db: sqlite3.Connection,
    workspace: str,
    *,
    request_id: str | None = None,
    job_id: str | None = None,
    run_id: str | None = None,
    attempt_id: str | None = None,
) -> list[RequestReceipt]:
    """Use one exact, workspace-scoped selector and reconcile the entire event chain."""
    selectors = (request_id, job_id, run_id, attempt_id)
    if any(key is not None and type(key) is not str for key in (workspace, *selectors)):
        raise ValueError("invalid workflow selector")
    if sum(v is not None for v in selectors) != 1:
        raise ValueError("choose exactly one workflow selector")
    heads = db.execute(
        """SELECT request_id,job_id,run_id,attempt_id,sequence,head FROM workflow_requests
        WHERE workspace=? AND (request_id=? OR job_id=? OR run_id=? OR attempt_id=?)""",
        (workspace, *selectors),
    ).fetchmany(2)
    if not heads:
        return []
    if len(heads) != 1:
        raise ValueError("ambiguous workflow request")
    request, job, run, attempt, count, head = heads[0]
    history: list[RequestReceipt] = []
    previous = ""
    rows = db.execute(
        "SELECT sequence,payload,digest FROM workflow_events "
        "WHERE workspace=? AND request_id=? ORDER BY sequence",
        (workspace, request),
    )
    for i, (seq, payload, digest) in enumerate(rows, 1):
        try:
            receipt = RequestReceipt.model_validate_json(payload)
            valid = (
                seq == i
                and receipt.model_dump_json() == payload
                and receipt.binding.workspace == workspace
                and receipt.binding.request_id == request
                and receipt.job_id == job
                and digest == _chain(previous, receipt)
                and (not history or receipt.binding == history[0].binding)
            )
        except (TypeError, ValueError):
            valid = False
        if not valid:
            raise ValueError("invalid workflow event")
        history.append(receipt)
        previous = digest
    if (
        not history
        or count != len(history)
        or previous != head
        or (run, attempt) != (history[-1].run_id, history[-1].attempt_id)
    ):
        raise ValueError("inconsistent workflow head")
    return history


def _append(
    db: sqlite3.Connection, receipt: RequestReceipt, authorize: Authorize
) -> RequestReceipt:
    """Append and advance the head or roll back both. Verify before committing."""
    binding = receipt.binding
    key = (binding.workspace, binding.request_id)
    number, prior = db.execute(
        "SELECT sequence,head FROM workflow_requests WHERE workspace=? AND request_id=?", key
    ).fetchone()
    digest = _chain(prior, receipt)
    db.execute(
        "INSERT INTO workflow_events VALUES(?,?,?,?,?)",
        (*key, number + 1, receipt.model_dump_json(), digest),
    )
    changed = db.execute(
        """UPDATE workflow_requests SET sequence=?, head=?,run_id=?,attempt_id=?
        WHERE workspace=? AND request_id=? AND sequence=? AND head=?""",
        (number + 1, digest, receipt.run_id, receipt.attempt_id, *key, number, prior),
    )
    if changed.rowcount != 1 or _history(db, key[0], request_id=key[1])[-1] != receipt:
        raise ValueError("workflow commit mismatch")
    _allow(binding, authorize)
    now = _now()
    if now < receipt.updated_at or (receipt.lease_until is not None and now >= receipt.lease_until):
        raise StaleClaim("expired or reversed clock")
    return receipt


def _running(queued: RequestReceipt, owner: str, lease_until: datetime) -> RequestReceipt:
    """Allocate one logical run and its first attempt under the request transaction."""
    now = _now()
    if queued.state != "queued" or now < queued.updated_at:
        raise StaleClaim("request no longer queued")
    return RequestReceipt(
        binding=queued.binding,
        job_id=queued.job_id,
        created_at=queued.created_at,
        updated_at=now,
        state="running",
        generation=1,
        owner=owner,
        lease_until=lease_until,
        run_id="r-" + uuid4().hex,
        attempt_id="a-" + uuid4().hex,
    )


def bind_request(
    root: Path,
    binding: RequestBinding,
    *,
    authorize: Authorize,
    owner: str | None = None,
    lease_until: datetime | None = None,
) -> RequestReceipt:
    """Accept a sealed execution once or replay the original receipt. Never start a worker."""
    binding = RequestBinding.model_validate(binding)
    _allow(binding, authorize)
    if binding.operation not in ("submit", "run", "compare"):
        raise ValueError("unsupported workflow operation")
    if binding.operation == "submit":
        if owner is not None or lease_until is not None:
            raise ValueError("submission cannot claim work")
    with _write(root, create=True) as db:
        history = _history(db, binding.workspace, request_id=binding.request_id)
        if history:
            original = history[0]
            _allow(original.binding, authorize)
            if original.binding != binding:
                fields = [
                    name
                    for name in RequestBinding.model_fields
                    if getattr(original.binding, name) != getattr(binding, name)
                ]
                raise RequestConflict("CONFLICT: " + ", ".join(fields))
            return original
        if binding.operation != "submit" and (owner is None or lease_until is None):
            raise ValueError("foreground execution requires a claim")
        now = _now()
        receipt = RequestReceipt(
            binding=binding,
            job_id="j-" + uuid4().hex,
            created_at=now,
            updated_at=now,
            state="queued",
        )
        if owner is not None and lease_until is not None:
            receipt = _running(receipt, owner, lease_until)
        db.execute(
            "INSERT INTO workflow_requests(workspace,request_id,job_id) VALUES(?,?,?)",
            (binding.workspace, binding.request_id, receipt.job_id),
        )
        return _append(db, receipt, authorize)


def request_status(
    root: Path,
    workspace: str,
    *,
    authorize: Authorize,
    request_id: str | None = None,
    job_id: str | None = None,
    run_id: str | None = None,
    attempt_id: str | None = None,
) -> RequestReceipt:
    """Read the current execution receipt without creating files, upgrading or replaying work."""
    with _local():
        path = root / "workflow.sqlite"
        _check(path, create=False)
        with closing(connect_sqlite(path, read_only=True, timeout=3)) as db, db:
            db.execute("BEGIN")
            _version(db)
            history = _history(
                db,
                workspace,
                request_id=request_id,
                job_id=job_id,
                run_id=run_id,
                attempt_id=attempt_id,
            )
            if not history:
                raise LookupError("workflow request unavailable")
            _allow(history[-1].binding, authorize)
            return history[-1]


def _fence(db: sqlite3.Connection, expected: RequestReceipt, authorize: Authorize) -> None:
    """Compare the full current receipt inside the transaction that owns the next event."""
    try:
        RequestReceipt.model_validate(expected)
    except ValueError:
        raise StaleClaim("invalid workflow receipt") from None
    binding = expected.binding
    history = _history(db, binding.workspace, request_id=binding.request_id)
    if not history or history[-1] != expected:
        raise StaleClaim("stale workflow receipt")
    _allow(binding, authorize)


def claim_request(
    root: Path,
    queued: RequestReceipt,
    owner: str,
    lease_until: datetime,
    *,
    authorize: Authorize,
) -> RequestReceipt:
    """Claim a queued request once. Expiry alone never authorizes takeover."""
    with _write(root, create=False) as db:
        _fence(db, queued, authorize)
        return _append(db, _running(queued, owner, lease_until), authorize)


def finish_request(
    root: Path,
    claim: RequestReceipt,
    *,
    authorize: Authorize,
    inventory: ExecutionInventory | None = None,
    failure: Failure | None = None,
) -> RequestReceipt:
    """Fence a verified analysis pointer or a stopped attempt. No presentation is inferred."""
    with _write(root, create=False) as db:
        _fence(db, claim, authorize)
        now = _now()
        if (
            claim.state != "running"
            or claim.lease_until is None
            or not claim.updated_at <= now < claim.lease_until
        ):
            raise StaleClaim("inactive claim")
        if (inventory is None) == (failure is None):
            raise ValueError("choose one execution outcome")
        if inventory is not None and (
            inventory.binding != claim.binding.digest()
            or inventory.run_id != claim.run_id
            or inventory.attempt_id != claim.attempt_id
        ):
            raise StaleClaim("inventory belongs to another execution")
        state: State = "analysis_committed"
        if failure is not None:
            state = "interrupted" if failure == "INTERRUPTED" else "failed"
        result = RequestReceipt.model_validate(
            claim.model_copy(
                update={"state": state, "updated_at": now, "inventory": inventory, "error": failure}
            )
        )
        return _append(db, result, authorize)
