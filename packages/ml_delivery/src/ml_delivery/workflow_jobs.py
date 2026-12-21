"""One durable local queue. Only the supervisor can commit its child's staged analysis."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import monotonic, sleep
from typing import Literal
from uuid import uuid4

from ml_adapters import control
from ml_adapters import workflow_ledger as ledger
from ml_contracts.workflow import ExecutionBudget

from .workflow import BaseRun, Receipt, Session
from .workflow_execution import (
    FrozenInputs,
    _check,
    _key,
    _ports,
    analyze,
    current,
    frozen,
    lookup,
    progress,
)
from .workflow_spec import resolve


def _budget(root: Path, row: ledger.RequestReceipt) -> ExecutionBudget:
    """Read limits only from the authenticated snapshot and original execution."""
    b = row.binding
    io = _ports(root, b.workspace)
    snapshot = FrozenInputs.model_validate_json(io.read("inventory.json", b.snapshot))
    spec = _check(resolve(io.read("config.json", snapshot.config_bytes), kind="json"))
    if spec.digest() != b.config or spec.execution.digest() != b.execution:
        raise ValueError("budget identity changed")
    return spec.execution


def change(root: Path, request: str, operation: Literal["cancel", "retry"], target: str) -> Receipt:
    """Cancel the selected job or requeue only a recoverable stopped attempt."""
    key = _key(root)
    limit = backoff = 0
    if operation == "retry":
        budget = _budget(root, current(root, run_id=target))
        limit, backoff = budget.retry_limit, budget.backoff_seconds
    row = ledger.change_job(
        root,
        key,
        request,
        operation,
        target,
        authorize=lambda b: b.workspace == key,
        limit=limit,
        backoff=backoff,
    )
    return replace(
        lookup(root, "status", job_id=row.job_id), operation=operation, request_id=request
    )


def wait(root: Path, job_id: str, timeout: int) -> Receipt:
    """Time out the caller independently of the job. Waiting never claims a job."""
    if type(timeout) is not int or timeout < 0:
        raise ValueError("use nonnegative seconds")
    deadline = monotonic() + timeout
    while True:
        receipt = lookup(root, "wait", job_id=job_id)
        if receipt.state not in ("queued", "running", "cancelling"):
            return receipt
        remaining = deadline - monotonic()
        if remaining <= 0:
            return replace(receipt, timed_out=True)
        sleep(min(0.1, remaining))


def claim(root: Path) -> Receipt:
    """Take the shared job lock before reconciliation, claim and execution."""
    key = _key(root)
    with control.model_job_lock(root):
        rows = ledger.pending(root, key, authorize=lambda b: b.workspace == key)
        if not rows:
            raise LookupError("no pending job")
        row = rows[0]
        if row.state != "queued" or (row.lease_until and datetime.now(UTC) >= row.lease_until):
            # A live orphan has to release this lock before we acknowledge interruption.
            with control.coordinator_lock(root / "workflow-data" / "fit"):
                stopped = ledger.reconcile(root, row, authorize=lambda b: b == row.binding)
            return progress(stopped, "worker", root)
        budget = _budget(root, row)
        lease = datetime.now(UTC) + timedelta(seconds=budget.max_seconds)
        running = ledger.claim_request(
            root, row, "o-" + uuid4().hex, lease, authorize=lambda b: b == row.binding
        )
        return replace(BaseRun().execute(root, running), operation="worker")


def worker(root: Path, *, once: bool) -> Receipt:
    """Process one request, or remain in the dedicated operator process."""
    from .workflow_schedule import tick

    session = Session(root)
    if once:
        tick(session)
        return claim(root)
    while True:
        try:
            tick(session)
            claim(root)
        except (FileNotFoundError, LookupError, control.LockBusyError):
            sleep(1)


def _memory(pid: int) -> int:
    """Sum resident bytes of the isolated process group including helper processes."""
    rows = subprocess.check_output(["/bin/ps", "-axo", "pgid=,rss="], text=True, timeout=2)
    return sum(
        int(rss) * 1024
        for pgid, rss in (line.split() for line in rows.splitlines())
        if int(pgid) == pid
    )


def _check_time(claimed: ledger.RequestReceipt, deadline: float) -> None:
    """Both clocks must remain within the original budget even during retry."""
    now = datetime.now(UTC)
    if (
        not claimed.lease_until
        or not claimed.updated_at <= now < claimed.lease_until
        or monotonic() >= deadline
    ):
        raise TimeoutError("workflow execution time exhausted")


class SearchStopped(ValueError):
    """Carry only a private evidence pointer across the coordinator boundary."""

    def __init__(self, digest: str) -> None:
        """Keep all fold-level details in immutable storage."""
        super().__init__("INCOMPLETE_SEARCH")
        self.digest = digest


def supervise(root: Path, claimed: ledger.RequestReceipt) -> ledger.ExecutionInventory:
    """Stage under bounded time and sampled resident memory. Do not trust a child exit alone."""
    if not claimed.lease_until or not claimed.attempt_id:
        raise ValueError("missing execution lease")
    deadline = monotonic() + (claimed.lease_until - datetime.now(UTC)).total_seconds()
    limit = _budget(root, claimed).memory_mib * 1024**2
    _check_time(claimed, deadline)
    env = {
        **os.environ,
        **dict.fromkeys(
            (
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            ),
            "1",
        ),
    }
    with subprocess.Popen(
        [
            sys.executable,
            "-BI",
            "-m",
            "ml_delivery.workflow_jobs",
            str(root),
            claimed.job_id,
            claimed.attempt_id,
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env=env,
        start_new_session=True,
    ) as proc:
        try:
            while proc.poll() is None:
                _check_time(claimed, deadline)
                if current(root, job_id=claimed.job_id) != claimed:
                    raise ledger.StaleClaim("execution cancelled")
                if _memory(proc.pid) > limit:
                    raise MemoryError("workflow memory exhausted")
                try:
                    proc.wait(timeout=0.1)
                except subprocess.TimeoutExpired:
                    pass
            _check_time(claimed, deadline)
            if proc.returncode or not proc.stdout:
                raise ValueError("isolated renewal execution failed")
            raw = proc.stdout.read(4096)
            if raw.startswith(b"stopped:"):
                digest = raw[8:].strip().decode("ascii")
                io = _ports(root, claimed.binding.workspace)
                saved = json.loads(io.read("inventory.json", digest))
                if (saved["binding"], saved["attempt"]) != (
                    claimed.binding.digest(),
                    claimed.attempt_id,
                ):
                    raise ValueError("changed failure evidence")
                raise SearchStopped(digest)
            return ledger.ExecutionInventory.model_validate_json(raw)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)


def _stage(root: Path, job: str, attempt: str) -> None:
    """A disconnected child cannot advance the ledger or publish a report."""
    row = current(root, job_id=job)
    if row.attempt_id != attempt or row.state != "running":
        raise ledger.StaleClaim("inactive attempt")
    with control.coordinator_lock(root / "workflow-data" / "fit"):
        from .selection import IncompleteSearch

        data = frozen(root, row)
        try:
            result = analyze(data, row)
        except IncompleteSearch as exc:
            evidence = json.dumps(
                dict(binding=row.binding.digest(), attempt=attempt, search=json.loads(exc.ledger)),
                allow_nan=False,
                sort_keys=True,
            ).encode()
            print("stopped:" + data.io.write("inventory.json", evidence))
            return
        print(result.model_dump_json())


if __name__ == "__main__":
    _stage(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
