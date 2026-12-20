"""Measure clean and interrupted jobs in a private synthetic workspace."""

import csv
import resource
import sqlite3
import sys
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from ml_adapters import SnapshotStore
from ml_adapters.control import StaleLeaseError, saved_inventory, saved_run
from ml_adapters.predictions import PredictionStore
from ml_contracts import RetrainingNotice, canonical_digest
from ml_contracts.scheduled_jobs import OutboxDrainJob, ScheduledJob, ScheduledJobContext
from ml_contracts.sqlite import connect_sqlite
from ml_delivery.demo import demo_model, demo_policy, prepare_demo
from ml_delivery.run_evidence import Receipt, inspect_run
from ml_delivery.runner import run_experiment
from ml_delivery.scheduling import JobScheduleSpec, Scheduler
from ml_framework.outputs import prediction_digest
from pydantic import JsonValue

from examples.capacity_profiles import Recovery
from examples.local_workloads import RUN, _check, inventory

DUE = datetime(2026, 1, 1, 9, tzinfo=UTC)
COLUMNS = (
    "rows",
    "pair",
    "degraded",
    "elapsed_ms",
    "peak_mib",
    "wait_ms",
    "restore_ms",
    "calls",
    "receipts",
)


def _ms(start: int) -> float:
    """Include scheduler and operating system waits in wall time."""
    return (perf_counter_ns() - start) / 1_000_000


@dataclass(frozen=True)
class Checkpoint:
    """A local reader pinned a WAL frame and prevented a stopped copy."""

    blocked: bool
    wait_ms: float
    committed: tuple[str, ...]


def checkpoint_drill(path: Path) -> Checkpoint:
    """Exercise a checkpoint conflict and abandoned transaction in a new sandbox database."""
    try:
        path.touch(exist_ok=False)
    except FileExistsError:
        raise ValueError("refusing existing checkpoint workspace") from None
    with closing(connect_sqlite(path, timeout=0.05)) as writer:
        with writer:
            writer.execute("CREATE TABLE checkpoint_probe(value TEXT PRIMARY KEY)")
        with closing(connect_sqlite(path, read_only=True)) as reader:
            reader.execute("BEGIN")
            if reader.execute("SELECT * FROM checkpoint_probe").fetchall():
                raise ValueError("unexpected initial reader")
            with writer:
                writer.execute("INSERT INTO checkpoint_probe VALUES('accepted')")
            begin = perf_counter_ns()
            busy, frames, flushed = writer.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            wait = _ms(begin)
            if (
                busy != 1
                or not frames > flushed
                or reader.execute("SELECT * FROM checkpoint_probe").fetchall()
            ):
                raise ValueError("checkpoint conflict not observed")
        writer.execute("BEGIN IMMEDIATE")
        writer.execute("INSERT INTO checkpoint_probe VALUES('interrupted')")
        # Closing without commit must abandon the pending change.
    with closing(connect_sqlite(path)) as control:
        if control.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone() != (0, 0, 0):
            raise ValueError("checkpoint remains blocked")
        rows = tuple(r[0] for r in control.execute("SELECT value FROM checkpoint_probe"))
        if rows != ("accepted",):
            raise ValueError("incomplete recovery")
    return Checkpoint(True, wait, rows)


def _pressure(path: Path) -> float:
    """Exhaust one SQLite connection's allocation and hold a second writer out."""
    with (
        closing(connect_sqlite(path)) as writer,
        closing(connect_sqlite(path, timeout=0.25)) as contender,
    ):
        if contender.execute("PRAGMA busy_timeout").fetchone() != (250,):
            raise ValueError("Unexpected busy timeout")
        with writer:
            writer.execute("CREATE TABLE probe(payload BLOB)")
            writer.execute("INSERT INTO probe VALUES('retained')")
        count = int(writer.execute("PRAGMA page_count").fetchone()[0])
        writer.execute(f"PRAGMA max_page_count={count}")
        try:
            with writer:
                writer.execute("UPDATE probe SET payload='partial'")
                writer.execute("INSERT INTO probe VALUES(zeroblob(1048576))")
        except sqlite3.Error as error:
            if error.sqlite_errorcode != sqlite3.SQLITE_FULL:
                raise
        else:
            raise ValueError("Expected full database")
        with writer:
            writer.execute("BEGIN IMMEDIATE")
            start = perf_counter_ns()
            try:
                contender.execute("BEGIN IMMEDIATE")
            except sqlite3.Error as error:
                wait = _ms(start)
                if error.sqlite_errorcode != sqlite3.SQLITE_BUSY:
                    raise
            else:
                raise ValueError("Expected busy database")
        with contender:
            contender.execute("BEGIN IMMEDIATE")
            if contender.execute("SELECT * FROM probe").fetchall() != [("retained",)]:
                raise ValueError("Partial write")
            contender.execute("INSERT INTO probe VALUES('retry')")
        return wait


def _accept(root: Path, key: str) -> None:
    """Commit an idempotent local destination receipt before acknowledging the effect."""
    with closing(connect_sqlite(root / "receiver.sqlite")) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS calls(id TEXT)")
        db.execute("CREATE TABLE IF NOT EXISTS receipts(id TEXT PRIMARY KEY)")
        db.execute("INSERT INTO calls VALUES(?)", (key,))
        db.execute("INSERT OR IGNORE INTO receipts VALUES(?)", (key,))


def _job(root: Path, degraded: int, queue: list[float] | None = None) -> str:
    """Leave the first effect unacknowledged and let a replacement settle the job."""
    now = DUE

    def service(key: str) -> None:
        """Measure up to first service, before acknowledgement loss or simulated delay."""
        if queue is not None and not queue:
            queue.append(_ms(submitted))
        _accept(root, key)

    def drain(job: ScheduledJob, context: ScheduledJobContext) -> dict[str, JsonValue]:
        """Use only the synthetic destination, even when the host has providers installed."""
        if degraded:
            with second.journal._connect() as db:
                db.execute("BEGIN IMMEDIATE")
                try:
                    lease.fence.check(db)
                except StaleLeaseError:
                    pass
                else:
                    raise ValueError("Expired worker accepted")
            if first._finish(lease, spec, {"state": "succeeded"}):
                raise ValueError("Expired worker finished")
        service(context.occurrence_id)
        return {"sent": 1}

    notices: list[str] = []

    class Receiver:
        """Keep notice contents and identities inside the rehearsal."""

        def notify(self, notice: RetrainingNotice) -> None:
            """Record only the event kind."""
            notices.append(notice.event)

    first = Scheduler(
        root,
        notifier=Receiver(),
        clock=lambda: now,
        worker_id="original",
        job_runners={"outbox-drain": drain},
    )
    first.register(
        JobScheduleSpec(
            schedule_id="demo",
            starts_at=DUE,
            timezone="UTC",
            job=OutboxDrainJob(outbox_path="outbox.db", provider="salesforce"),
        )
    )
    submitted = perf_counter_ns()
    plan = first.plan(DUE)
    (item,) = plan.items
    second = Scheduler(
        root,
        notifier=Receiver(),
        clock=lambda: now,
        worker_id="replacement",
        job_runners={"outbox-drain": drain},
    )
    if degraded:
        claimed = first._claim(item, plan)
        if claimed is None:
            raise ValueError("No first claim")
        lease, spec = claimed
        service(lease.occurrence_id)
        now += timedelta(seconds=901)
        if second.tick(DUE):
            raise ValueError("Premature retry")
        now += timedelta(seconds=120)
    if len(second.tick(DUE)) != 1 or second.tick(DUE):
        raise ValueError("Missing or duplicate completion")
    if notices != (["failed", "completed"] if degraded else ["completed"]):
        raise ValueError("Unexpected recovery notices")
    return item.occurrence_id


def _read(root: Path, key: str, degraded: int) -> tuple[int, int]:
    """Check the exact recovered generation and every destination call from fresh readers."""
    total = 1 + degraded
    with closing(connect_sqlite(root / "control.sqlite")) as db:
        if db.execute(
            "SELECT occurrence_id,state,attempts,lease_generation FROM occurrences"
        ).fetchall() != [(key, "succeeded", total, total)]:
            raise ValueError("Wrong occurrence")
        history = db.execute("""SELECT occurrence_id,attempt,state,code FROM occurrence_attempts
            ORDER BY attempt""").fetchall()
        expected: list[tuple[str, int, str, str | None]] = (
            [(key, 1, "failed", "lease_expired")] if degraded else []
        )
        expected.append((key, total, "succeeded", None))
        notices = []
        for identity, payload, state, attempts, sent_at in db.execute(
            "SELECT notice_id,payload,state,attempts,sent_at FROM notices ORDER BY rowid"
        ):
            try:
                notice = RetrainingNotice.model_validate_json(payload)
            except ValueError:
                raise ValueError("Invalid notice history") from None
            if (
                notice.run_id != key
                or notice.job_id != "demo"
                or notice.notice_id != identity
                or state != "sent"
                or attempts != 1
                or not sent_at
            ):
                raise ValueError("Inconsistent notice history")
            notices.append((notice.attempt, notice.event, notice.code))
        sent: list[tuple[int, str, str | None]] = (
            [(1, "failed", "lease_expired")] if degraded else []
        )
        sent.append((total, "completed", None))
        if history != expected or notices != sent:
            raise ValueError("Incomplete job history")
        if degraded and db.execute("SELECT * FROM probe ORDER BY rowid").fetchall() != [
            ("retained",),
            ("retry",),
        ]:
            raise ValueError("Committed record lost")
    with closing(connect_sqlite(root / "receiver.sqlite")) as db:
        calls = db.execute("SELECT * FROM calls").fetchall()
        receipts = db.execute("SELECT * FROM receipts").fetchall()
    if calls != [(key,)] * total or receipts != [(key,)]:
        raise ValueError("Destination mismatch")
    return len(calls), len(receipts)


def measure(rows: int, pair: int, degraded: int) -> tuple[int | float, ...]:
    """Keep the historical nine-field timing interface."""
    result, _ = _measure(rows, pair, degraded, None)
    return result


def profile(parent: Path, rows: int, pair: int, degraded: int) -> Recovery:
    """Run the extended capacity trial inside the parent process's temporary directory."""
    _, evidence = _measure(rows, pair, degraded, parent)
    if evidence is None:
        raise ValueError("missing recovery evidence")
    return evidence


def _uncontended(path: Path) -> float:
    """Measure actual lock acquisition on the existing database without writing a row."""
    with closing(connect_sqlite(path, timeout=0.25)) as db, db:
        start = perf_counter_ns()
        db.execute("BEGIN IMMEDIATE")
        return _ms(start)


def _measure(
    rows: int, pair: int, degraded: int, parent: Path | None
) -> tuple[tuple[int | float, ...], Recovery | None]:
    """Emit a measurement only after the closed copy passes all independent checks."""
    if (
        rows not in (180, 1311, 8800, 17379)
        or pair not in range(1, 21)
        or degraded not in (0, 1)
        or sys.platform not in ("darwin", "linux")
    ):
        raise ValueError("Unknown trial")
    with TemporaryDirectory(dir=parent) as directory:
        root = Path(directory).resolve() / "original"
        restored = root.with_name("restored")
        start = perf_counter_ns()
        snapshot = prepare_demo(root, rows, 7)["database_snapshot"]
        manifest, _ = SnapshotStore(root / "snapshots").load(snapshot)
        model = demo_model(manifest.spec)
        policy = demo_policy(min_events=10)
        result = run_experiment(root, model, policy, snapshot, RUN)
        path = root / "control.sqlite"
        pin = Receipt(RUN, 1, saved_run(path, RUN).binding, result.digest())
        queue: list[float] = []
        wait = _pressure(path) if degraded else 0.0
        if degraded and parent is not None:
            wait += checkpoint_drill(root.with_name("checkpoint.sqlite")).wait_ms
        if parent is None:
            key = _job(root, degraded)
        else:
            if not degraded:
                wait = _uncontended(path)
            key = _job(root, degraded, queue)
        kept = inventory(root)
        copying = perf_counter_ns()
        copytree(root, restored)
        if inventory(restored) != kept:
            raise ValueError("Incomplete restore")
        reopened = inspect_run(restored, pin)
        if reopened != result:
            raise ValueError("Incomplete restore")
        if parent is not None:
            original = saved_inventory(path, RUN, pin.attempt)
            recovered = saved_inventory(restored / "control.sqlite", RUN, pin.attempt)
            if (
                original is None
                or original != recovered
                or original.binding != pin.binding
                or original.result_digest != pin.digest
            ):
                raise ValueError("Inconsistent inventory")
            environment = original.inventory.digest()
        calls, receipts = _read(restored, key, degraded)
        predictions = PredictionStore(restored / "analytics.duckdb").read(
            result.model_id, result.model_version, RUN
        )
        if len(predictions) != rows or prediction_digest(predictions) != result.prediction_digest:
            raise ValueError("Wrong predictions")
        if run_experiment(restored, model, policy, snapshot, RUN) != result:
            raise ValueError("Wrong receipt")
        _check(restored, result, rows)
        restore = _ms(copying)
        elapsed = _ms(start)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
            1048576 if sys.platform == "darwin" else 1024
        )
        sample = rows, pair, degraded, elapsed, peak, wait, restore, calls, receipts
        if parent is None:
            return sample, None
        (delay,) = queue
        # Fresh training timestamps differ. Compare the logical inputs and outputs
        # across jobs, preserving both exact receipt digests for each restore.
        source = canonical_digest(
            [
                result.logical_data_digest,
                result.model_contract_digest,
                policy.digest(),
                result.runtime_digest,
                result.split_digest,
                environment,
            ]
        )
        decision = result.decision
        digest = canonical_digest(
            [
                key,
                result.prediction_digest,
                result.candidate.score,
                result.baseline.score,
                decision.status,
                decision.reason,
                decision.gain.digest() if decision.gain else None,
                result.usable_resamples,
            ]
        )
        return sample, Recovery(
            source,
            digest,
            result.prediction_digest,
            environment,
            key,
            pin.digest,
            reopened.digest(),
            elapsed,
            delay,
            wait,
            restore,
            degraded,
            calls,
            receipts,
        )


def main(args: list[str]) -> int:
    """Print one aggregate row and keep private errors out of the output."""
    try:
        rows, pair, fault = map(int, args)
        record = measure(rows, pair, fault)
    except (ValueError, RuntimeError, sqlite3.Error, OSError, TypeError):
        print("Recovery withheld. Check the private rehearsal.", file=sys.stderr)
        return 2
    csv.writer(sys.stdout, lineterminator="\n").writerow(record)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
