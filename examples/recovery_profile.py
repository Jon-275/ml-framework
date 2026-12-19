"""Measure clean and interrupted jobs in a private synthetic workspace."""

import csv
import resource
import sqlite3
import sys
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from ml_adapters import SnapshotStore
from ml_adapters.control import StaleLeaseError, saved_run
from ml_adapters.predictions import PredictionStore
from ml_contracts import RetrainingNotice
from ml_contracts.scheduled_jobs import OutboxDrainJob, ScheduledJob, ScheduledJobContext
from ml_contracts.sqlite import connect_sqlite
from ml_delivery.demo import demo_model, demo_policy, prepare_demo
from ml_delivery.run_evidence import Receipt, inspect_run
from ml_delivery.runner import run_experiment
from ml_delivery.scheduling import JobScheduleSpec, Scheduler
from ml_framework.outputs import prediction_digest
from pydantic import JsonValue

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


def _pressure(path: Path) -> float:
    """Exhaust one SQLite connection's allocation and hold a second writer out."""
    with (
        closing(connect_sqlite(path)) as writer,
        closing(connect_sqlite(path, timeout=0.25)) as contender,
    ):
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


def _job(root: Path, degraded: int) -> str:
    """Leave the first effect unacknowledged and let a replacement settle the job."""
    now = DUE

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
        _accept(root, context.occurrence_id)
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
        _accept(root, lease.occurrence_id)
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
    """Emit a measurement only after the closed copy passes all independent checks."""
    if (
        rows not in (180, 1311, 8800, 17379)
        or pair not in range(1, 21)
        or degraded not in (0, 1)
        or sys.platform not in ("darwin", "linux")
    ):
        raise ValueError("Unknown trial")
    with TemporaryDirectory() as directory:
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
        wait = _pressure(path) if degraded else 0.0
        key = _job(root, degraded)
        kept = inventory(root)
        copying = perf_counter_ns()
        copytree(root, restored)
        if inventory(restored) != kept or inspect_run(restored, pin) != result:
            raise ValueError("Incomplete restore")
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
        return rows, pair, degraded, elapsed, peak, wait, restore, calls, receipts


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
