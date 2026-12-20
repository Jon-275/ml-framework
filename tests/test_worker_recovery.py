"""Stop the fixture process at actual commit boundaries and reopen the same workspace."""

import os
import random
import sqlite3
import subprocess
import sys
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
from ml_adapters.control import LeaseFence, RunJournal, StaleLeaseError
from ml_contracts import RetrainingNotice
from ml_contracts.scheduled_jobs import OutboxDrainJob, ScheduledJob, ScheduledJobContext
from ml_delivery.scheduling import JobScheduleSpec, Scheduler
from pydantic import JsonValue

DUE = datetime(2026, 1, 1, 9, tzinfo=UTC)
POINTS = ("claim", "effect", "finish", "receipt", "settle")


class Trial:
    """Independent local destination and receiver with unique durable receipts."""

    def __init__(self, root: Path, identity: str, stop: str = "") -> None:
        self.root = root
        self.stop = stop
        self.now = DUE
        self.worker = Scheduler(
            root,
            clock=lambda: self.now,
            worker_id=identity,
            notifier=self,
            notify_timeout=5,
            rng=random.Random(7),
            job_runners={"outbox-drain": self.drain},
        )

    def boundary(self, at: str) -> None:
        if self.stop == at:
            (self.root / "boundary").write_text(at)
            os._exit(73)

    def accept(self, kind: str, key: str, payload: str) -> None:
        with closing(sqlite3.connect(self.root / "receiver.sqlite")) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS receipts(id TEXT PRIMARY KEY,payload TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS calls(id TEXT,payload TEXT)")
            db.execute("INSERT INTO calls VALUES(?,?)", (key, payload))
            db.execute("INSERT OR IGNORE INTO receipts VALUES(?,?)", (key, payload))
            assert db.execute("SELECT payload FROM receipts WHERE id=?", (key,)).fetchone() == (
                payload,
            )
            self.boundary("before-" + kind)
        self.boundary("after-" + kind)

    def drain(self, job: ScheduledJob, context: ScheduledJobContext) -> dict[str, JsonValue]:
        if context.attempt == 2:
            with self.worker.journal._connect() as db:
                db.execute("BEGIN IMMEDIATE")
                with pytest.raises(StaleLeaseError):
                    LeaseFence(context.occurrence_id, 1).check(db)
                LeaseFence(context.occurrence_id, 2).check(db)
        context.checkpoint("destination")
        self.accept("effect", context.occurrence_id, context.due.isoformat())
        return {"sent": 1}

    def notify(self, notice: RetrainingNotice) -> None:
        assert notice.notice_id is not None
        self.accept("receipt", notice.notice_id, notice.model_dump_json())

    def stop_worker(self) -> None:
        self.worker.register(
            JobScheduleSpec(
                schedule_id="demo",
                starts_at=DUE,
                timezone="UTC",
                job=OutboxDrainJob(outbox_path="outbox.db", provider="salesforce"),
            )
        )
        original = RunJournal._connect

        @contextmanager
        def watch(owner: RunJournal, timeout: float = 10) -> Iterator[sqlite3.Connection]:
            statements: list[str] = []
            step = ""
            with original(owner, timeout) as db:
                db.set_trace_callback(statements.append)
                yield db
                for query in statements:
                    if query.startswith("UPDATE occurrences SET state='running'"):
                        step = "claim"
                    elif query.startswith("UPDATE occurrences SET state='succeeded'"):
                        step = "finish"
                    elif query.startswith("UPDATE notices SET state='sent'"):
                        step = "settle"
                if step:
                    assert db.in_transaction
                    self.boundary("before-" + step)
            if step:
                self.boundary("after-" + step)

        with patch.object(RunJournal, "_connect", watch):
            self.worker.tick(DUE)


def dump(root: Path) -> tuple[str, str]:
    with (
        closing(sqlite3.connect(root / "control.sqlite")) as db,
        closing(sqlite3.connect(root / "receiver.sqlite")) as other,
    ):
        return "\n".join(db.iterdump()), "\n".join(other.iterdump())


@pytest.mark.parametrize("identity", ["original", "replacement"])
@pytest.mark.parametrize(
    "point", [prefix + stage for stage in POINTS for prefix in ("before-", "after-")]
)
def test_restart(
    tmp_path: Path, point: str, identity: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PRIVATE_PROBE", "not inherited")
    (tmp_path / "isolated-test").touch()
    child = subprocess.run(
        [sys.executable, "-BI", str(Path(__file__).resolve()), point],
        cwd=tmp_path,
        env={"PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert child.returncode == 73, child.stderr
    assert (tmp_path / "boundary").read_text() == point
    aborted = point in ("after-claim", "before-effect", "after-effect", "before-finish")
    pending = point == "before-claim"
    sent = point == "after-settle"
    claimed = point in ("before-receipt", "after-receipt", "before-settle")
    with closing(sqlite3.connect(tmp_path / "control.sqlite")) as db:
        key, state, attempts, generation, result = db.execute(
            "SELECT occurrence_id,state,attempts,lease_generation,result FROM occurrences"
        ).fetchone()
        assert state == ("pending" if pending else "running" if aborted else "succeeded")
        assert attempts == int(not pending) and generation == (None if pending else 1)
        assert (result is None) == (pending or aborted)
        notices = db.execute("SELECT notice_id,payload,state,claimed_until FROM notices").fetchall()
        assert len(notices) == int(not (aborted or pending))
        if notices:
            assert notices[0][2] == ("sent" if sent else "pending")
            assert (notices[0][3] is not None) == claimed
    trial = Trial(tmp_path, identity)
    if aborted:
        trial.now += timedelta(seconds=899)
        assert trial.worker.tick(DUE) == []
        with trial.worker.journal._connect() as db:
            assert db.execute("SELECT state FROM occurrences").fetchall() == [("running",)]
        trial.now += timedelta(seconds=2)
        assert trial.worker.tick(DUE) == []
        with trial.worker.journal._connect() as db:
            assert db.execute("SELECT state FROM occurrences").fetchall() == [("failed",)]
            (payload,) = db.execute("SELECT payload FROM notices").fetchall()
            expired = RetrainingNotice.model_validate_json(payload[0])
            assert (expired.event, expired.code, expired.attempt) == ("failed", "lease_expired", 1)
        trial.now += timedelta(seconds=120)
    if claimed:
        trial.now += timedelta(seconds=34)
        assert trial.worker.tick(DUE) == []
        with trial.worker.journal._connect() as db:
            assert (
                db.execute("SELECT notice_id,payload,state,claimed_until FROM notices").fetchall()
                == notices
            )
        trial.now += timedelta(seconds=1)
    completed = trial.worker.tick(DUE)
    assert len(completed) == int(aborted or pending)
    final = 2 if aborted else 1
    with trial.worker.journal._connect() as db:
        assert db.execute("SELECT lease_generation FROM scheduler_state").fetchall() == [(final,)]
        assert db.execute(
            "SELECT occurrence_id,state,attempts,lease_generation FROM occurrences"
        ).fetchall() == [(key, "succeeded", final, final)]
        rows = db.execute(
            "SELECT state,code,worker FROM occurrence_attempts ORDER BY attempt"
        ).fetchall()
        assert rows[-1] == ("succeeded", None, identity if pending or aborted else "original")
        assert rows[:-1] == ([("failed", "lease_expired", "original")] if aborted else [])
        delivered = db.execute("SELECT notice_id,payload,state,attempts FROM notices").fetchall()
        assert len(delivered) == final
        assert all((state, count) == ("sent", 1) for _, _, state, count in delivered)
        if notices:
            assert delivered[0][:2] == notices[0][:2]
    with closing(sqlite3.connect(tmp_path / "receiver.sqlite")) as db:
        expected = {key: DUE.isoformat(), **{k: p for k, p, _, _ in delivered}}
        assert dict(db.execute("SELECT * FROM receipts")) == expected
        calls = db.execute("SELECT * FROM calls").fetchall()
        assert all(expected[k] == p for k, p in calls)
        assert sum(k == key for k, p in calls) == 1 + int(
            point in ("after-effect", "before-finish")
        )
        assert sum(k != key for k, p in calls) == final + int(
            point in ("after-receipt", "before-settle")
        )
        records = [RetrainingNotice.model_validate_json(p) for _, p, _, _ in delivered]
        assert all(
            n.run_id == key and n.notice_id == k
            for n, (k, *_) in zip(records, delivered, strict=True)
        )
        expected_notices: list[tuple[str, str | None, int]] = [("completed", None, final)]
        if aborted:
            expected_notices.insert(0, ("failed", "lease_expired", 1))
        assert [
            (n.event, n.code, n.attempt) for n in sorted(records, key=lambda n: n.attempt)
        ] == expected_notices
    saved = dump(tmp_path)
    trial.now += timedelta(days=1)
    assert trial.worker.tick(DUE) == []
    assert dump(tmp_path) == saved


if __name__ == "__main__":
    if len(sys.argv) != 2 or set(Path.cwd().iterdir()) != {Path.cwd() / "isolated-test"}:
        raise SystemExit(2)
    assert "PRIVATE_PROBE" not in os.environ
    Trial(Path.cwd(), "original", sys.argv[1]).stop_worker()


@pytest.mark.parametrize("worker_id", ["old", "new"])
def test_replace_during_checkpoint(tmp_path: Path, worker_id: str) -> None:
    """Take over after renewal, before the stage write, then interrupt completion."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from ml_delivery.scheduling import Lease, LeaseLostError

    old = Trial(tmp_path, "old")
    worker = old.worker
    worker.register(
        JobScheduleSpec(
            schedule_id="demo",
            starts_at=DUE,
            timezone="UTC",
            job=OutboxDrainJob(outbox_path="outbox.db", provider="salesforce"),
        )
    )
    plan = worker.plan(DUE)
    (item,) = plan.items
    claim = worker._claim(item, plan)
    assert claim
    original, spec = claim
    successor = Trial(tmp_path, worker_id)
    renewed, resume = Event(), Event()
    extend = worker._renew

    def pause(lease: Lease) -> bool:
        assert extend(lease)
        renewed.set()
        assert resume.wait(15)
        return True

    def stale_checkpoint() -> None:
        with worker._holding(original), patch.object(worker, "_renew", pause):
            worker.checkpoint(item.occurrence_id, "obsolete", "old-input")

    replacement = successor.worker
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(stale_checkpoint)
        try:
            assert renewed.wait(15)
            successor.now += timedelta(seconds=original.seconds)
            retry = replacement.plan(DUE)
            (second,) = retry.items
            assert replacement._claim(second, retry) is None
            successor.now += timedelta(seconds=120)
            acquired = replacement._claim(second, retry)
            assert acquired
            lease, same = acquired
            assert same == spec and lease.attempt == lease.generation == 2
            with replacement._holding(lease):
                replacement.checkpoint(item.occurrence_id, "prepared", "new-input")
        finally:
            resume.set()
        with pytest.raises(LeaseLostError):
            pending.result(timeout=15)

    outcome: dict[str, object] = {"state": "succeeded", "result": {"sent": 1}}
    assert not worker._renew(original)
    assert not worker._finish(original, spec, outcome)
    worker._time_out(original, spec)
    with replacement.journal._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        lease.fence.check(db)
        with pytest.raises(StaleLeaseError):
            original.fence.check(db)
        assert db.execute("SELECT state,stage,snapshot_id FROM occurrences").fetchall() == [
            ("running", "prepared", "new-input")
        ]
        db.execute("""CREATE TRIGGER stop_completion AFTER INSERT ON notices
            BEGIN SELECT RAISE(ABORT,'no disk'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="no disk"):
        replacement._finish(lease, spec, outcome)
    reopened = Trial(tmp_path, worker_id).worker
    with reopened.journal._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        lease.fence.check(db)
        assert db.execute(
            "SELECT state,code FROM occurrence_attempts ORDER BY attempt"
        ).fetchall() == [("failed", "lease_expired"), ("running", None)]
        assert db.execute("SELECT count(*) FROM notices").fetchone() == (1,)
        db.execute("DROP TRIGGER stop_completion")
    assert reopened._finish(lease, spec, outcome)
    assert not worker._finish(original, spec, outcome)
    assert reopened.tick(DUE) == []
    with reopened.journal._connect() as db:
        assert db.execute(
            "SELECT state,lease_generation,lease_owner,lease_expires_at,snapshot_id "
            "FROM occurrences"
        ).fetchall() == [("succeeded", 2, None, None, "new-input")]
        assert db.execute(
            "SELECT state,code FROM occurrence_attempts ORDER BY attempt"
        ).fetchall() == [("failed", "lease_expired"), ("succeeded", None)]
        assert db.execute(
            "SELECT state,attempts,json_extract(payload,'$.event') FROM notices ORDER BY rowid"
        ).fetchall() == [("sent", 1, "failed"), ("sent", 1, "completed")]
    final = dump(tmp_path)
    assert Trial(tmp_path, worker_id).worker.tick(DUE) == []
    assert final == dump(tmp_path)


@pytest.mark.parametrize("watchdog_first", [True, False])
def test_timeout_and_failure_share_the_fenced_retry_budget(
    tmp_path: Path, watchdog_first: bool
) -> None:
    """Occurrence exhaustion never replaces the original reason on the attempt."""
    from ml_contracts import RetrainingConfig

    trial = Trial(tmp_path, "one")
    spec = JobScheduleSpec(
        schedule_id="demo",
        starts_at=DUE,
        timezone="UTC",
        retraining=RetrainingConfig(max_attempts=2, max_runtime_seconds=60, backoff_jitter=0),
        job=OutboxDrainJob(outbox_path="outbox.db", provider="salesforce"),
    )
    trial.worker.register(spec)
    reasons = []
    for attempt, watchdog in enumerate((watchdog_first, not watchdog_first), 1):
        worker = trial.worker
        plan = worker.plan(DUE)
        (item,) = plan.items
        claim = worker._claim(item, plan)
        assert claim
        lease, _ = claim
        if watchdog:
            trial.now += timedelta(seconds=60)
            worker._time_out(lease, spec)
            reasons.append("timeout")
        else:
            outcome = worker._fail(lease, spec, "job failed", "job_failed")
            reasons.append("job_failed")
            assert outcome["state"] == "failed"
        assert not worker._renew(lease)
        with worker.journal._connect() as db:
            state, code, retry = db.execute(
                "SELECT state,code,next_attempt_at FROM occurrences"
            ).fetchone()
            assert state == "failed"
            assert code == ("attempts_exhausted" if attempt == 2 else reasons[-1])
            assert db.execute(
                "SELECT code FROM occurrence_attempts WHERE state='failed' ORDER BY attempt"
            ).fetchall() == [(reason,) for reason in reasons]
            raw = db.execute(
                "SELECT payload FROM notices WHERE state='sent' ORDER BY rowid"
            ).fetchall()
            assert len(raw) == attempt
            notice = RetrainingNotice.model_validate_json(raw[-1][0])
            assert notice.final == (attempt == 2) and notice.code == code
            eligible = trial.now + timedelta(seconds=60) if attempt == 1 else None
            assert notice.next_attempt_at == eligible
            assert retry == (eligible.isoformat() if eligible else None)
        trial.now += timedelta(seconds=59)
        assert worker.tick(DUE) == []
        trial.now += timedelta(seconds=1)
    assert trial.worker.plan(DUE).items == ()
