"""Control-plane recovery for an abandoned or superseded notice claim."""

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from ml_contracts import RetrainingNotice
from ml_delivery.scheduling import MAX_NOTICE_ATTEMPTS, Scheduler

START = datetime(2026, 1, 1, tzinfo=UTC)
KEY = "notice-1"


def enqueue(worker: Scheduler, key: str = KEY, attempts: int = 0) -> None:
    notice = RetrainingNotice(event="completed", job_id="sample", message="ready")
    with worker.journal._connect() as db:
        worker._record_notice(db, notice, key, queue=False)
        db.execute("UPDATE notices SET attempts=? WHERE notice_id=?", [attempts, key])


def saved(worker: Scheduler, key: str = KEY) -> tuple[object, ...]:
    with worker.journal._connect() as db:
        row = db.execute("SELECT * FROM notices WHERE notice_id=?", [key]).fetchone()
        assert row is not None
        return tuple(row)


@pytest.mark.parametrize("late", [None, "original-error"])
@pytest.mark.parametrize("outcome", ["success", "backoff", "dead", "claimed"])
def test_superseded_sender_cannot_change_any_field(
    tmp_path: Path, late: str | None, outcome: str, caplog: pytest.LogCaptureFixture
) -> None:
    now = START
    first, second = [
        Scheduler(tmp_path, clock=lambda: now, notify_timeout=1, worker_id="same") for _ in range(2)
    ]
    enqueue(first, attempts=MAX_NOTICE_ATTEMPTS - 1 if outcome == "dead" else 0)
    active, release = Event(), Event()

    def deliver(receiver: object, notice: RetrainingNotice, *, timeout: float) -> str | None:
        assert notice.notice_id == KEY and timeout == 1
        if receiver is first.notifier:
            active.set()
            assert release.wait(10)
            return late
        if outcome == "claimed":
            raise InterruptedError
        return None if outcome == "success" else "current-error"

    with (
        patch("ml_delivery.scheduling.deliver", side_effect=deliver),
        ThreadPoolExecutor(1) as pool,
    ):
        pending = pool.submit(first.deliver_notices)
        try:
            assert active.wait(10)
            now += timedelta(seconds=31)
            if outcome == "claimed":
                with pytest.raises(InterruptedError):
                    second.deliver_notices()
            else:
                expected = {} if outcome == "success" else {KEY: "current-error"}
                assert second.deliver_notices() == expected
            record = saved(second)
            counts = second.status()["notices"]
            expected_state = {"success": "sent", "dead": "dead"}.get(outcome, "pending")
            assert counts[expected_state] == 1
            caplog.clear()
        finally:
            release.set()
        errors = pending.result(timeout=10)
    reopened = Scheduler(tmp_path)
    assert saved(reopened) == record and reopened.status()["notices"] == counts
    assert errors == {} and "kept as dead" not in caplog.text


def test_notice_due_list_is_rechecked_before_send(tmp_path: Path) -> None:
    now = START
    a, b = [Scheduler(tmp_path, clock=lambda: now) for _ in range(2)]
    for key in ("a", "b"):
        enqueue(a, key)
    seen = []

    def deliver(receiver: object, notice: RetrainingNotice, *, timeout: float) -> str | None:
        seen.append(notice.notice_id)
        if notice.notice_id == "a":
            assert b.deliver_notices() == {"b": "failed"}
        if receiver is b.notifier:
            return "failed"
        return None

    with patch("ml_delivery.scheduling.deliver", side_effect=deliver):
        assert a.deliver_notices() == {}
        assert seen == ["a", "b"]
        now += timedelta(seconds=29)
        assert b.deliver_notices() == {} and seen == ["a", "b"]
        now += timedelta(seconds=1)
        assert a.deliver_notices() == {} and seen == ["a", "b", "b"]
    assert a.status()["notices"]["sent"] == 2


@settings(max_examples=25, deadline=None)
@given(st.lists(st.sampled_from(["crash", "retry", "ack", "poll"]), min_size=1, max_size=10))
def test_accepted_settlements_survive_restart(steps: list[str]) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        now = START
        enqueue(Scheduler(root))
        attempts = 0
        sent = False
        eligible = START

        def clock() -> datetime:
            return now

        for step in steps:
            worker = Scheduler(root, clock=clock, notify_timeout=1)
            with patch("ml_delivery.scheduling.deliver") as send:
                send.return_value = "timeout" if step == "retry" else None
                if step == "crash":
                    send.side_effect = InterruptedError
                if step != "poll" and now >= eligible and not sent:
                    if step == "crash":
                        with pytest.raises(InterruptedError):
                            worker.deliver_notices()
                        eligible = now + timedelta(seconds=31)
                    else:
                        attempts += 1
                        sent = step == "ack"
                        assert worker.deliver_notices() == ({} if sent else {KEY: "timeout"})
                        eligible = now + timedelta(seconds=min(3600, 30 * 2 ** (attempts - 1)))
                    send.assert_called_once()
                elif step != "poll":
                    assert worker.deliver_notices() == {}
                    send.assert_not_called()
            now += timedelta(seconds=31)
            with Scheduler(root).journal._connect() as db:
                assert db.execute("SELECT state,attempts FROM notices").fetchall() == [
                    ("sent" if sent else "pending", attempts)
                ]


def test_claim_expiry_allows_takeover_without_implying_delivery(tmp_path: Path) -> None:
    now = START
    worker = Scheduler(tmp_path, clock=lambda: now, notify_timeout=1)
    enqueue(worker)
    with patch("ml_delivery.scheduling.deliver", side_effect=InterruptedError):
        with pytest.raises(InterruptedError):
            worker.deliver_notices()
    with patch("ml_delivery.scheduling.deliver", return_value=None) as send:
        now += timedelta(seconds=30)
        assert worker.deliver_notices() == {}
        send.assert_not_called()
        assert worker.status()["notices"]["pending"] == 1
        now += timedelta(seconds=1)
        assert worker.deliver_notices() == {}
        send.assert_called_once()
    assert worker.status()["notices"]["sent"] == 1


def test_late_return_without_replacement_keeps_the_acknowledgement(tmp_path: Path) -> None:
    now = START
    worker = Scheduler(tmp_path, clock=lambda: now, notify_timeout=1)
    enqueue(worker)

    def delayed(*args: object, **kwargs: object) -> None:
        nonlocal now
        now += timedelta(seconds=32)

    with patch("ml_delivery.scheduling.deliver", side_effect=delayed):
        assert worker.deliver_notices() == {}
    assert worker.status()["notices"]["sent"] == 1


def test_batch_continues_after_superseded_error(tmp_path: Path) -> None:
    now = START
    a, b = [Scheduler(tmp_path, clock=lambda: now, notify_timeout=1) for _ in range(2)]
    enqueue(a, "first")
    enqueue(a, "second")

    def late(receiver: object, notice: RetrainingNotice, *, timeout: float) -> str | None:
        nonlocal now
        if receiver is a.notifier and notice.notice_id == "first":
            now += timedelta(seconds=31)
            assert b.deliver_notices(limit=1) == {}
            return "stale"
        return None

    with patch("ml_delivery.scheduling.deliver", side_effect=late):
        assert a.deliver_notices() == {}
    assert a.status()["notices"]["sent"] == 2


@pytest.mark.parametrize("late", [None, "original failure"])
def test_clock_rollback_cannot_reuse_an_earlier_claim(tmp_path: Path, late: str | None) -> None:
    now = START
    a, b, c = [Scheduler(tmp_path, clock=lambda: now, notify_timeout=1) for _ in range(3)]
    enqueue(a)
    before: list[tuple[object, ...]] = []

    def deliver(receiver: object, notice: RetrainingNotice, *, timeout: float) -> str | None:
        nonlocal now
        if receiver is a.notifier:
            now = START + timedelta(seconds=31)
            assert b.deliver_notices() == {KEY: "replacement failure"}
            now = START
            with pytest.raises(InterruptedError):
                c.deliver_notices()
            before.append(saved(c))
            return late
        if receiver is b.notifier:
            # Backoff ends at START, so the next claim reuses A's exact deadline.
            now = START - timedelta(seconds=30)
            return "replacement failure"
        raise InterruptedError

    with patch("ml_delivery.scheduling.deliver", side_effect=deliver):
        errors = a.deliver_notices()
    assert saved(Scheduler(tmp_path)) == before[0]
    assert errors == {}


@pytest.mark.parametrize("exit_type", [SystemExit, KeyboardInterrupt])
def test_abnormal_receiver_exit_is_retryable(
    tmp_path: Path, exit_type: type[BaseException], caplog: pytest.LogCaptureFixture
) -> None:
    from ml_contracts.retraining import deliver

    class Broken:
        def notify(self, notice: RetrainingNotice) -> None:
            raise exit_type("PRIVATE")

    notice = RetrainingNotice(event="completed", job_id="sample", message="ready")
    worker = Scheduler(tmp_path, clock=lambda: START, notifier=Broken())
    error = worker.notify(notice, KEY)
    assert error and "PRIVATE" not in error + caplog.text
    retry = Scheduler(tmp_path, clock=lambda: START + timedelta(seconds=30))
    assert retry.status()["notices"]["pending"] == 1
    assert "PRIVATE" not in repr(saved(retry))
    assert retry.deliver_notices() == {}
    assert retry.status()["notices"]["sent"] == 1
    with pytest.raises(exit_type):
        deliver(Broken(), notice, timeout=None)


@pytest.mark.parametrize("restart", [False, True])
def test_retained_provider_checkpoint_cannot_modify_another_attempt(
    tmp_path: Path, restart: bool
) -> None:
    from ml_adapters.control import LeaseLostError
    from ml_contracts.scheduled_jobs import (
        OutboxDrainJob,
        ScheduledJobContext,
        ScheduledJobError,
        SlaCheckJob,
    )
    from ml_delivery.scheduling import JobScheduleSpec
    from pydantic import JsonValue

    now = START
    prior: list[ScheduledJobContext] = []

    def run(
        job: SlaCheckJob | OutboxDrainJob, context: ScheduledJobContext
    ) -> dict[str, JsonValue]:
        if context.attempt == 1:
            prior.append(context)
            raise ScheduledJobError("retry")
        before = Scheduler(tmp_path).status()["occurrences"]
        with pytest.raises(LeaseLostError):
            prior[0].checkpoint("stale")
        assert Scheduler(tmp_path).status()["occurrences"] == before
        context.checkpoint("valid")
        return {}

    def scheduler() -> Scheduler:
        return Scheduler(tmp_path, clock=lambda: now, job_runners={"sla-check": run})

    worker = scheduler()
    worker.register(
        JobScheduleSpec(
            schedule_id="test",
            starts_at=now,
            timezone="UTC",
            local_hour=0,
            job=SlaCheckJob(sla_path="sla.json", measurements_path="input.json"),
        )
    )
    assert worker.tick()[0]["state"] == "failed"
    now += timedelta(minutes=2)
    if restart:
        worker = scheduler()
    assert worker.tick()[0]["state"] == "succeeded"
    before = worker.status()
    with pytest.raises(LeaseLostError):
        prior[0].checkpoint("stale")
    with pytest.raises(LeaseLostError):
        worker.checkpoint(prior[0].occurrence_id, "stale", "other")
    assert scheduler().status() == before


@pytest.mark.parametrize("timeout", [0, -1])
def test_invalid_timeout_leaves_notice_available(tmp_path: Path, timeout: int) -> None:
    worker = Scheduler(tmp_path, clock=lambda: START, notify_timeout=timeout)
    enqueue(worker)
    before = saved(worker)
    with pytest.raises(ValueError):
        worker.deliver_notices()
    retry = Scheduler(tmp_path, clock=lambda: START)
    assert saved(retry) == before
    assert retry.deliver_notices() == {}
    assert retry.status()["notices"]["sent"] == 1
