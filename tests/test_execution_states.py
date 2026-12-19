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
