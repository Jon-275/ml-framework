"""Exercise scheduler handoffs in isolated local workspaces."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import uuid
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from itertools import count
from pathlib import Path
from unittest.mock import Mock

import pytest
from ml_adapters.control import LeaseLostError, StaleLeaseError
from ml_contracts.scheduled_jobs import ScheduledJob, ScheduledJobContext, SlaCheckJob
from ml_delivery import cli
from ml_delivery import scheduling as s
from pydantic import JsonValue

START = datetime(2026, 1, 1, 9, tzinfo=UTC)
AT = START + timedelta(days=2)
EXPECTED = ("occ-3249916899cbb9e1f2a5d6fbd418a79f", "occ-54cd157790e64a7c0ce5d7323eadc97e")


def job(name: str) -> s.JobScheduleSpec:
    return s.JobScheduleSpec(
        schedule_id=name,
        job=SlaCheckJob(sla_path="limits.json", measurements_path="measures.json"),
        starts_at=START,
        timezone="UTC",
    )


def perform(job: ScheduledJob, context: ScheduledJobContext) -> dict[str, JsonValue]:
    return {
        "attempt": context.attempt,
        "schedule": context.schedule_id,
        "due": context.due.isoformat(),
    }


def worker(root: Path) -> s.Scheduler:
    return s.Scheduler(root, clock=lambda: AT, job_runners={"sla-check": perform})


def generation(worker: s.Scheduler) -> int:
    with worker.journal._connect() as db:
        return int(db.execute("SELECT lease_generation FROM scheduler_state").fetchone()[0])


def manifest(root: Path) -> list[list[tuple[object, ...]]]:
    with s.Scheduler(root).journal._connect() as db:
        return [
            db.execute(sql).fetchall()
            for sql in (
                "SELECT * FROM schedules ORDER BY schedule_id",
                "SELECT * FROM occurrences ORDER BY due_at,occurrence_id",
                "SELECT * FROM occurrence_attempts ORDER BY occurrence_id,attempt",
                "SELECT * FROM scheduler_state",
                "SELECT * FROM notices ORDER BY notice_id",
            )
        ]


def test_pause_committed_at_claim_boundary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first = worker(tmp_path)
    first.register(job("first"))
    second = worker(tmp_path)
    claim = first._claim

    def pause(item: s.PlannedOccurrence, plan: s.SchedulePlan) -> tuple[s.Lease, s.Schedule] | None:
        second.enable("first", False)
        return claim(item, plan)

    monkeypatch.setattr(first, "_claim", pause)
    assert first.tick() == []
    assert generation(first) == 0 and first.status()["attempts"] == []


@pytest.mark.parametrize("selected", [None, "first"])
def test_cli_and_two_phase_api_match(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    selected: str | None,
) -> None:
    for key in tuple(os.environ):
        if key.startswith("ML_DELIVERY_NOTIFY_"):
            monkeypatch.delenv(key)
    monkeypatch.setattr(s, "_utc_now", lambda: AT)
    inventory = Mock(return_value=({"sla-check": perform}, set()))
    monkeypatch.setattr(s, "_runner_inventory", inventory)
    template = tmp_path / "source"
    for name in ("second", "first"):
        worker(template).register(job(name))
    left = shutil.copytree(template, tmp_path / "cli")
    right = shutil.copytree(template, tmp_path / "api")
    args = ["schedule-tick"] if selected is None else ["schedule-run", "--schedule-id", selected]
    for root in (left, right):
        ids = count(1)
        monkeypatch.setattr(uuid, "uuid4", lambda ids=ids: uuid.UUID(int=next(ids)))
        if root == left:
            assert cli.main(["--workspace", str(root), *args, "--at", AT.isoformat()]) == 0
            expected = json.loads(capsys.readouterr().out)
        else:
            planner = s.Scheduler(root, worker_id="planner")
            inventory.reset_mock()
            plan = planner.plan(AT, selected)
            assert plan == planner.plan(AT, selected)
            assert tuple(item.occurrence_id for item in plan.items) == (
                EXPECTED if selected is None else EXPECTED[1:]
            )
            assert generation(planner) == 0 and planner.status()["attempts"] == []
            inventory.assert_not_called()
            executor = s.Scheduler(root)
            actual = executor.run_plan(plan)
            assert actual == expected
            assert executor.run_plan(plan) == []
    assert manifest(left) == manifest(right)
    rows = worker(right).status()["occurrences"]
    assert len(rows) == (6 if selected is None else 3)
    assert sum(r["state"] == "coalesced" for r in rows) == len(rows) * 2 // 3
    assert generation(worker(right)) == len(rows) // 3


def test_stale_plan_never_spends_another_attempt(tmp_path: Path) -> None:
    now = AT
    old = []

    def fail(job: ScheduledJob, context: ScheduledJobContext) -> dict[str, JsonValue]:
        old.append(context)
        raise ValueError("first attempt")

    initial = s.Scheduler(
        tmp_path, clock=lambda: now, worker_id="same", job_runners={"sla-check": fail}
    )
    initial.register(job("first"))
    stale = initial.plan()
    assert initial.run_plan(stale)[0]["state"] == "failed"
    now += timedelta(minutes=5)
    successor = s.Scheduler(
        tmp_path, clock=lambda: now, worker_id="same", job_runners={"sla-check": perform}
    )
    assert successor.run_plan(stale) == []
    assert generation(successor) == 1
    fresh = successor.plan(AT)
    assert successor.run_plan(fresh)[0]["state"] == "succeeded"
    saved = manifest(tmp_path)
    with pytest.raises(LeaseLostError):
        old[0].checkpoint("stale")
    assert successor.run_plan(fresh) == []
    assert generation(successor) == 2 and manifest(tmp_path) == saved


@pytest.mark.parametrize(
    "change", ["pause", "replace", "coalesce", "other workspace", "scope", "cutoff"]
)
def test_plan_cannot_override_the_journal(tmp_path: Path, change: str) -> None:
    agent = worker(tmp_path)
    agent.register(job("first"))
    plan = agent.plan()
    if change == "pause":
        agent.enable("first", False)
    elif change == "replace":
        agent.register(job("first").model_copy(update={"local_hour": 7}), replace=True)
    elif change == "coalesce":
        agent.plan(AT + timedelta(days=1))
    elif change == "other workspace":
        other = worker(tmp_path / "other")
        other.register(job("first"))
        other.plan()
        with pytest.raises(ValueError, match="workspace"):
            other.run_plan(plan)
        assert generation(other) == 0
        return
    elif change == "scope":
        agent.register(job("second"))
        plan = replace(plan, schedule_id="second")
    else:
        plan = replace(plan, at=START)
    assert agent.run_plan(plan) == []
    assert generation(agent) == 0


def test_invalid_schedule_and_expiry_only_queue_notices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    notify = Mock()
    discover = Mock(side_effect=AssertionError("no discovery"))
    monkeypatch.setattr(s, "_runner_inventory", discover)
    now = AT
    agent = s.Scheduler(tmp_path, clock=lambda: now, notifier=notify)
    for name in ("first", "second", "broken"):
        agent.register(job(name))
    with agent.journal._connect() as db:
        db.execute("UPDATE schedules SET config='PRIVATE' WHERE schedule_id='broken'")
    initial = agent.plan()
    assert len(initial.items) == 2
    first = initial.items[0]
    claim = agent._claim(first, initial)
    assert claim is not None
    lease, spec = claim
    now += timedelta(seconds=901)
    current = agent.plan(AT)
    assert current == agent.plan(AT)
    assert generation(agent) == 1
    assert "PRIVATE" not in repr(current) + caplog.text
    assert "limits.json" not in repr(current)
    assert agent._queued == []
    assert not notify.mock_calls
    discover.assert_not_called()
    with agent.journal._connect() as db:
        assert db.execute("SELECT state FROM notices").fetchall() == [("pending",), ("pending",)]
    assert not agent._renew(lease)
    with agent.journal._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        with pytest.raises(StaleLeaseError):
            lease.fence.check(db)
    assert not agent._finish(lease, spec, {"state": "succeeded"})
    assert not (tmp_path / "analytics.duckdb").exists()
    assert not (tmp_path / "snapshots").exists()
    restarted = s.Scheduler(tmp_path, clock=lambda: now, notifier=notify)
    restarted.deliver_notices()
    assert notify.notify.call_count == 2
    restarted.deliver_notices()
    assert notify.notify.call_count == 2


def test_tick_defers_remaining_planned_notices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A receiver outage must leave later notices due and allow eligible jobs to run."""
    agent = worker(tmp_path)
    for name in ("first", "second", "third", "valid"):
        agent.register(job(name))
    with agent.journal._connect() as db:
        db.execute("UPDATE schedules SET config='invalid' WHERE schedule_id!='valid'")
    send = Mock(return_value="timeout")
    monkeypatch.setattr(s, "deliver", send)
    assert [row["state"] for row in agent.tick()] == ["succeeded"]
    with agent.journal._connect() as db:
        rows = db.execute(
            "SELECT attempts FROM notices WHERE state='pending' "
            "AND payload LIKE '%schedule_invalid%'"
        ).fetchall()
    assert sorted(rows) == [(0,), (0,), (1,)]
    send.return_value = None
    send.reset_mock()
    assert worker(tmp_path).deliver_notices() == {}
    assert send.call_count == 2


def test_interrupted_plan_rolls_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agent = worker(tmp_path)
    agent.register(job("first"))
    before = manifest(tmp_path)

    def interrupt(*args: object) -> None:
        raise sqlite3.OperationalError("storage fault")

    with monkeypatch.context() as patch:
        patch.setattr(agent, "_plan_one", interrupt)
        with pytest.raises(sqlite3.OperationalError, match="storage fault"):
            agent.plan()
    assert manifest(tmp_path) == before
    assert len(worker(tmp_path).plan().items) == 1


def test_historical_replay_matches_saved_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from ml_adapters import SnapshotStore
    from ml_contracts import RetrainingConfig
    from ml_delivery.demo import synthetic_dataset
    from ml_delivery.models import public_model
    from ml_framework import split_dataset

    for name in tuple(os.environ):
        if name.startswith("ML_DELIVERY_NOTIFY_"):
            monkeypatch.delenv(name)
    monkeypatch.setattr(s, "_utc_now", lambda: AT)
    template = tmp_path / "source"
    source, frame = synthetic_dataset(rows=180)
    data = source.model_copy(
        update={
            "target": None,
            "columns": source.columns[:-1],
            "split": source.split.model_copy(update={"strategy": "temporal"}),
        }
    )
    frame = frame.drop(columns="renewed")
    store = SnapshotStore(template / "snapshots")
    store.freeze(
        s.FrameSource(frame),
        data,
        "source",
        source_version="fixture",
        preparation_revision="fixture",
        as_of=START,
    )
    spec = s.ScheduleSpec(
        schedule_id="clusters",
        model=public_model(data, "kmeans"),
        source_snapshot="source",
        mode="historical-replay",
        starts_at=AT,
        timezone="UTC",
        retraining=RetrainingConfig(min_samples=1),
    )
    prepared = worker(template)
    prepared.register(spec)
    # Give both sides the same extraction timestamp, independent of the scheduler clock.
    released = prepared._snapshot(spec, AT)
    assert released is not None
    frozen, eligible = store.load(released)
    reserved = split_dataset(frame, data).test
    assert len(eligible) == 144 and set(eligible.account_id).isdisjoint(reserved.account_id)
    left = shutil.copytree(template, tmp_path / "cli")
    right = shutil.copytree(template, tmp_path / "split")
    assert cli.main(["--workspace", str(left), "schedule-tick", "--at", AT.isoformat()]) == 0
    expected = json.loads(capsys.readouterr().out)
    plan = worker(right).plan()
    assert worker(right).journal.run_ids() == ()
    actual = worker(right).run_plan(plan)
    assert actual[0]["state"] == "succeeded" and actual[0]["release"] is None
    assert actual == expected and actual[0]["snapshot_id"] == released
    key = plan.items[0].occurrence_id
    assert worker(left).journal.completed(key) == worker(right).journal.completed(key)
    for root in (left, right):
        assert SnapshotStore(root / "snapshots").load(released)[0] == frozen


def test_changed_definition_and_claim_interruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = worker(tmp_path)
    agent.register(job("first"))
    plan = agent.plan()
    item = plan.items[0]
    for other in (
        replace(item, config_digest="0" * 64),
        replace(item, due=START),
        replace(item, schedule_id="other"),
    ):
        assert agent.run_plan(replace(plan, items=(other,))) == []
    assert generation(agent) == 0
    before = manifest(tmp_path)
    from ml_adapters.control import next_lease_generation

    def fail_after_counter(db: sqlite3.Connection) -> int:
        next_lease_generation(db)
        raise sqlite3.OperationalError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(s, "next_lease_generation", fail_after_counter)
        with pytest.raises(sqlite3.OperationalError, match="interrupted"):
            agent.run_plan(plan)
    assert manifest(tmp_path) == before
    assert worker(tmp_path).run_plan(plan)[0]["state"] == "succeeded"


def test_split_stop_between_jobs(tmp_path: Path) -> None:
    agent = worker(tmp_path)
    for name in ("first", "second"):
        agent.register(job(name))
    plan = agent.plan()
    stop = iter([False, True])
    assert (
        agent.run_plan(plan, stop_requested=lambda: next(stop))[0]["occurrence_id"] == EXPECTED[0]
    )
    assert generation(agent) == 1
    assert worker(tmp_path).run_plan(plan)[0]["occurrence_id"] == EXPECTED[1]
    assert generation(agent) == 2


@pytest.mark.parametrize("replacement_delay", [0, 90])
def test_replaced_running_job_cannot_retry_after_expiry(
    tmp_path: Path, replacement_delay: int
) -> None:
    now = AT

    def reopen() -> s.Scheduler:
        return s.Scheduler(
            tmp_path, clock=lambda: now, worker_id="same", job_runners={"sla-check": perform}
        )

    origin = reopen()
    spec = job("first")
    origin.register(spec)
    stale = origin.plan()
    item = stale.items[0]
    claimed = origin._claim(item, stale)
    assert claimed is not None
    lease, _ = claimed
    replacement = spec.model_copy(
        update={"starts_at": START + timedelta(days=replacement_delay), "local_hour": 8}
    )
    successor = reopen()
    successor.register(replacement, replace=True)
    now += timedelta(seconds=901)
    current = successor.plan()
    assert all(candidate.occurrence_id != item.occurrence_id for candidate in current.items)
    with successor.journal._connect() as db:
        state = db.execute(
            "SELECT state,attempts,next_attempt_at FROM occurrences WHERE occurrence_id=?",
            [item.occurrence_id],
        ).fetchone()
        assert state == ("coalesced", 1, None)
        assert db.execute(
            "SELECT state,code FROM occurrence_attempts WHERE occurrence_id=?", [item.occurrence_id]
        ).fetchall() == [("failed", "lease_expired")]
        notice = json.loads(db.execute("SELECT payload FROM notices").fetchone()[0])
        assert notice["final"] and notice["next_attempt_at"] is None
        assert "replaced" in notice["message"]
    assert len(successor.run_plan(current)) == int(replacement_delay == 0)
    now += timedelta(minutes=5)
    assert reopen().tick() == []
    assert not origin._renew(lease)
    assert generation(origin) == 1 + int(replacement_delay == 0)


def test_pre_upgrade_retry_of_retired_definition_is_denied(tmp_path: Path) -> None:
    agent = worker(tmp_path)
    agent.register(job("first"))
    plan = agent.plan()
    item = plan.items[0]
    assert agent._claim(item, plan) is not None
    later = job("first").model_copy(update={"starts_at": AT + timedelta(days=90)})
    agent.register(later, replace=True)
    # Earlier sweeps could leave a retired job retryable under the replacement.
    with agent.journal._connect() as db:
        db.execute(
            "UPDATE occurrences SET state='failed',code='lease_expired',lease_owner=NULL,"
            "lease_expires_at=NULL WHERE occurrence_id=?",
            [item.occurrence_id],
        )
        db.execute(
            "UPDATE occurrence_attempts SET state='failed',code='lease_expired' "
            "WHERE occurrence_id=?",
            [item.occurrence_id],
        )
    handoff = replace(plan, items=(replace(item, attempts=1, config_digest=later.digest()),))
    assert agent.plan().items == ()
    assert agent.run_plan(handoff) == []
    assert generation(agent) == 1


def test_exhausted_history_keeps_its_identity_after_replacement(tmp_path: Path) -> None:
    from ml_contracts import RetrainingConfig

    old = job("first").model_copy(update={"retraining": RetrainingConfig(max_attempts=1)})
    agent = s.Scheduler(tmp_path, clock=lambda: AT, job_runners={})
    agent.register(old)
    initial = agent.plan()
    assert agent.run_plan(initial)[0]["state"] == "failed"
    assert agent.plan().items == ()
    agent.register(job("first").model_copy(update={"local_hour": 8}), replace=True)
    current = agent.plan()
    assert len(current.items) == 1
    assert current.items[0].occurrence_id != initial.items[0].occurrence_id
    with agent.journal._connect() as db:
        assert db.execute(
            "SELECT state,code,attempts FROM occurrences WHERE occurrence_id=?",
            [initial.items[0].occurrence_id],
        ).fetchone() == ("failed", "attempts_exhausted", 1)


@pytest.mark.parametrize(
    ("month", "day", "hour", "utc", "minute"), [(3, 8, 2, 10, 0), (11, 1, 1, 8, 30)]
)
def test_fold_and_gap_baseline(month: int, day: int, hour: int, utc: int, minute: int) -> None:
    """A missing local minute advances and a repeated minute chooses the earlier fold."""
    from ml_contracts import canonical_digest

    start = datetime(2026, month, day, 7, tzinfo=UTC)
    spec = job("dst").model_copy(
        update={
            "starts_at": start,
            "local_hour": hour,
            "local_minute": 30,
            "timezone": "America/Los_Angeles",
        }
    )
    due = datetime(2026, month, day, utc, minute, tzinfo=UTC)
    assert s.first_due(s.load_schedule(spec.model_dump_json())) == due
    key = canonical_digest({"schedule": spec.digest(), "due": due.isoformat()})
    assert s.occurrence_id(spec, due) == "occ-" + key[:32]
    assert s.next_due(due, spec) == datetime(2026, month, day + 1, 9, 30, tzinfo=UTC)


def test_late_success_cannot_replace_retry(tmp_path: Path) -> None:
    """Let a competing worker finish first without relying on wall clock sleeps."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    now = START
    first = s.Scheduler(tmp_path, clock=lambda: now, worker_id="old")
    first.register(job("stale"))
    plan = first.plan()
    (item,) = plan.items
    claim = first._claim(item, plan)
    assert claim
    lease, spec = claim
    resume = Event()

    def late() -> bool:
        assert resume.wait(30)
        return first._finish(lease, spec, {"state": "succeeded", "result": {"attempt": 1}})

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(late)
        try:
            second = s.Scheduler(
                tmp_path, clock=lambda: now, worker_id="new", job_runners={"sla-check": perform}
            )
            now += timedelta(seconds=901)
            assert second.tick(START) == []
            now += timedelta(seconds=120)
            assert len(second.tick(START)) == 1
            before = manifest(tmp_path)
        finally:
            resume.set()
        assert not future.result()
    assert manifest(tmp_path) == before
    with second.journal._connect() as db:
        assert db.execute(
            "SELECT occurrence_id,state,attempts,lease_generation FROM occurrences"
        ).fetchall() == [(item.occurrence_id, "succeeded", 2, 2)]
        assert db.execute(
            "SELECT state,worker FROM occurrence_attempts ORDER BY attempt"
        ).fetchall() == [("failed", "old"), ("succeeded", "new")]


def test_calendar_replay_without_worker() -> None:
    """Recreate missed days from JSON alone, with no scheduler or journal."""
    from ml_delivery import schedule_calendar as calendar

    spec = job("restart")
    retained = spec.model_dump_json()
    due = START
    for day in range(7):
        restored = s.load_schedule(retained)
        assert restored.model_dump_json() == retained
        assert due == START + timedelta(days=day)
        assert calendar.occurrence_id(restored, due) == s.occurrence_id(spec, due)
        due = calendar.next_due(due, restored)
    skipped = spec.model_copy(update={"timezone": "Pacific/Apia"})
    with pytest.raises(ValueError, match="could not resolve"):
        calendar.due_on(datetime(2011, 12, 30, tzinfo=UTC).date(), skipped)
