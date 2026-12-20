"""Discovery must isolate ambiguous providers without loading either one."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest
from ml_contracts.scheduled_jobs import (
    JOB_RUNNER_GROUP,
    OutboxDrainJob,
    ScheduledJobContext,
    ScheduledJobRunner,
    SlaCheckJob,
)
from ml_delivery import scheduling
from ml_delivery.scheduling import JobScheduleSpec, Scheduler
from pydantic import JsonValue

DUE = datetime(2026, 1, 1, 9, tzinfo=UTC)


def _jobs(root: Path) -> Scheduler:
    """Register two independent kinds for the same instant."""
    worker = Scheduler(root, clock=lambda: DUE)
    for job in (
        SlaCheckJob(sla_path="sla.json", measurements_path="measurements.json"),
        OutboxDrainJob(outbox_path="outbox.db", provider="salesforce"),
    ):
        worker.register(
            JobScheduleSpec(schedule_id=job.kind, job=job, timezone="UTC", starts_at=DUE)
        )
    return worker


def _provider(kind: str) -> Mock:
    """Count imports independently of calls to the loaded function."""
    point = Mock()
    point.name = kind
    point.load.return_value.return_value = {"ok": True}
    return point


@pytest.mark.parametrize("reverse", [False, True])
def test_duplicate_provider_isolation_and_repair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, reverse: bool
) -> None:
    left, right = _provider("sla-check"), _provider("sla-check")
    healthy = _provider("outbox-drain")
    left.load.side_effect = RuntimeError("PRIVATE")
    points = [left, healthy, right]
    if reverse:
        points.reverse()
    inventory = Mock(side_effect=lambda **kw: iter(points))
    monkeypatch.setattr(scheduling, "entry_points", inventory)
    worker = _jobs(tmp_path)
    outcomes = worker.tick()
    inventory.assert_called_once_with(group=JOB_RUNNER_GROUP)
    left.load.assert_not_called()
    right.load.assert_not_called()
    healthy.load.return_value.assert_called_once()
    assert set(worker.job_runners()) == {"outbox-drain"}
    assert len(outcomes) == 2
    (failure,) = [o for o in outcomes if o["state"] == "failed"]
    assert failure["code"] == "job_failed" and "multiple" in str(failure["error"])
    status = Scheduler(tmp_path).status()
    assert "PRIVATE" not in str(status) + caplog.text
    assert any(a["code"] == "job_failed" for a in status["attempts"])
    assert "multiple" in str(status["occurrences"])
    assert worker.tick() == []
    points.remove(left)
    later = DUE + timedelta(minutes=2)
    restarted = Scheduler(tmp_path, clock=lambda: later)
    [retry] = restarted.tick()
    assert retry["state"] == "succeeded"
    right.load.return_value.assert_called_once()
    healthy.load.return_value.assert_called_once()
    assert restarted.tick() == []
    final = restarted.status()
    assert len(final["occurrences"]) == 2 and len(final["attempts"]) == 3
    assert all(o["state"] == "succeeded" for o in final["occurrences"])


def test_public_inventory_omits_conflicts_and_broken_providers(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    duplicate = _provider("sla-check")
    broken = _provider("PRIVATE")
    broken.load.side_effect = RuntimeError("PRIVATE")
    inventory = Mock(return_value=[duplicate, duplicate, broken])
    monkeypatch.setattr(scheduling, "entry_points", inventory)
    assert scheduling.discover_job_runners() == {}
    duplicate.load.assert_not_called()
    broken.load.assert_called_once()
    assert "PRIVATE" not in caplog.text and "did not load" in caplog.text


@pytest.mark.parametrize("after_write", [False, True])
def test_lost_lease_replays_with_one_destination_effect(tmp_path: Path, after_write: bool) -> None:
    """Lose the lease on either side of a fake destination's idempotent write."""
    now = DUE
    effects: dict[str, int] = {}
    requests: list[str] = []
    generations: list[int] = []

    def clock() -> datetime:
        return now

    def drain(
        job: SlaCheckJob | OutboxDrainJob, context: ScheduledJobContext
    ) -> dict[str, JsonValue]:
        """Simulate an acknowledged write and a consumer checking between batches."""
        nonlocal now
        assert job.kind == "outbox-drain"
        state = Scheduler(tmp_path).status()["occurrences"][0]
        generation = state["lease_generation"]
        assert isinstance(generation, int)
        generations.append(generation)
        for stage in ("before", "after"):
            if context.attempt == 1 and (stage == "after") == after_write:
                now += timedelta(seconds=901)
                Scheduler(tmp_path, clock=clock)._plan(now)
            context.checkpoint(stage)
            if stage == "before":
                requests.append(context.occurrence_id)
                effects.setdefault(context.occurrence_id, context.attempt)
        return {"sent": 1}

    providers: dict[str, ScheduledJobRunner] = {"outbox-drain": drain}
    worker = Scheduler(tmp_path, clock=clock, job_runners=providers)
    worker.register(
        JobScheduleSpec(
            schedule_id="drain",
            starts_at=now,
            timezone="UTC",
            job=OutboxDrainJob(outbox_path="outbox.db", provider="salesforce"),
        )
    )
    [lost] = worker.tick()
    assert lost["code"] == "lease_lost" and len(requests) == int(after_write)
    now += timedelta(minutes=2)
    restarted = Scheduler(tmp_path, clock=clock, job_runners=providers)
    [retry] = restarted.tick()
    assert retry["state"] == "succeeded"
    assert restarted.tick() == []
    state = Scheduler(tmp_path).status()
    [occurrence] = state["occurrences"]
    assert occurrence["state"] == "succeeded" and occurrence["attempts"] == 2
    assert [a["code"] for a in state["attempts"]] == ["lease_expired", None]
    assert generations[1] > generations[0]
    assert requests == [occurrence["occurrence_id"]] * (1 + int(after_write))
    assert list(effects.values()) == [1 if after_write else 2]


def test_discovery_names_affected_jobs_without_logging_untrusted_names(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    points = [_provider(name) for name in ("sla-check", "outbox-drain", "PRIVATE\nmisleading")]
    monkeypatch.setattr(scheduling, "entry_points", Mock(return_value=points * 2))
    assert scheduling.discover_job_runners() == {}
    assert "outbox-drain" in caplog.text and "sla-check" in caplog.text
    assert "3 job kinds" in caplog.text and "PRIVATE" not in caplog.text
    for point in points:
        point.load.assert_not_called()


def test_provider_inventory_freezes_discovery_before_loading() -> None:
    """A provider that mutates its input cannot bypass duplicate checks."""
    import logging

    from ml_delivery.job_providers import inventory

    a, b = _provider("sla-check"), _provider("sla-check")
    other = _provider("outbox-drain")
    points = [other, a, b]

    def load() -> Mock:
        points.clear()
        return Mock()

    other.load.side_effect = load
    runners, conflicts = inventory(
        iter(points), scheduling._load_provider, logging.getLogger(__name__)
    )
    assert conflicts == {"sla-check"}
    assert set(runners) == {"outbox-drain"}
    assert not points
    for point in [a, b]:
        point.load.assert_not_called()
