"""Discovery must isolate ambiguous providers without loading either one."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest
from ml_contracts.scheduled_jobs import JOB_RUNNER_GROUP, OutboxDrainJob, SlaCheckJob
from ml_delivery import scheduling
from ml_delivery.scheduling import JobScheduleSpec, Scheduler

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
    broken = _provider("outbox-drain")
    broken.load.side_effect = RuntimeError("PRIVATE")
    inventory = Mock(return_value=[duplicate, duplicate, broken])
    monkeypatch.setattr(scheduling, "entry_points", inventory)
    assert scheduling.discover_job_runners() == {}
    duplicate.load.assert_not_called()
    broken.load.assert_called_once()
    assert "PRIVATE" not in caplog.text and "did not load" in caplog.text
