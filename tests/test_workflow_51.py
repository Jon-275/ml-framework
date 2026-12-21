"""Explicit local schedule grants and atomic dispatch, with synthetic clocks only."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from shutil import copyfile
from unittest.mock import patch

import pytest
from ml_delivery import Workflow
from ml_delivery.intake_example import init_decision

GRANT = "ML_WORKFLOW_SCHEDULE_WORKSPACE"


def test_schedule(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Restart, overlap, grace and lost replies preserve one auditable dispatch."""
    from ml_adapters import workflow_ledger as ledger
    from ml_adapters import workflow_schedules as store
    from ml_delivery import workflow_schedule as runs
    from ml_delivery.scheduling import dispatch_workflow

    project = tmp_path / "fixture"
    init_decision(project, rows=1500)
    path = project / "schedule.yaml"
    copyfile(Path(__file__).parent / "fixtures/workflow/schedule.yaml", path)
    private = tmp_path / "workspace"
    draft = Workflow.load(str(path), workspace=str(private))
    session = Workflow.open(workspace=str(private))
    due = datetime(2026, 1, 3, 14, tzinfo=UTC)
    day = timedelta(days=1)
    monkeypatch.delenv(GRANT, raising=False)
    with pytest.raises(PermissionError):
        runs.register(draft, request_id="start")
    monkeypatch.setenv(GRANT, str(private))
    runs.tick(session, now=due)
    assert runs.status(session, request_id="absent") is None
    assert not private.exists()
    with patch.object(runs, "_now", return_value=due - timedelta(minutes=1)):
        created = runs.register(draft, request_id="start")
        assert runs.register(draft, request_id="start") == created
    series = created.schedule_id
    assert series
    assert created.details["next_due"] == due.isoformat()
    assert runs.status(session, request_id="start") is not None
    with pytest.raises(ledger.RequestConflict):
        runs.stop(session, schedule_id=series, request_id="start")
    (definition,) = runs._list(private)
    with pytest.raises(ledger.RequestConflict):
        ledger.bind_request(private, definition.template, authorize=lambda _: True)
    (project / "example.csv").unlink()
    runs.tick(session, now=due + timedelta(seconds=60))

    def current() -> dict[str, object]:
        reopened = Workflow.open(workspace=str(private))
        row = runs.status(reopened, schedule_id=series)
        assert row is not None
        return row.details

    assert current()["missed"] == 1
    observed = due + day + timedelta(seconds=59)
    with (
        patch.object(store, "_save", side_effect=RuntimeError("interrupted")),
        pytest.raises(RuntimeError),
    ):
        runs.tick(session, now=observed)
    assert current()["accepted_occurrences"] == 0
    pending = runs._list(private)
    dispatch_workflow(session, now=observed)
    with patch.object(runs, "_list", return_value=pending):
        runs.tick(session, now=observed)
    assert current()["accepted_occurrences"] == 1
    job = current()["last_job_id"]
    assert isinstance(job, str) and session.status(job_id=job).state == "queued"
    runs.tick(session, now=due + day * 2)
    assert current()["overlap"] == 1
    monkeypatch.delenv(GRANT)
    with pytest.raises(PermissionError):
        runs.stop(session, schedule_id=series, request_id="disable")
    runs.tick(session, now=due + day * 3)
    monkeypatch.setenv(GRANT, str(private))
    assert current()["skipped"] == 2
    stale = runs._list(private)
    with patch.object(runs, "_now", return_value=due + day * 3):
        stopped = runs.stop(session, schedule_id=series, request_id="disable")
    assert stopped == runs.stop(session, schedule_id=series, request_id="disable")
    assert runs.status(session, request_id="disable") is not None
    with patch.object(runs, "_list", return_value=stale):
        runs.tick(session, now=due + day * 3)
    runs.tick(session, now=due + day * 4)
    assert current()["skipped"] == 2
    with pytest.raises(ledger.RequestConflict):
        ledger.change_job(
            private,
            definition.template.workspace,
            "disable",
            "cancel",
            job,
            authorize=lambda _: True,
        )
    assert current()["stopped"] and current()["last_job_id"] == job
    assert current()["accepted_occurrences"] == 1


@pytest.mark.parametrize(
    ("start", "local", "expected"),
    [
        ("2026-03-08", "02:30", "2026-03-08T10:00:00+00:00"),
        ("2026-11-01", "01:30", "2026-11-01T08:30:00+00:00"),
    ],
)
def test_dst(start: str, local: str, expected: str) -> None:
    """Use the first valid time in gaps and earlier time of repeated hours."""
    from ml_delivery import workflow_schedule as runs
    from ml_delivery.schedule_calendar import first_due

    instant = datetime.fromisoformat(start).replace(tzinfo=UTC)
    assert (
        first_due(runs.Calendar(instant, "America/Los_Angeles", local, "a" * 64)).isoformat()
        == expected
    )
