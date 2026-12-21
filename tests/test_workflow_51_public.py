"""Public schedule verbs never create a timer or run a model in this test."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from shutil import copyfile
from unittest.mock import patch

import pytest
from ml_delivery import Workflow, workflow_jobs, workflow_schedule
from ml_delivery.cli import main
from ml_delivery.intake_example import init_decision


def test_schedule_public(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Operator sees the same registration, queued job and stop via both public clients."""
    project = tmp_path / "sample"
    init_decision(project, rows=1500)
    path = project / "schedule.yaml"
    copyfile(Path(__file__).parent / "fixtures/workflow/schedule.yaml", path)
    private = tmp_path / "private"
    prefix = ["--workspace", str(private), "workflow", "--json"]
    time = datetime(2026, 1, 1, 14, tzinfo=UTC)
    draft = Workflow.load(str(path), workspace=str(private))
    session = Workflow.open(workspace=str(private))
    monkeypatch.setenv("ML_WORKFLOW_SCHEDULE_WORKSPACE", str(tmp_path))
    with pytest.raises(PermissionError):
        draft.schedule(request_id="daily")
    with pytest.raises(ValueError):
        draft.submit(request_id="not-scheduled")
    assert not private.exists()
    monkeypatch.setenv("ML_WORKFLOW_SCHEDULE_WORKSPACE", str(private))
    with patch.object(workflow_schedule, "_now", return_value=time - timedelta(minutes=5)):
        assert main([*prefix, "schedule", str(path), "--request-id", "daily"]) == 0
        data = json.loads(capsys.readouterr().out)
        assert data == json.loads(json.dumps(draft.schedule(request_id="daily").to_dict()))
    series = data["schedule_id"]
    assert series == session.status(request_id="daily").schedule_id
    with pytest.raises(ValueError):
        session.status(schedule_id=series, request_id="daily")
    with (
        patch.object(workflow_jobs, "claim", side_effect=LookupError("before fit")),
        patch.object(workflow_schedule, "_now", return_value=time),
        pytest.raises(LookupError),
    ):
        session.worker(once=True)
    assert main([*prefix, "status", "--schedule-id", series]) == 0
    job = json.loads(capsys.readouterr().out)["details"]["last_job_id"]
    assert session.status(job_id=job).state == "queued"
    with patch.object(workflow_schedule, "_now", return_value=time + timedelta(minutes=1)):
        assert (
            main([*prefix, "stop-schedule", "--schedule-id", series, "--request-id", "stop"]) == 0
        )
    stopped = json.loads(capsys.readouterr().out)
    assert (
        stopped["details"] == session.stop_schedule(schedule_id=series, request_id="stop").details
    )
    assert session.status(request_id="stop").details["stopped"]
    from ml_reporting.io import ModelIO

    with (
        patch.object(ModelIO, "report_lookup", return_value=("run", "report")),
        pytest.raises(ValueError, match="ambiguous"),
    ):
        session.status(request_id="stop")
