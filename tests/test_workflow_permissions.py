"""Revoked broker references and damaged inputs must never become successful runs."""

from pathlib import Path

import pytest
from ml_delivery import Workflow
from ml_delivery.workflow_execution import current
from tests.test_workflow_2c import call

pytest_plugins = ["tests.test_workflow_2c"]


def test_revoked(project: Path) -> None:
    """Both an unattended ordinary worker and a revoked broker must refuse the fit."""
    row, broker = call(project, "ml-run", "submit", path="model.yaml", request_id="restricted")
    session = Workflow.open(workspace=str(project / "unused"))
    with pytest.raises(PermissionError):
        session.worker(once=True)
    broker.revoked = True
    with pytest.raises(PermissionError):
        session.worker(once=True, broker=broker)
    assert session.status(job_id=row["job_id"]).state == "queued"
    broker.revoked = False
    result = session.worker(once=True, broker=broker).require_success()
    assert result.job_id == row["job_id"]


def test_missing_snapshot(project: Path) -> None:
    """A preflight integrity failure must let the next queued job proceed."""
    root = project / "jobs"
    flow = Workflow.load(str(project / "model.yaml"), workspace=str(root))
    row = flow.submit(request_id="first")
    second = flow.edit(field="model.parameters.max_iter", value=400).submit(request_id="second")
    pin = current(root, job_id=row.job_id).binding.snapshot
    (root / "workflow-data" / f"{pin}-inventory.json").unlink()
    session = Workflow.open(workspace=str(root))
    assert session.worker(once=True).state == "failed"
    assert session.status(job_id=row.job_id).state == "failed"
    assert session.worker(once=True).require_success().job_id == second.job_id
