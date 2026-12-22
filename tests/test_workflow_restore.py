"""Recover a stopped synthetic workflow only under a separate operator approval."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from ml_delivery import Workflow
from ml_delivery.intake_example import init_decision


def test_copied_series(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A schedules-only ledger from an older installation cannot silently fork."""
    root = tmp_path / "private"
    project = tmp_path / "project"
    init_decision(project, rows=1500)
    source = project / "schedule.yaml"
    shutil.copyfile(Path(__file__).parent / "fixtures/workflow/schedule.yaml", source)
    monkeypatch.setenv("ML_WORKFLOW_SCHEDULE_WORKSPACE", str(root))
    design = Workflow.load(str(source), workspace=str(root))
    design.schedule(request_id="daily")
    (root / ".workflow-origin").unlink(missing_ok=True)
    backup = root.rename(tmp_path / "stopped")
    shutil.copytree(backup, root)
    before = (root / "workflow.sqlite").read_bytes()
    with pytest.raises(PermissionError):
        design.schedule(request_id="daily")
    assert (root / "workflow.sqlite").read_bytes() == before
    assert not (root / ".workflow-origin").exists()


def test_restore(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Restore a complete stopped tree to its original path and replay accepted IDs."""
    from ml_adapters.workflow_ledger import pending
    from ml_delivery.workflow_execution import _key
    from ml_delivery.workflow_restore import authorize_restore, checkpoint

    root = tmp_path / "work"
    project = tmp_path / "project"
    init_decision(project, rows=1500)
    source = project / "schedule.yaml"
    shutil.copyfile(Path(__file__).parent / "fixtures/workflow/schedule.yaml", source)
    monkeypatch.chdir(project)
    monkeypatch.setenv("ML_WORKFLOW_SCHEDULE_WORKSPACE", str(root))
    design = Workflow.draft(template="renewal", workspace=str(root))
    job = design.submit(request_id="accepted").require_job_id()
    done = design.run(request_id="foreground").require_success()
    run = done.require_run_id()
    scheduled = Workflow.load(str(source), workspace=str(root)).schedule(request_id="daily")
    series = scheduled.schedule_id
    assert series
    key, digest = checkpoint(root)
    assert key == _key(root)
    backup = root.rename(tmp_path / "stopped")
    shutil.copytree(backup, root)
    with pytest.raises(PermissionError):
        design.submit(request_id="accepted")
    authority = tmp_path / "operator.json"

    def restore(path: Path = root, approved: str = key, expected: str = digest) -> None:
        authorize_restore(
            path, expected_key=approved, expected_digest=expected, authority=authority
        )

    with pytest.raises(PermissionError):
        authorize_restore(root, expected_key=key, expected_digest=digest, authority=root / "grant")
    with pytest.raises(ValueError):
        restore(backup)
    with pytest.raises(ValueError):
        restore(approved="w-" + "f" * 64)
    with pytest.raises(ValueError):
        restore(expected="0" * 64)
    model = next((root / "workflow-data").rglob("*-bundle.bin"))
    content = model.read_bytes()
    model.write_bytes(content + b"altered")
    with pytest.raises(ValueError):
        restore()
    model.write_bytes(content)
    link = root / "link"
    link.symlink_to(model)
    with pytest.raises(ValueError, match="Expected ordinary private workspace files"):
        restore()
    assert not authority.exists()
    link.unlink()

    extra = root / "extra"
    extra.touch()
    extra.chmod(0o660)
    link.hardlink_to(extra)
    with pytest.raises(ValueError, match="Expected ordinary private workspace files"):
        restore()
    assert not authority.exists()
    link.unlink()
    with pytest.raises(PermissionError, match="operator-controlled private location"):
        restore()
    extra.unlink()
    assert not authority.exists()
    restore()
    with pytest.raises(PermissionError):
        design.submit(request_id="accepted")
    monkeypatch.setenv("ML_WORKFLOW_RESTORE_AUTHORITY", str(authority))
    assert _key(root) == key
    session = Workflow.open(workspace=str(root))
    assert session.status(request_id="accepted").job_id == job
    assert session.status(job_id=job).request_id == "accepted"
    assert session.verify(run_id=run).require_success().analysis_id == done.analysis_id
    assert session.status(schedule_id=series).details["state"] == "registered"
    assert design.submit(request_id="accepted").require_job_id() == job
    assert [row.job_id for row in pending(root, key, authorize=lambda b: b.workspace == key)] == [
        job
    ]
    reply = subprocess.check_output(
        [
            str(Path(sys.executable).with_name("ml-delivery")),
            "--workspace",
            str(root),
            "workflow",
            "--json",
            "status",
            "--request-id",
            "accepted",
        ]
    )
    assert json.loads(reply)["job_id"] == job
    model.write_bytes(content + b"altered")
    with pytest.raises(ValueError):
        session.verify(run_id=run).require_success()
    model.write_bytes(content)
    assert session.stop_schedule(schedule_id=series, request_id="stop").details["stopped"]
    assert checkpoint(root)[0] == key
    root.rename(tmp_path / "retired")
    shutil.copytree(backup, root)
    with pytest.raises(PermissionError):
        design.submit(request_id="accepted")
