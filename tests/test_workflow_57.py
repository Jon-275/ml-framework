"""S08 must reuse a pinned batch even across loss of the original client."""

import json
from pathlib import Path

import pytest
from ml_delivery import Workflow
from ml_delivery.intake_example import init_decision
from tests.test_workflow_32 import NOW, _batch
from tests.test_workflow_35 import request
from tests.test_workflow_50 import _plan


def test_s08(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Deliver one local signal without inferring missing labels or refitting."""
    root = tmp_path / "project"
    init_decision(root, rows=1500)
    monkeypatch.chdir(root)
    fit = (
        Workflow.draft(template="renewal", workspace="unused")
        .run(request_id="fit1")
        .require_success()
    )
    spec, raw = _batch()
    raw = raw.replace(b"b007", b"private-sentinel")
    doc = spec.model_dump(mode="json")
    doc["model"]["artifact_run"] = fit.require_run_id()
    Path("batch.csv").write_bytes(raw)
    batch = Workflow.from_draft(doc, workspace="unused").run(request_id="batch1").require_success()
    policy = _plan(0).model_dump(mode="json")
    policy.update(
        reference_start="1992-06-19T00:00:00Z",
        reference_end="1993-04-15T00:00:00Z",
        observe_start=NOW,
        observe_end="1994-02-11T00:00:00Z",
        as_of="1994-02-11T00:00:00Z",
        reference_run=fit.run_id,
        score_run=batch.run_id,
    )
    doc.update(mode="monitor", monitoring=policy)
    config = root / "window.json"
    config.write_text(json.dumps(doc))
    from unittest.mock import patch

    from ml_delivery import workflow_monitor

    session = Workflow.open(workspace="unused")
    monitor = Workflow.from_draft(doc, workspace="unused")
    with patch.object(workflow_monitor, "commit_window", side_effect=OSError("disk full")):
        stopped = monitor.run(request_id="watch")
    assert stopped.state == "output_failed"
    pointer = stopped.require_run_id()
    with pytest.raises(ValueError):
        session.report(run_id=pointer, request_id="recover")
    with pytest.raises(ValueError):
        session.verify(run_id=pointer)
    assert session.status(run_id=pointer).state == "output_failed"
    assert session.status(job_id=stopped.require_job_id()).state == "output_failed"
    assert not Path("unused/workflow-data/monitor.sqlite").exists()
    restored = monitor.run(request_id="watch").require_success()
    assert restored.run_id == pointer and session.verify(run_id=pointer).state == "succeeded"
    results = [
        request(root, config, "ml-monitor", "run", path="window.json", request_id="watch")
        for _ in range(2)
    ]
    signal = results[0]
    assert signal["state"] == "succeeded", signal
    assert signal["details"]["split_counts"]["score"] == 8
    assert signal["decision"]["verdict"] == "unavailable"
    assert signal["analysis_id"] == results[1]["analysis_id"]
    assert "0.665" in json.dumps(signal) and "private-sentinel" not in json.dumps(signal)

    from shutil import copytree

    from ml_delivery.workflow_restore import authorize_restore, checkpoint

    work = Path("unused").absolute()
    assert session.status(request_id="watch").state == "succeeded"
    key, digest = checkpoint(work)
    backup = work.rename(tmp_path / "backup")
    copytree(backup, work)
    grant = tmp_path / "grant"
    authorize_restore(work, expected_key=key, expected_digest=digest, authority=grant)
    monkeypatch.setenv("ML_WORKFLOW_RESTORE_AUTHORITY", str(grant))
    assert session.verify(run_id=pointer).state == "succeeded"
    assert checkpoint(work) == (key, digest)

    ledger = Path("unused/workflow-data/monitor.sqlite")
    ledger.rename(ledger.with_suffix(".lost"))
    assert session.status(request_id="watch").state == "output_failed"
    with pytest.raises(ValueError):
        session.verify(run_id=pointer)
    assert not ledger.exists()
