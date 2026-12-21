"""Exercise the four private bundle layouts through a restricted test broker."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from ml_delivery import Workflow
from ml_delivery import skill_distribution as dist
from ml_delivery.agent_adapter import dispatch
from ml_delivery.intake_example import init_decision
from ml_delivery.workflow_spec import resolve
from tests.test_workflow_15 import snapshot
from tests.test_workflow_16 import DRAFT, Recorder


def call(
    root: Path, skill: str, operation: str, **fields: object
) -> tuple[dict[str, Any], Recorder]:
    """The fixture owner grants only one request, plus the named source for fitting."""
    raw = json.dumps(dict(skill=skill, operation=operation, **fields)).encode()
    broker = Recorder(root, raw)
    if operation in ("run", "submit"):
        broker.approve_source("example.csv")
        config = resolve((root / "model.yaml").read_bytes(), kind="yaml")
        broker.grant = replace(broker.grant, config_id=config.config_id)
    return dispatch(raw, broker=broker), broker


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Prepare a synthetic project without changing any real client configuration."""
    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / "project"
    init_decision(root, rows=1500)
    (root / "model.yaml").write_bytes(DRAFT.read_bytes())
    return root


@pytest.mark.parametrize("host", ["codex", "claude", "app", "agy"])
def test_s03(project: Path, host: str) -> None:
    """Rehearse upgrade, queue, conflict, completion, presentation and integrity failure."""
    before = dist.plan(project, [host], version="0.2.0")
    dist.apply(project, before["plan_id"])
    prior = snapshot(project)
    current = dist.plan(project, [host], version="0.3.0")
    dist.apply(project, current["plan_id"])
    assert dist.verify(project)["qualified"] is False
    for name in ("ml-run", "ml-report", "ml-verify"):
        folder = project / dist.HOSTS[host] / name
        text = (folder / "SKILL.md").read_text()
        assert "references/contract.md" in text and "restricted" in text
        assert (folder / "references/contract.md").is_file()
        denied, broker = call(project, name, "unrelated")
        assert denied["code"] == "UNSUPPORTED_OPERATION" and not broker.calls
    dist.apply(project, dist.plan(project, [host], version="0.2.0")["plan_id"])
    assert snapshot(project) == prior
    dist.apply(project, current["plan_id"])
    queued, broker = call(project, "ml-run", "submit", path="model.yaml", request_id="b1")
    assert queued["state"] == "queued" and queued["decision"] is None
    assert broker.calls[0][-4:] == ("submit", "model.yaml", "--request-id", "b1")
    job = queued["job_id"]
    assert call(project, "ml-run", "submit", path="model.yaml", request_id="b1")[0] == queued
    waiting, _ = call(project, "ml-run", "wait", job_id=job, timeout=0)
    assert waiting["timed_out"] and waiting["decision"] is None
    changed = json.loads(DRAFT.read_bytes())
    changed["model"]["parameters"]["max_iter"] = 400
    (project / "model.yaml").write_text(json.dumps(changed))
    conflict, _ = call(project, "ml-run", "submit", path="model.yaml", request_id="b1")
    assert conflict["code"] == "CONFLICT" and conflict["request_id"] == "b1"
    status, _ = call(project, "ml-run", "status", request_id="b1")
    assert status["job_id"] == job and status["state"] == "queued"
    session = Workflow.open(workspace=str(project / "unused"))
    finished = session.worker(once=True, broker=broker).require_success()
    assert finished.job_id == job and finished.decision
    run = finished.require_run_id()
    before = snapshot(project)
    for skill, op in (("ml-verify", "verify"), ("ml-report", "inspect")):
        view, _ = call(project, skill, op, run_id=run)
        assert view["evidence_status"] == "verified" and view["report_id"] == finished.report_id
        assert view["decision"]["verdict"] == finished.decision["verdict"]
        assert "snapshot" not in view["details"] and "question" not in view["decision"]
    assert before == snapshot(project)
    report, _ = call(project, "ml-report", "report", run_id=run, request_id="p1")
    assert (
        report["report_id"] == finished.report_id and report["analysis_id"] == finished.analysis_id
    )
    assert report["request_id"] == "p1" and len(report["details"]["locators"]) == 2
    after = snapshot(project)
    assert all(after[name] == content for name, content in before.items())
    manifest = next((project / "unused").rglob("manifest.json"))
    manifest.write_bytes(b"PRIVATE")
    broken = snapshot(project)
    damaged, _ = call(project, "ml-verify", "verify", run_id=run)
    assert damaged["code"] == "EVIDENCE_UNAVAILABLE" and "PRIVATE" not in str(damaged)
    assert snapshot(project) == broken


@pytest.mark.parametrize(
    ("op", "fields"),
    [
        ("worker", {}),
        ("schedule", {}),
        ("wait", {"job_id": "j1", "timeout": True}),
        ("cancel", {"job_id": "../../other", "request_id": "b1"}),
        ("retry", {"run_id": "R", "request_id": "b1", "force": True}),
        ("status", {"job_id": "a", "run_id": "b"}),
        ("status", {"job_id": "--help"}),
        ("submit", {"path": "model.yaml", "request_id": "b1"}),
    ],
)
def test_no_permission(project: Path, op: str, fields: dict[str, Any]) -> None:
    """No worker, unsupported control, extra arguments or unapproved source."""
    raw = json.dumps(dict(skill="ml-run", operation=op, **fields)).encode()
    broker = Recorder(project, raw)
    assert dispatch(raw, broker=broker)["kind"] == "error"
    assert not broker.calls and not (project / "unused").exists()


def test_identity_and_cancellation(project: Path) -> None:
    """Do not interpret mismatched or internally contradictory responses as evidence."""
    queued, _ = call(project, "ml-run", "submit", path="model.yaml", request_id="b1")
    job = queued["job_id"]
    raw = json.dumps(dict(skill="ml-run", operation="status", job_id=job)).encode()
    broker = Recorder(project, raw)
    receipt = Workflow.open(workspace=str(project / "unused")).status(job_id=job).to_dict()
    broker.reply = json.dumps(receipt).encode()
    assert dispatch(raw, broker=broker)["state"] == "queued"
    for patch in (
        {"job_id": "j-other"},
        {"state": "succeeded"},
        {"timed_out": True},
        {"decision": {"summary": "PRIVATE"}},
        {"details": {"path": "/PRIVATE"}},
    ):
        broker.reply = json.dumps(receipt | patch).encode()
        assert dispatch(raw, broker=broker)["code"] == "INVALID_RESPONSE"
    cancelled, _ = call(project, "ml-run", "cancel", job_id=job, request_id="cancel1")
    assert cancelled["state"] == "cancelled" and cancelled["job_id"] == job


def test_foreground(project: Path) -> None:
    """Read only approved paths and decision fields after a local fit."""
    result, _ = call(project, "ml-run", "run", path="model.yaml", request_id="local1")
    assert result["state"] == "succeeded" and result["evidence_status"] == "verified"
    run = result["run_id"]
    raw = json.dumps(dict(skill="ml-verify", operation="verify", run_id=run)).encode()
    broker = Recorder(project, raw)
    status = Workflow.open(workspace=str(project / "unused")).verify(run_id=run).to_dict()
    broker.reply = json.dumps(status).encode()
    assert dispatch(raw, broker=broker)["report_id"] == result["report_id"]
    for key, value in (
        ("checks", ["analysis"]),
        ("locators", ["../PRIVATE"]),
        ("manifest_digest", ""),
    ):
        broker.reply = json.dumps(status | {"details": status["details"] | {key: value}}).encode()
        assert dispatch(raw, broker=broker)["code"] == "INVALID_RESPONSE"
    damaged = next((project / "unused").rglob("*-analysis.json"))
    damaged.write_bytes(b"PRIVATE")
    before = snapshot(project)
    refused, _ = call(project, "ml-report", "report", run_id=run, request_id="p2")
    assert refused["code"] == "EVIDENCE_UNAVAILABLE" and snapshot(project) == before
