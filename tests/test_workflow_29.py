"""Reopen a real renewal execution. Neither replay nor verification may repair it."""

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from ml_delivery.intake_example import init_decision


def test_baserun(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Require durable model, decisions, separate presentation and fresh receipt evidence."""
    from ml_delivery import BaseRun, Workflow

    project = tmp_path / "renewal"
    init_decision(project, rows=1500)
    monkeypatch.chdir(project)
    work = tmp_path / "private"
    draft = Workflow.draft(template="renewal", workspace=str(work))
    assert not work.exists()
    done = draft.run(request_id="one").require_success()
    run = done.require_run_id()
    assert done.analysis_id and done.artifact_id and done.report_id and done.decision
    assert done.decision["verdict"] in {"eligible_for_review", "retain_baseline", "blocked"}
    assert done.details["split_counts"] == {
        "train": 900,
        "validation": 300,
        "audit": 300,
        "purged": 0,
    }
    session = Workflow.open(workspace=str(work))
    with patch.object(BaseRun, "execute", side_effect=AssertionError("duplicate fit")):
        assert draft.run(request_id="one").require_success().run_id == run
        with pytest.raises(ValueError):
            draft.edit(field="model.parameters.max_iter", value=400).run(request_id="one")
        assert session.status(request_id="one").require_success().attempt_id == done.attempt_id
    (project / "example.csv").unlink()
    assert session.verify(run_id=run).require_success().analysis_id == done.analysis_id
    assert session.report(run_id=run, request_id="view").analysis_id == done.analysis_id
    assert session.status(request_id="view").report_id == done.report_id
    session.report(run_id=run, request_id="one")
    with pytest.raises(ValueError, match="ambiguous"):
        session.status(request_id="one")
    output = subprocess.check_output(
        [
            str(Path(sys.executable).with_name("ml-delivery")),
            "--workspace",
            str(work),
            "workflow",
            "--json",
            "inspect",
            "--run-id",
            run,
        ]
    )
    assert json.loads(output)["decision"] == done.decision
    assert session.inspect(run_id=run).report().markdown
    paths = [work / relative for relative in done.details["locators"]]
    (markdown,) = [path for path in paths if path.suffix == ".md"]
    markdown.write_bytes(b"older plausible result")
    with pytest.raises(ValueError):
        done.require_success()
    with pytest.raises(ValueError):
        done.report()
    assert session.status(run_id=run).state == "output_failed"
    with pytest.raises(ValueError):
        session.status(run_id=run).require_valid()
    assert markdown.read_bytes() == b"older plausible result"


def test_invalid_source_before_execution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject bad inputs without reserving a job or producing any outputs."""
    from ml_delivery import Workflow

    monkeypatch.chdir(tmp_path)
    Path("example.csv").write_text("bad\ninput\n")
    w = Workflow.draft(template="renewal", workspace="private")
    with pytest.raises(ValueError):
        w.run(request_id="bad")
    assert not Path("private").exists()
