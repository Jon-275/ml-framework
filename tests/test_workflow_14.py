"""One passive design across Python and the CLI."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

DRAFT = Path(__file__).parent / "fixtures/workflow/renewal.json"


def test_python(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Edit, compare and save the exact design without accessing the declared CSV."""
    from ml_delivery import Workflow

    monkeypatch.chdir(tmp_path)
    initial = Workflow.draft(template="renewal", workspace="work")
    loaded = Workflow.from_draft(json.loads(DRAFT.read_bytes()), workspace="work")
    assert loaded.validate().require_config_id() == initial.preview().require_config_id()
    assert initial.validate().require_valid().data_valid is None
    assert not list(tmp_path.iterdir())
    initial.export("prior.yaml", request_id="save")
    changed = initial.edit(field="model.parameters.max_iter", value=400)
    assert initial.preview().require_config_id() != changed.preview().require_config_id()
    assert changed.preview(against="prior.yaml").details["changes"] == [
        {"path": "model.parameters.max_iter", "old": 300, "new": 400, "impact": "training"}
    ]
    receipt = changed.export("model.yaml", request_id="edit")
    assert receipt == changed.export("model.yaml", request_id="edit")
    wf = Workflow.load("model.yaml", workspace="work")
    assert wf.preview().require_config_id() == changed.preview().require_config_id()
    assert wf.preview().details["parameters"]["max_iter"] == 400
    with pytest.raises(ValueError):
        wf.check_data()
    with pytest.raises(ValueError):
        wf.edit(field="model.parameters.max_iter", value=False)
    with pytest.raises(ValueError):
        wf.preview(against="../prior.yaml")
    assert not Path("work").exists()


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Use an independent invocation, including private errors and human text."""
    from ml_delivery.cli import main

    args = ["--workspace", str(tmp_path / "absent"), "workflow"]
    file = tmp_path / "model.yaml"
    assert (
        main(
            [
                *args,
                "--json",
                "draft",
                "--template",
                "renewal",
                "--output",
                str(file),
                "--request-id",
                "d1",
            ]
        )
        == 0
    )
    saved = json.loads(capsys.readouterr().out)
    assert saved["schema"] == "workflow/response-1" and saved["operation"] == "draft"
    assert main([*args, "--json", "preview", str(file)]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["config_id"] == saved["config_id"] and receipt["data_valid"] is None
    assert receipt["details"]["effective"]["purpose"]["horizon_hours"] == 24
    assert main([*args, "validate", str(file)]) == 0
    assert "succeeded" in capsys.readouterr().out
    assert main([*args, "--json", "check-data", str(file)]) == 2
    assert json.loads(capsys.readouterr().err)["kind"] == "error"
    file.write_text("PRIVATE: secret")
    assert main([*args, "--json", "validate", str(file)]) == 2
    err = capsys.readouterr()
    assert not err.out and "PRIVATE" not in err.err
    assert not (tmp_path / "absent").exists()


def test_check(tmp_path: Path) -> None:
    """Reconcile the inspection through the public service, never persisting a run."""
    from ml_delivery import Workflow
    from ml_delivery.intake_example import init_decision

    folder = tmp_path / "case"
    init_decision(folder, rows=1500)
    wf = Workflow.draft(template="renewal", workspace="absent")
    wf.export(str(folder / "model.yaml"), request_id="once")
    workspace = tmp_path / "unused"
    loaded = Workflow.load(str(folder / "model.yaml"), workspace=str(workspace))
    valid = loaded.check_data().require_valid()
    assert valid.data_valid and valid.details["total"] == 1500
    assert valid.details["split_counts"]["train"] == 900
    assert not workspace.exists()
    (folder / "example.csv").write_bytes((folder / "errors.csv").read_bytes())
    blocked = loaded.check_data()
    assert blocked.data_valid is False
    with pytest.raises(ValueError):
        blocked.require_valid()
    assert not workspace.exists()


def test_passive_preview(tmp_path: Path) -> None:
    """No provider import, file access outside the design or provider initialization."""
    program = """
import sys
class Deny:
    def find_spec(self,name,*args):
        if name.split('.')[0] in ('sklearn','statsforecast','xgboost','optuna'):
            raise AssertionError(name)
sys.meta_path.insert(0,Deny())
from ml_delivery import Workflow
Workflow.draft(template='renewal',workspace='absent').preview().require_valid()
"""
    subprocess.run([sys.executable, "-I", "-c", program], cwd=tmp_path, check=True)
    assert not list(tmp_path.iterdir())


def test_missing_provider_stops_before_data(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unavailable version is an actionable dependency failure, even on validate."""
    from ml_delivery.cli import main

    doc = json.loads(DRAFT.read_bytes())
    doc["model"]["implementation"] = "0.0.1"
    path = tmp_path / "wrong.json"
    path.write_text(json.dumps(doc))
    for verb in ("validate", "preview", "check-data"):
        assert main(["--workspace", "absent", "workflow", "--json", verb, str(path)]) == 2
        result = capsys.readouterr()
        assert not result.out
        assert json.loads(result.err)["code"] == "PROVIDER_UNAVAILABLE"


def test_nonrenewal_check_never_opens_data(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only a supported inspector can request source bytes."""
    from ml_delivery import Workflow
    from ml_delivery.model_io import DraftPorts

    doc = json.loads(DRAFT.read_bytes())
    doc.update(
        mode="score",
        model={"task": "classification", "artifact_run": "fit"},
        split={"strategy": "batch"},
        evaluation={"primary": None, "baseline": None},
    )
    doc["data"].update(positive=None, target=None, mature_at=None)
    doc["data"]["fields"].pop()
    workflow = Workflow.from_draft(doc, workspace="absent")

    def denied(*args: object) -> bytes:
        """Fail before a source read can occur."""
        raise AssertionError("data access")

    monkeypatch.setattr(DraftPorts, "read", denied)
    with pytest.raises(ValueError, match="inspection"):
        workflow.check_data()
    assert "INSPECTION_UNAVAILABLE" in workflow.preview().limitations


def test_cli_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A missing file, invalid settings and a conflict require different remedies."""
    from ml_delivery.cli import main

    args = ["--workspace", str(tmp_path / "absent"), "workflow"]
    src = tmp_path / "PRIVATE.yaml"
    for expected in ("WORKFLOW_ACCESS", "WORKFLOW_INVALID"):
        assert main([*args, "--json", "validate", str(src)]) == 2
        error = capsys.readouterr().err
        assert "PRIVATE" not in error and json.loads(error)["code"] == expected
        src.write_text("bad: PRIVATE")
    cmd = [*args, "draft", "--template", "renewal", "--request-id", "d1", "--output"]
    assert main([*cmd, str(src)]) == 2
    err = json.loads(capsys.readouterr().err)
    assert err["request_id"] == "d1" and err["code"] == "DRAFT_CONFLICT"
    assert main([*cmd, str(tmp_path / "new.yaml")]) == 0
    assert "Request d1" in capsys.readouterr().out
