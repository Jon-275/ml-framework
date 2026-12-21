"""Compare supplied business estimates without granting training or evaluation rights."""

import json
from pathlib import Path

import pytest
from ml_contracts.workflow import WorkflowSpec

CASE = Path(__file__).parent / "fixtures/workflow/expenses.json"


def data() -> bytes:
    """Create one fully mature pair for each of six independent businesses."""
    return (
        "Key,Business,Date,Actual,Candidate,Prior,Known,Mature\n"
        + "".join(
            f"jan{i},unit{i},2025-01-01T00:00:00Z,{100 + i},{102 + i},{105 + i},"
            "2025-01-01T00:00:00Z,2025-02-10T00:00:00Z\n"
            for i in range(6)
        )
    ).encode()


def test_compare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject stale pairs and keep a favorable result blocked on six unique units."""
    from ml_delivery import Workflow
    from ml_delivery.workflow_compare import supplied
    from ml_framework.assessment import compare_panel

    spec = WorkflowSpec.model_validate_json(CASE.read_bytes())
    plan, pairs = supplied(spec, data())
    result = compare_panel(plan, pairs)
    assert result.units == 6 and result.gain == result.lower_95 == 3
    with pytest.raises(ValueError):
        compare_panel(plan, (*pairs[:-1], pairs[0]))
    with pytest.raises(ValueError):
        supplied(spec, data().replace(b"jan1", b"jan0"))
    with pytest.raises(ValueError):
        supplied(spec, data().replace(b"2025-02-10", b"2025-02-11"))
    amended = spec.model_dump(mode="json")
    amended["data"]["expected_rows"] = 12
    expanded = data() + b"\n".join(data().splitlines()[1:]).replace(b"jan", b"dec").replace(
        b"2025-01-01", b"2025-01-02"
    )
    again = compare_panel(
        *supplied(WorkflowSpec.model_validate_json(json.dumps(amended)), expanded)
    )
    assert again.units == 6 and again.rows == 12
    monkeypatch.chdir(tmp_path)
    Path("expenses.csv").write_bytes(data())
    Path("expenses.json").write_bytes(CASE.read_bytes())
    result_view = (
        Workflow.load("expenses.json", workspace="work").run(request_id="cost").require_success()
    )
    assert result_view.decision and result_view.decision["verdict"] == "blocked"
    assert result_view.artifact_id is None
    paths = [Path("work") / p for p in result_view.details["locators"]]
    (report,) = [p for p in paths if p.suffix == ".json" and p.name != "manifest.json"]
    metric = json.loads(report.read_bytes())["analysis"]["metrics"][0]
    assert metric["gain"] == metric["uncertainty"]["lower"] == 3


def test_saved_pair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reconcile two frozen predictions with no CSV or live estimator dependency."""
    from ml_delivery import Workflow
    from ml_delivery.intake_example import init_decision

    init_decision(tmp_path / "renewal", rows=1500)
    monkeypatch.chdir(tmp_path / "renewal")
    design = Workflow.draft(template="renewal", workspace="work")
    left = design.run(request_id="left").require_run_id()
    right = (
        design.edit(field="model.parameters.max_iter", value=400)
        .run(request_id="right")
        .require_run_id()
    )
    Path("example.csv").unlink()
    session = Workflow.open(workspace="work")
    result = session.compare(run_id=left, against=right, request_id="match").require_success()
    assert result.decision and result.decision["verdict"] == "retain_baseline"
    assert result.artifact_id is None and result.run_id not in (left, right)
    assert session.compare(run_id=left, against=right, request_id="match").run_id == result.run_id
    with pytest.raises(ValueError):
        session.compare(run_id=right, against=left, request_id="match")
    with pytest.raises(ValueError):
        session.compare(run_id=left, against=left, request_id="same")
