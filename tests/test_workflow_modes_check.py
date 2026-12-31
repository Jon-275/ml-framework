"""Review supported inputs without accepting execution or combining calibration rows."""

import json
from pathlib import Path

import pytest
from ml_delivery import Workflow
from ml_delivery.intake_example import init_decision
from ml_delivery.workflow import InspectionUnavailable
from tests.test_workflow_31 import DRAFT
from tests.test_workflow_40 import observations, profile
from tests.test_workflow_41 import sites
from tests.test_workflow_42 import source
from tests.test_workflow_supplied import panel


@pytest.mark.parametrize("name", ["clustering", "regression", "forecast", "pair"])
@pytest.mark.parametrize("scheduled", [False, True])
def test_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, scheduled: bool
) -> None:
    """Source validation cannot write a workspace or require an estimator for pairs."""
    monkeypatch.chdir(tmp_path)
    if name == "pair":
        doc, raw = panel("forecasting")
    else:
        doc = profile(name).model_dump(mode="json")
        raw = {"clustering": sites, "regression": observations, "forecast": source}[name]()
    if scheduled:
        doc["execution"]["schedule"] = dict(
            timezone="UTC",
            local_time="06:00",
            frequency="daily",
            input_cutoff="scheduled_instant",
            missed="skip_recorded",
        )
    workflow = Workflow.from_draft(doc, workspace="work")
    if scheduled:
        with pytest.raises(ValueError, match="UNSUPPORTED_OPERATION"):
            workflow.submit(request_id="unscheduled")
        if name == "pair":
            assert "INSPECTION_UNAVAILABLE" in workflow.preview().limitations
            with pytest.raises(InspectionUnavailable, match="schedule"):
                workflow.check_data()
            assert not Path("work").exists()
            return
    path = Path(doc["data"]["source"])
    path.write_bytes(raw)
    assert "INSPECTION_UNAVAILABLE" not in workflow.preview().limitations
    checked = workflow.check_data().require_valid()
    assert checked.config_id == workflow.preview().config_id
    assert sum(checked.details["split_counts"].values()) == doc["data"]["expected_rows"]
    path.write_bytes(raw + b"bad\n")
    assert not workflow.check_data().data_valid
    assert not Path("work").exists()


@pytest.mark.parametrize("gap", [0, 48])
def test_disjoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gap: int) -> None:
    """The same row cannot be reported as both fit and map evidence."""
    root = tmp_path / "project"
    init_decision(root, rows=1500)
    monkeypatch.chdir(root)
    doc = json.loads(DRAFT.read_bytes())
    doc["split"]["gap_hours"] = gap
    doc["calibration"] = dict(
        mode="isotonic-clip-v1", partition="development_tail", rows=200, minimum_per_class=20
    )
    doc["evaluation"].update(
        primary="brier", direction="minimize", policy="probability", secondary=["roc_auc"]
    )
    flow = Workflow.from_draft(doc, workspace="work")
    left = flow.run(request_id="first").require_success()
    assert left.details["split_counts"] == flow.check_data().details["split_counts"]
    right = (
        flow.edit(field="model.parameters.max_iter", value=400)
        .run(request_id="second")
        .require_success()
    )
    session = Workflow.open(workspace="work")
    with pytest.raises(ValueError, match="incompatible"):
        session.compare(
            run_id=left.require_run_id(), against=right.require_run_id(), request_id="declined"
        )
    with pytest.raises(LookupError):
        session.status(request_id="declined")
