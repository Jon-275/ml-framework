"""A disjoint calibration tail fixes the probability map before validation."""

import json
from pathlib import Path

import pytest
from ml_contracts.workflow import Calibration, WorkflowSpec
from ml_delivery import intake

DRAFT = Path(__file__).parent / "fixtures/workflow/renewal.json"


def test_c10(tmp_path: Path) -> None:
    """Compare the same 300 held-out scores against the raw estimator and the prior."""
    from ml_delivery.model_io import _check_panel
    from ml_delivery.workflow_model import fit_bundle, predict_panel
    from ml_framework.calibration import fit_map
    from ml_framework.promotion_evidence import assemble_analysis

    draft = json.loads(DRAFT.read_bytes())
    draft["calibration"] = dict(
        mode="isotonic-clip-v1", partition="development_tail", rows=200, minimum_per_class=20
    )
    draft["evaluation"].update(
        primary="brier", direction="minimize", policy="probability", secondary=["roc_auc"]
    )
    spec = WorkflowSpec.model_validate_json(json.dumps(draft))
    folder = tmp_path / "fixture"
    intake.init_decision(folder, rows=1500)
    source = (folder / "example.csv").read_bytes()
    bundle = fit_bundle(spec, source)
    panel = predict_panel(spec, source, bundle)
    assert panel == predict_panel(spec, source, bundle)
    saved = json.loads(panel)
    assert saved["counts"] == {
        "train": 700,
        "calibration": 200,
        "validation": 300,
        "audit": 300,
        "purged": 0,
    }
    _check_panel(panel, saved["counts"])
    valid = [row for row in saved["rows"] if row["partition"] == "validation"]
    assert len(valid) == 300 and any(r["candidate"] != r["raw"] for r in valid)
    assert all(r["label"] is None for r in saved["rows"] if r["partition"] != "validation")
    record = assemble_analysis(
        run_id="mapped",
        spec=spec,
        config_id=spec.digest(),
        source_digest="1" * 64,
        runtime_digest="2" * 64,
        model_digest="3" * 64,
        panel=panel,
        elapsed_seconds=1.0,
    )
    assert record.modules.C10.status == "available"
    assert "700" in record.data.design and "200" in record.data.design
    metric = record.metrics[0]
    assert metric.id == "brier" and metric.uncertainty.usable == 1000
    expected = sum((r["label"] - r["candidate"]) ** 2 for r in valid) / 300
    prior = sum((r["label"] - r["baseline"]) ** 2 for r in valid) / 300
    assert metric.candidate == pytest.approx(expected)
    assert metric.gain == pytest.approx(prior - expected)
    assert "log loss" in " ".join(record.diagnostics).lower()
    for r in valid:
        r["label"] = 1
    one_class = assemble_analysis(
        run_id="single",
        spec=spec,
        config_id=spec.digest(),
        source_digest="1" * 64,
        runtime_digest="2" * 64,
        model_digest="3" * 64,
        panel=json.dumps(saved).encode(),
        elapsed_seconds=1.0,
    )
    assert one_class.metrics[0].candidate is not None
    assert one_class.metrics[0].uncertainty.lower is None
    assert one_class.decision.verdict == "blocked"
    valid[0]["candidate"] = 0.031
    with pytest.raises(ValueError):
        _check_panel(json.dumps(saved).encode(), saved["counts"])
    plan = Calibration(
        mode="isotonic-clip-v1", partition="development_tail", rows=4, minimum_per_class=1
    )
    scores = {"a": 0.1, "b": 0.2, "c": 0.3, "d": 0.4}
    truth = {"a": 0, "b": 0, "c": 1, "d": 1}
    curve = fit_map(scores, truth, training={"z"}, plan=plan)
    assert curve.apply((0.0, 0.5)) == (0.0, 1.0)
    assert curve.clipped((0.0, 0.1, 0.2, 0.5)) == 2
    for invalid, train in ((truth, {"b"}), (dict.fromkeys(truth, 1), {"z"})):
        with pytest.raises(ValueError, match="CALIBRATION_INVALID"):
            fit_map(scores, invalid, training=train, plan=plan)


def test_calibrated_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Report Brier loss on the untouched validation population after durable reload."""
    from ml_delivery import Workflow

    folder = tmp_path / "project"
    intake.init_decision(folder, rows=1500)
    monkeypatch.chdir(folder)
    draft = json.loads(DRAFT.read_bytes())
    draft["calibration"] = dict(
        mode="isotonic-clip-v1", partition="development_tail", rows=200, minimum_per_class=20
    )
    draft["evaluation"].update(
        primary="brier", direction="minimize", policy="probability", secondary=["roc_auc"]
    )
    done = Workflow.from_draft(draft, workspace="work").run(request_id="cal").require_success()
    assert done.decision and "Brier" in done.decision["criteria"]
    assert "700" in done.report().markdown and "200" in done.report().markdown
