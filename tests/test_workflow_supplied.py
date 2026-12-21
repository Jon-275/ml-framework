"""Exercise all non-regression supplied pairs with no fitting or saved models."""

import csv
import io
import json
from pathlib import Path
from typing import Any

import pytest
from ml_contracts.workflow import WorkflowSpec

CASE = Path(__file__).parent / "fixtures/workflow/expenses.json"


def panel(task: str, extra: bool = True) -> tuple[dict[str, Any], bytes]:
    """Use the same independent membership across three synthetic panels."""
    doc: dict[str, Any] = json.loads(CASE.read_bytes())
    data, rule = doc["data"], doc["evaluation"]
    doc["model"].update(task=task, candidate="method-a", reference="method-b")
    unit = {"classification": "score", "forecasting": "kW", "clustering": "cluster"}[task]
    doc["output"]["unit"] = unit
    doc["purpose"]["horizon_hours"] = 2 if task == "forecasting" else int(task == "classification")
    rule.update(policy="review", minimum_improvement=0.01, min_units=5)
    fields = data["fields"]
    if task == "classification":
        rule.update(primary="brier", min_events=5)
        data.update(positive=1)
    else:
        rule.update(alpha=None, seed=None, bootstrap_resamples=0, uncertainty="descriptive")
        if task == "clustering":
            rule.update(
                primary="silhouette",
                secondary=["adjusted_rand"],
                direction="maximize",
                weight="row",
            )
            data.update(target=None, mature_at=None)
            fields[:] = [f for f in fields if f["role"] != "target"]
        else:
            rule.update(primary="mase", secondary=["mae"], weight="series")
    for field in fields:
        if field["role"] in ("reference", "candidate", "target"):
            field.update(unit=unit)
            if task == "classification" and field["role"] == "target":
                field.update(unit="binary", dtype="integer")
            if task == "clustering":
                field.update(dtype="string")
    for col, measure, dtype in ([("lead", "hours", "integer")] if task == "forecasting" else []) + (
        [("scale", "kW", "float")]
        if extra and task == "forecasting"
        else [("distance", "scaled", "float")]
        if extra and task == "clustering"
        else []
    ):
        fields.append(
            dict(
                source=col,
                column=col,
                role="feature",
                unit=measure,
                dtype=dtype,
                available_at="Known",
                nullable=False,
            )
        )
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(
        [f["source"] for f in fields] + ["Known"] + ([] if task == "clustering" else ["Mature"])
    )
    now = "2025-01-01T00:00:00Z"
    data["expected_rows"] = 12
    for i in range(12):
        row: list[object] = [f"jan{i}", f"unit{i // 2 if task == 'forecasting' else i}", now]
        if task == "classification":
            row.extend([i % 2, 0.9 if i % 2 else 0.1, 0.5])
        elif task == "clustering":
            row.extend(["right" if i % 2 else "left", "X" if i % 2 else "Y"])
            if extra:
                row.append(i % 2 * 10 + i / 100)
        else:
            row.extend([100, 102, 106, i % 2 + 1])
            if extra:
                row.append(2)
        row.append(now)
        if task != "clustering":
            row.append("2025-02-10T00:00:00Z")
        writer.writerow(row)
    return doc, out.getvalue().encode()


@pytest.mark.parametrize("task", ["classification", "clustering", "forecasting"])
def test_supplied(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, task: str) -> None:
    """Round trip through actual acceptance and reread, denying any estimator construction."""
    from ml_delivery import Workflow
    from ml_delivery.workflow_compare import inspect_supplied

    doc, raw = panel(task)
    spec = WorkflowSpec.model_validate_json(json.dumps(doc))
    inspect_supplied(spec, raw)
    with pytest.raises(ValueError):
        inspect_supplied(spec, raw.replace(b"jan2", b"jan0"))
    monkeypatch.chdir(tmp_path)
    Path("expenses.csv").write_bytes(raw)
    Path("case.json").write_text(json.dumps(doc))
    app = Workflow.load("case.json", workspace="work")
    result = app.run(request_id="pair").require_success()
    assert result.artifact_id is None and result.decision
    assert app.run(request_id="pair").require_run_id() == result.run_id
    paths = [Path("work") / p for p in result.details["locators"]]
    (report,) = [p for p in paths if p.suffix == ".json" and p.name != "manifest.json"]
    record = json.loads(report.read_bytes())["analysis"]
    assert record["task"] == task and record["mode"] == "compare"
    primary, *secondary = record["metrics"]
    if task == "classification":
        assert primary["gain"] == pytest.approx(0.24)
        assert primary["support"]["events"] == 6
        assert "method-b" in result.decision["criteria"]
    elif task == "clustering":
        assert primary["gain"] == 0 and secondary[0]["candidate"] == 1
    else:
        assert primary["candidate"] == 1 and primary["baseline"] == 3
        assert secondary[0]["gain"] == 4


@pytest.mark.parametrize("task", ["clustering", "forecasting"])
def test_withhold(task: str) -> None:
    """Missing frozen features and denominators cannot be recovered from validation."""
    from ml_delivery.workflow_compare import PANELS, analysis, inspect_supplied

    doc, raw = panel(task, False)
    spec = WorkflowSpec.model_validate_json(json.dumps(doc))
    _, rows = inspect_supplied(spec, raw)
    record = analysis("pair", spec, raw, PANELS.dump_json(rows), "1" * 64)
    assert record.metrics[0].candidate is None and record.metrics[1].candidate is not None
    assert record.decision.verdict == "blocked"


def test_partial_grid() -> None:
    """A repeated lead cannot stand in for a missing target in one origin."""
    from ml_delivery.workflow_compare import inspect_supplied

    doc, raw = panel("forecasting")
    spec = WorkflowSpec.model_validate_json(json.dumps(doc))
    for changed in (
        raw.replace(b",106,2,2,", b",106,1,2,", 1),
        raw.replace(b",106,2,2,", b",106,2,3,", 1),
        raw.replace(b",106,2,2,", b",106,3,2,", 1),
    ):
        with pytest.raises(ValueError):
            inspect_supplied(spec, changed)


def test_rejects_future_and_invalid_pairs() -> None:
    """Enforce key, scale and clock semantics even with a complete counts control."""
    from ml_delivery.workflow_compare import inspect_supplied

    doc, raw = panel("classification")
    spec = WorkflowSpec.model_validate_json(json.dumps(doc))
    for changed in (raw.replace(b",0.9,", b",1.1,", 1), raw.replace(b",1,0.9,", b",2,0.9,", 1)):
        with pytest.raises(ValueError):
            inspect_supplied(spec, changed)
    doc, raw = panel("clustering")
    spec = WorkflowSpec.model_validate_json(json.dumps(doc))
    late = raw.replace(b"2025-01-01T00:00:00Z\r\n", b"2025-01-01T01:00:00Z\r\n")
    with pytest.raises(ValueError):
        inspect_supplied(spec, late)


def test_missing_denominator_is_unknown() -> None:
    """Absence of training evidence does not establish a zero denominator."""
    from ml_delivery.workflow_compare import PANELS, analysis, inspect_supplied

    doc, raw = panel("forecasting", False)
    spec = WorkflowSpec.model_validate_json(json.dumps(doc))
    _, rows = inspect_supplied(spec, raw)
    record = analysis("pair", spec, raw, PANELS.dump_json(rows), "1" * 64)
    assert record.metrics[0].reason != "Zero scale"


def test_forecast_dependency(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Comparison works without the extra, but fitting still binds its exact version."""
    from importlib.metadata import PackageNotFoundError, version

    from ml_delivery import Workflow, workflow_execution
    from tests.test_workflow_42 import design, source

    def missing(name: str) -> str:
        if name == "statsforecast":
            raise PackageNotFoundError(name)
        return version(name)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(workflow_execution, "version", missing)
    doc, raw = panel("forecasting")
    Path("expenses.csv").write_bytes(raw)
    app = Workflow.from_draft(doc, workspace="work")
    assert app.submit(request_id="provided").require_job_id()
    forecast = design()
    Path(forecast.data.source).write_bytes(source())
    with pytest.raises(PackageNotFoundError):
        Workflow.from_draft(forecast.model_dump(mode="json"), workspace="work").submit(
            request_id="fit"
        )
