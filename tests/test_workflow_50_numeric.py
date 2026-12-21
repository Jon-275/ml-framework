"""Numeric drift uses the approved historical panel and saved future scores."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
from ml_contracts.workflow import WorkflowSpec
from ml_delivery import Workflow
from ml_framework.monitoring import Signals, WindowPoint, compare_windows
from tests.test_workflow_40 import observations, profile
from tests.test_workflow_41 import sites
from tests.test_workflow_44_score import future, future_source
from tests.test_workflow_50 import _plan


@pytest.mark.parametrize("task", ["regression", "clustering"])
def test_numeric_monitor(task: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fit and score through Workflow, then inspect exact key and maturity accounting."""
    from ml_delivery.workflow_execution import _inventory, current
    from ml_delivery.workflow_monitor import inspect_window

    monkeypatch.chdir(tmp_path)
    spec = profile(task)
    Path(spec.data.source).write_bytes(observations() if task == "regression" else sites())
    root = tmp_path / "private"

    def run(design: WorkflowSpec, name: str) -> str:
        draft = Workflow.from_draft(design.model_dump(mode="json"), workspace=str(root))
        return draft.run(request_id=name).require_success().require_run_id()

    fitted = run(spec, "fit")
    batch = future(spec, fitted).model_dump(mode="json")
    batch["data"].update(source="new.csv", cutoff="1994-04-01T00:00:00Z")
    Path("new.csv").write_bytes(future_source())
    scored = run(WorkflowSpec.model_validate_json(json.dumps(batch)), "score")
    plan = _plan(0).model_dump(mode="json")
    plan.update(
        reference_run=fitted,
        score_run=scored,
        reference_start="1990-01-01T00:00:00Z",
        reference_end="1990-03-01T00:00:00Z",
        observe_start="1994-04-01T00:00:00Z",
        observe_end="1994-04-01T12:00:00Z",
        as_of="1994-04-01T12:00:00Z",
        score_edges=[-10.0, 10.0, 100.0],
    )
    batch.update(mode="monitor", monitoring=plan)
    monitor = WorkflowSpec.model_validate_json(json.dumps(batch))
    unavailable = monitor.model_copy(
        update={
            "data": monitor.data.model_copy(update={"cutoff": datetime(1995, 1, 1, tzinfo=UTC)})
        }
    )
    with pytest.raises(ValueError):
        inspect_window(unavailable, future_source())
    with (
        patch("ml_delivery.workflow_tabular.execute", side_effect=AssertionError("refit")),
        patch("ml_delivery.workflow_tabular.apply_numeric", side_effect=AssertionError("rescore")),
    ):
        run_id = run(monitor, "watch")
        assert run_id == run(monitor, "watch")
        verified = Workflow.open(workspace=str(root)).verify(run_id=run_id).require_success()
    assert verified.decision and verified.decision["verdict"] == "unavailable"
    assert "future0" not in str(verified.to_dict())
    io, out = _inventory(root, current(root, run_id=run_id))
    result = Signals.model_validate_json(io.read("predictions.json", out.predictions))
    assert result.task == task and result.rows == result.units == 30
    assert result.loss is None and result.missing == 0
    assert result.immature == (30 if task == "regression" else 0)
    assert result.input_shift > 0
    if task == "regression":
        plan["as_of"] = "1994-04-02T00:00:00Z"
        from ml_delivery.workflow_execution import _observe
        from ml_delivery.workflow_monitor import reconcile_window

        revised = WorkflowSpec.model_validate_json(json.dumps(batch))
        late_raw = _observe(root, revised, future_source(), spec, result.model_digest)
        late = Signals.model_validate_json(late_raw)
        assert (
            reconcile_window(root / "workflow-data", late_raw, expected_generation=1).generation
            == 2
        )
        with pytest.raises(ValueError):
            _observe(root, revised, future_source(), spec, "b" * 64)
        assert late.missing == 30 and late.immature == 0 and late.loss is None


def test_regression_maturity() -> None:
    """Performance remains withheld through the actual delivery timestamp."""
    policy = _plan(0)
    start = policy.observe_start
    available = start + timedelta(hours=26)

    def rows(at: datetime) -> tuple[WindowPoint, ...]:
        return tuple(
            WindowPoint(
                key=f"k{i}",
                unit=f"s{i}",
                at=at,
                feature=1.0,
                prediction=-7.0,
                mature=at + timedelta(days=1),
                actual=-4.0,
                available=at + timedelta(hours=26),
            )
            for i in range(10)
        )

    for when, expected in ((policy.observe_end, None), (available, 3.0)):
        signals = compare_windows(
            rows(policy.reference_start),
            rows(start),
            policy.model_copy(update={"as_of": when}),
            task="regression",
            population="sites",
            model_digest="e" * 64,
        )
        assert signals.loss == expected


def test_numeric_bins() -> None:
    """Nonfinite thresholds and duplicates remain invalid on every scale."""
    plan = _plan(0).model_dump()
    for values in ((-1.0, -1.0), (8.0, 1.0), (1.0, float("inf"))):
        with pytest.raises(ValueError):
            type(_plan(0)).model_validate(plan | {"score_edges": values})
