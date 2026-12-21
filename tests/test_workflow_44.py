"""Check end-to-end mode transitions with real persisted family-specific state."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from ml_delivery import Workflow
from tests.test_workflow_42 import design, source


def future_grid() -> bytes:
    """Declare all targets for the last fitted backtest origin without demand."""
    dates = [datetime(2025, 1, 29, tzinfo=UTC) + timedelta(hours=i) for i in range(168)]
    return (
        "Site,Date\n"
        + "".join(f"meter{j},{dt:%Y-%m-%dT%H:%M:%SZ}\n" for j in range(3) for dt in dates)
    ).encode()


def test_families(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A frozen historical forecast cannot silently move forward or retrain."""
    from ml_delivery.workflow_forecast import inspect_batch

    monkeypatch.chdir(tmp_path)
    spec = design()
    Path(spec.data.source).write_bytes(source())
    fit = (
        Workflow.from_draft(spec.model_dump(mode="json"), workspace="work")
        .run(request_id="meters")
        .require_success()
    )
    doc = spec.model_dump(mode="json")
    doc["data"].update(
        source="targets.csv",
        target=None,
        mature_at=None,
        fields=doc["data"]["fields"][:2],
        expected_rows=504,
        cutoff="2025-01-28T23:00:00Z",
    )
    doc.update(
        mode="score",
        split={"strategy": "batch"},
        model=dict(task="forecasting", artifact_run=fit.require_run_id()),
        evaluation=dict(primary=None, baseline=None),
    )
    w = Workflow.from_draft(doc, workspace="work")
    targets = future_grid()
    Path("targets.csv").write_bytes(targets)
    with pytest.raises(ValueError):
        inspect_batch(w._design.spec(), targets.replace(b"meter1", b"meter0"))
    run = w.run(request_id="last").require_success()
    assert run.details["split_counts"]["score"] == 504
    assert run.decision and run.decision["verdict"] == "unavailable"
    session = Workflow.open(workspace="work")
    assert session.verify(run_id=run.require_run_id()).artifact_id == fit.artifact_id
    assert (
        session.report(run_id=fit.require_run_id(), request_id="repeat").analysis_id
        == fit.analysis_id
    )


@pytest.mark.parametrize("name", ["clustering", "regression"])
def test_numeric_modes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Require the same artifact and full coverage across both numeric profiles."""
    from tests.test_workflow_40 import observations, profile
    from tests.test_workflow_41 import sites
    from tests.test_workflow_44_score import future, future_source

    monkeypatch.chdir(tmp_path)
    spec = profile(name)
    Path(spec.data.source).write_bytes(observations() if name == "regression" else sites())
    fit = (
        Workflow.from_draft(spec.model_dump(mode="json"), workspace="work")
        .run(request_id="fit")
        .require_success()
    )
    batch = future(spec, fit.require_run_id())
    Path(spec.data.source).write_bytes(future_source())
    scored = (
        Workflow.from_draft(batch.model_dump(mode="json"), workspace="work")
        .run(request_id="batch")
        .require_success()
    )
    assert scored.details["split_counts"]["score"] == 30 and scored.artifact_id == fit.artifact_id
    session = Workflow.open(workspace="work")
    assert session.verify(run_id=scored.require_run_id()).analysis_id == scored.analysis_id
    assert (
        session.report(run_id=fit.require_run_id(), request_id="again").analysis_id
        == fit.analysis_id
    )
