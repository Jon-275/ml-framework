"""Reload saved numeric models for future unlabeled observations without fitting."""

import json
from hashlib import sha256

import numpy as np
import pytest
from ml_contracts.workflow import WorkflowSpec
from tests.test_workflow_40 import observations, profile
from tests.test_workflow_41 import sites


def future(fit: WorkflowSpec, run: str = "saved") -> WorkflowSpec:
    """Bind a feature-only batch with availability clocks after the development cutoff."""
    data = fit.model_dump()
    data.update(
        mode="score",
        model=dict(task=fit.model.task, artifact_run=run),
        split={"strategy": "batch"},
        evaluation=dict(primary=None, baseline=None),
    )
    original = data["data"]
    original.update(
        target=None,
        mature_at=None,
        expected_rows=30,
        fields=tuple(f for f in original["fields"] if f["role"] != "target"),
    )
    import datetime

    original["cutoff"] = datetime.datetime(1995, 1, 1, tzinfo=datetime.UTC)
    return WorkflowSpec.model_validate(data)


def future_source() -> bytes:
    """One new measurement per site."""
    d = "1994-04-01T00:00:00Z"
    rows = ["Site,Date,Load,Known", *(f"future{i},{d},{i * 7},{d}" for i in range(30))]
    return ("\n".join(rows) + "\n").encode()


@pytest.mark.parametrize("task", ["regression", "clustering"])
def test_saved(task: str) -> None:
    """Recompute every private prediction from immutable scaled weights or centers."""
    from ml_contracts.scoring import TabularBatch, read_batch
    from ml_delivery.model_io import _check_panel
    from ml_delivery.workflow_score import inspect_batch, score
    from ml_delivery.workflow_tabular import execute
    from ml_framework.promotion_evidence import assemble_analysis

    fit = profile(task)
    spec = future(fit)
    bundle, _, _ = execute(
        fit,
        observations() if task == "regression" else sites(),
        run_id="saved",
        config_id=fit.digest(),
        runtime_digest="b" * 64,
    )
    assert bundle
    model = sha256(bundle).hexdigest()
    source = future_source()
    counts = inspect_batch(spec, source)
    raw = score(spec, source, fit_spec=fit, bundle=bundle, model_digest=model)
    _check_panel(raw, counts)
    batch = read_batch(raw)
    assert isinstance(batch, TabularBatch) and batch.task == task
    state = json.loads(bundle)
    x = (np.arange(30) * 7 - state["center"][0]) / state["scale"][0]
    if task == "regression":
        expected = x * state["weights"][0] + state["intercept"]
    else:
        centers = np.array(state["centers"]["candidate"]).ravel()
        expected = np.abs(x[:, None] - centers).argmin(axis=1)
    assert [row.value for row in batch.rows] == pytest.approx(expected)
    report = assemble_analysis(
        run_id="scored",
        spec=spec,
        config_id=spec.digest(),
        source_digest=sha256(source).hexdigest(),
        runtime_digest="b" * 64,
        model_digest=model,
        panel=raw,
        elapsed_seconds=0,
    )
    assert report.task == task and report.data.score == 30 and not report.metrics
    assert report.decision.verdict == "unavailable" and "future1" not in report.model_dump_json()
    for altered in [bundle + b" ", bundle.replace(b'"scale":', b'"other":')]:
        with pytest.raises(ValueError):
            score(spec, source, fit_spec=fit, bundle=altered, model_digest=model)
    with pytest.raises(ValueError):
        score(
            spec,
            source.replace(b"1994-04", b"1994-01"),
            fit_spec=fit,
            bundle=bundle,
            model_digest=model,
        )
    with pytest.raises(ValueError):
        score(
            spec, source.replace(b"Load", b"New"), fit_spec=fit, bundle=bundle, model_digest=model
        )
