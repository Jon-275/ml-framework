"""A cached score must identify the exact release, forecast grid and actual fit."""

import json
import sqlite3
from datetime import timedelta
from pathlib import Path

import pytest
from ml_contracts import ForecastEvaluationRecord
from ml_delivery import serving
from ml_delivery.forecast_demo import forecast_model, forecast_policy, synthetic_panel
from ml_delivery.forecast_runner import run_forecast
from ml_delivery.public_data import freeze_public
from ml_delivery.releases import freeze_reference, promote_run
from ml_framework.forecasting import BacktestPlan


def test_forecast_lineage(tmp_path: Path) -> None:
    spec, frame = synthetic_panel(3, 1008)
    frame.loc[frame.series_id == "meter-002", "load_kw"] = 1.0
    end = frame.model_time.max().to_pydatetime()
    snapshot = freeze_public(tmp_path, spec, frame, {}, end)["database_snapshot"]
    draft = forecast_model(spec, "mlforecast-random-forest")
    policy = forecast_policy(min_events=10)
    plan = BacktestPlan(audit_steps=168)
    run_forecast(tmp_path, draft, policy, snapshot, "draft", plan)
    model = freeze_reference(tmp_path, draft, policy, "draft")
    run_forecast(tmp_path, model, policy, snapshot, "fit", plan)
    release = promote_run(tmp_path, model, policy, "fit")
    assert release.activated and release.candidate
    panel = release.candidate.evaluation
    assert isinstance(panel, ForecastEvaluationRecord)
    prior = serving.score_active(tmp_path, model.model_id, snapshot, "old")
    origin = end + timedelta(hours=24)
    args = (tmp_path, model.model_id, snapshot, "later", origin)
    result = serving.score_active(*args)
    assert prior.prediction_rows == result.prediction_rows == 48

    def replace(payload: str) -> None:
        with sqlite3.connect(tmp_path / "control.sqlite") as db:
            db.execute("UPDATE runs SET result_json=? WHERE run_id='later'", [payload])

    with sqlite3.connect(tmp_path / "control.sqlite") as db:
        (saved,) = db.execute("SELECT result_json FROM runs WHERE run_id='later'").fetchone()
    replace(saved.replace('"later"', '"old"'))
    with pytest.raises(ValueError, match="evidence"):
        serving.score_active(*args)
    replace(saved)
    record = serving.score_with_detail(*args)
    assert record.result == result and record.detail
    detail = record.detail
    assert detail.fit_cutoff == panel.folds[-1].cutoff < end
    assert detail.excluded == ("meter-002",)
    assert detail.snapshot_as_of == end < result.forecast_origin
    assert detail.issued_at.tzinfo and detail.result_digest == result.digest()
    earlier = serving.score_with_detail(tmp_path, model.model_id, snapshot, "old")
    assert earlier.detail and earlier.detail.output_keys != detail.output_keys
    for wrong in (
        earlier.model_dump_json(),
        result.model_dump_json(),
        saved.replace(detail.output_keys, "0" * 64),
        saved.replace(json.loads(saved)["detail"]["issued_at"], "2000-01-01T00:00:00Z"),
    ):
        replace(wrong)
        with pytest.raises(ValueError):
            serving.score_active(*args)
    replace(saved)
    assert serving.score_with_detail(*args) == record
    assert json.loads(saved)["detail"]["version"] == "1"
