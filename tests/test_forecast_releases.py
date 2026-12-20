import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import duckdb
import pandas as pd
import pytest
from ml_adapters import SnapshotStore
from ml_adapters.registry import ReleaseRegistry
from ml_adapters.serving_forecasts import ServingForecastStore
from ml_contracts import ForecastEvaluationRecord, RetrainingConfig
from ml_delivery import releases, serving
from ml_delivery.demo import demo_model, demo_policy, prepare_demo
from ml_delivery.forecast_demo import forecast_model, forecast_policy, synthetic_panel
from ml_delivery.forecast_runner import run_forecast
from ml_delivery.public_data import freeze_public
from ml_delivery.releases import freeze_reference, promote_run
from ml_delivery.runner import run_experiment
from ml_delivery.scheduling import Scheduler, ScheduleSpec
from ml_delivery.serving import score_active
from ml_framework.forecasting import BacktestPlan, ForecastArtifact
from ml_framework.frozen_forecast import frozen_forecast


def test_binary_automatic_activation_and_active_scoring(tmp_path: Path) -> None:
    """Binary automatic activation and active scoring."""
    prepared = prepare_demo(tmp_path, 180)
    snapshot = prepared["database_snapshot"]
    spec = SnapshotStore(tmp_path / "snapshots").load(snapshot)[0].spec
    draft = demo_model(spec)
    run_experiment(tmp_path, draft, demo_policy(min_events=10), snapshot, "reference")
    model = freeze_reference(tmp_path, draft, demo_policy(min_events=10), "reference")
    result = run_experiment(tmp_path, model, demo_policy(min_events=10), snapshot, "classifier")
    receipt = promote_run(tmp_path, model, demo_policy(min_events=10), "classifier")
    assert receipt.activated and receipt.candidate is not None
    assert receipt.candidate.artifact_sha256 == result.artifact_sha256
    score = score_active(tmp_path, model.model_id, snapshot, "active-binary")
    assert score.prediction_rows == 180
    assert score.artifact_sha256 == result.artifact_sha256


def test_forecast_exact_artifact_activation_and_older_incumbent_fit_evidence(
    tmp_path: Path,
) -> None:
    """Forecast exact artifact activation and older incumbent fit evidence."""
    spec, full = synthetic_panel(2, 1032)
    end = full.model_time.sort_values().unique()[1007]
    first_frame = full[full.model_time <= end]
    first = freeze_public(
        tmp_path, spec, first_frame, {"fixture": "initial"}, pd.Timestamp(end).to_pydatetime()
    )
    model = forecast_model(spec, "mlforecast-random-forest")
    policy = forecast_policy(min_events=10)
    plan = BacktestPlan(audit_steps=168)
    run_forecast(tmp_path, model, policy, first["database_snapshot"], "reference", plan)
    model = freeze_reference(tmp_path, model, policy, "reference")
    run = run_forecast(tmp_path, model, policy, first["database_snapshot"], "initial", plan)
    activated = promote_run(tmp_path, model, policy, "initial")
    assert activated.activated and activated.candidate is not None
    assert activated.candidate.artifact_sha256 == run.candidate.artifact_sha256
    newer = freeze_public(
        tmp_path, spec, full, {"fixture": "next-day"}, full.model_time.max().to_pydatetime()
    )
    contender = model.model_copy(update={"algorithm": forecast_model(spec, "autoets").algorithm})
    next_run = run_forecast(
        tmp_path, contender, policy, newer["database_snapshot"], "next-day", plan
    )
    compared = promote_run(tmp_path, contender, policy, "next-day")
    reference = compared.reference_evaluation
    assert isinstance(reference, ForecastEvaluationRecord)
    assert reference.artifact_sha256 == activated.candidate.artifact_sha256
    assert reference.panel_digest == next_run.candidate.panel_digest
    last = reference.folds[-1]
    assert last.trained_through is not None and last.trained_through < last.cutoff
    assert all(
        fold.trained_through is not None and fold.trained_through <= fold.cutoff
        for fold in reference.folds
    )
    scored = score_active(tmp_path, model.model_id, newer["database_snapshot"], "future-batch")
    assert scored.prediction_rows == 48
    rows = ServingForecastStore(tmp_path / "analytics.duckdb").read(
        model.model_id, model.model_version, "future-batch"
    )
    assert (rows.ds > full.model_time.max()).all()
    assert "actual" not in rows and "baseline" not in rows
    assert (
        score_active(tmp_path, model.model_id, newer["database_snapshot"], "future-batch") == scored
    )
    with duckdb.connect(str(tmp_path / "analytics.duckdb")) as conn:
        conn.execute(
            "UPDATE serving_forecast_rows SET prediction=prediction+1 WHERE run_id='future-batch'"
        )
    with pytest.raises(ValueError, match="no longer matches"):
        score_active(tmp_path, model.model_id, newer["database_snapshot"], "future-batch")


def test_historical_forecast_schedule_recovers_with_no_double_activation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Historical forecast schedule recovers with no double activation."""
    spec, frame = synthetic_panel(2, 1104)
    prepared = freeze_public(
        tmp_path,
        spec,
        frame,
        {"fixture": "forecast-replay"},
        frame.model_time.max().to_pydatetime(),
    )
    model = forecast_model(spec, "mlforecast-random-forest", windows=2)
    schedule = ScheduleSpec(
        schedule_id="forecast-daily",
        model=model,
        policy=forecast_policy(min_events=10),
        source_snapshot=prepared["database_snapshot"],
        starts_at=datetime(2020, 2, 4, tzinfo=UTC),
        timezone="UTC",
        local_hour=0,
        mode="historical-replay",
        forecast_plan=BacktestPlan(audit_steps=24),
        # Each replayed day adds two labelled rows (one per series).
        retraining=RetrainingConfig(min_samples=1),
    )
    worker = Scheduler(tmp_path)
    snapshot = worker._snapshot(schedule, schedule.starts_at)
    assert snapshot and schedule.policy and schedule.forecast_plan
    run_forecast(tmp_path, model, schedule.policy, snapshot, "reference", schedule.forecast_plan)
    model = freeze_reference(tmp_path, model, schedule.policy, "reference")
    schedule = schedule.model_copy(update={"model": model})
    worker.register(schedule)
    result = worker.tick(schedule.starts_at)
    assert result[0]["state"] == "succeeded"
    release = result[0]["release"]
    assert isinstance(release, dict) and release["activated"]
    active = ReleaseRegistry(tmp_path / "control.sqlite").active(model.model_id)
    assert active is not None
    next_result = worker.tick(schedule.starts_at + timedelta(days=1))
    assert next_result[0]["state"] == "succeeded"
    assert worker.tick(schedule.starts_at + timedelta(days=1)) == []
    latest = ReleaseRegistry(tmp_path / "control.sqlite").active(model.model_id)
    assert latest is not None and latest.generation >= active.generation


def test_registry_transaction_rejects_stale_active_generation(tmp_path: Path) -> None:
    """Registry transaction rejects stale active generation."""
    prepared = prepare_demo(tmp_path, 180)
    snapshot = prepared["database_snapshot"]
    spec = SnapshotStore(tmp_path / "snapshots").load(snapshot)[0].spec
    draft = demo_model(spec)
    run_experiment(tmp_path, draft, demo_policy(min_events=10), snapshot, "reference")
    model = freeze_reference(tmp_path, draft, demo_policy(min_events=10), "reference")
    run_experiment(tmp_path, model, demo_policy(min_events=10), snapshot, "candidate")
    receipt = promote_run(tmp_path, model, demo_policy(min_events=10), "candidate")
    registry = ReleaseRegistry(tmp_path / "control.sqlite")
    altered = receipt.model_copy(update={"operation_id": "stale-write"})
    with pytest.raises(ValueError, match="generation changed"):
        registry.apply(altered, "different-binding", None)
    assert registry.active(model.model_id) == receipt.active
    with sqlite3.connect(tmp_path / "control.sqlite") as conn:
        assert (
            conn.execute(
                "SELECT count(*) FROM release_events WHERE operation_id='stale-write'"
            ).fetchone()[0]
            == 0
        )


def test_frozen_population_and_unspent_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Never pin a rejected roster, even after earlier failures with the same ID."""
    spec, frame = synthetic_panel(3, 1008)
    frame.loc[frame.series_id == "meter-002", "load_kw"] = 1.0
    cutoff = frame.model_time.max().to_pydatetime()
    snap = freeze_public(tmp_path, spec, frame, {"name": "input"}, cutoff)["database_snapshot"]
    draft, policy = forecast_model(spec, "mlforecast-random-forest"), forecast_policy(min_events=10)
    plan = BacktestPlan(audit_steps=168)
    run_forecast(tmp_path, draft, policy, snap, "base", plan)
    model = freeze_reference(tmp_path, draft, policy, "base")
    run_forecast(tmp_path, model, policy, snap, "fit", plan)

    def extra_series(
        bundle: ForecastArtifact, origin: pd.Timestamp, horizon: int
    ) -> tuple[pd.DataFrame, int]:
        """Return a valid grid plus a hidden extra incumbent series."""
        complete, index = frozen_forecast(bundle, origin, horizon)
        extra = complete[complete.unique_id == "meter-000"].assign(unique_id="unexpected")
        return pd.concat([complete, extra]), index

    with monkeypatch.context() as patch:
        patch.setattr(releases, "frozen_forecast", extra_series)
        with pytest.raises(ValueError, match="cannot cover"):
            promote_run(tmp_path, model, policy, "fit")
    receipt = promote_run(tmp_path, model, policy, "fit")
    assert receipt.activated and receipt.candidate
    evaluation = receipt.candidate.evaluation
    assert isinstance(evaluation, ForecastEvaluationRecord)
    assert evaluation.excluded_zero_scale_series == ("meter-002",)
    for i, bad in enumerate(
        (
            frame.assign(series_id="other-" + frame.series_id, load_kw=frame.load_kw + 100),
            frame[frame.series_id != "meter-000"],
            frame[frame.series_id != "meter-002"],
            frame.replace({"meter-002": "alien"}),
            pd.concat([frame, frame[frame.series_id == "meter-000"].assign(series_id="extra")]),
            frame.drop(index=2),
            frame.assign(model_time=frame.model_time - timedelta(minutes=5)),
        )
    ):
        changed = freeze_public(tmp_path, spec, bad, {"bad": i}, cutoff)["database_snapshot"]
        with pytest.raises(ValueError, match="roster|calendar"):
            score_active(tmp_path, model.model_id, changed, "recover")
    with pytest.raises(ValueError, match="off-grid"):
        score_active(tmp_path, model.model_id, snap, "recover", cutoff + timedelta(seconds=1))
    with ReleaseRegistry(tmp_path / "control.sqlite").journal._connect() as db:
        assert not db.execute("SELECT * FROM scoring_pins WHERE run_id='recover'").fetchall()
    args = (tmp_path, model.model_id, snap, "recover")

    def shifted(
        bundle: ForecastArtifact, origin: pd.Timestamp, horizon: int
    ) -> tuple[pd.DataFrame, int]:
        """Return a grid with plausible row counts but the wrong target clock."""
        result, index = frozen_forecast(bundle, origin, horizon)
        return result.assign(ds=result.ds + timedelta(minutes=7)), index

    with monkeypatch.context() as patch:
        patch.setattr(serving, "frozen_forecast", shifted)
        with pytest.raises(ValueError, match="grid"):
            score_active(*args)
    with duckdb.connect(str(tmp_path / "analytics.duckdb"), read_only=True) as conn:
        for table in ("serving_forecast_rows", "serving_forecast_sets"):
            assert conn.execute(f"SELECT count(*) FROM {table}").fetchone() == (0,)
    valid = score_active(*args)
    assert valid.prediction_rows == 48 and score_active(*args) == valid
    store = ServingForecastStore(tmp_path / "analytics.duckdb")
    rows = store.read(model.model_id, model.model_version, "recover")
    assert set(rows.unique_id) == {"meter-000", "meter-001"}
    for bad in (
        rows.assign(ds=rows.ds + timedelta(hours=1)),
        rows.assign(horizon_step=1),
        rows.replace({"meter-001": "alien"}),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(ServingForecastStore, "read", lambda *_, data=bad: data)
            with pytest.raises(ValueError, match="grid"):
                score_active(*args)
    assert score_active(*args) == valid
