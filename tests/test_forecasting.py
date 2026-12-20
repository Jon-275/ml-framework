import json
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple, NoReturn

import duckdb
import numpy as np
import pandas as pd
import pytest
from ml_adapters import SnapshotStore
from ml_adapters.control import RunJournal
from ml_adapters.forecast_predictions import ForecastStore
from ml_contracts import ForecastEvaluationRecord, ModelContract, assess_candidate
from ml_delivery.forecast_demo import (
    forecast_algorithm,
    forecast_model,
    forecast_policy,
    prepare_forecast_demo,
    synthetic_panel,
)
from ml_delivery.forecast_runner import ForecastRunResult, run_forecast
from ml_framework.forecast_models import LibraryForecaster, SeasonalForecaster, make_forecaster
from ml_framework.forecasting import (
    BacktestPlan,
    BacktestResult,
    forecast_rows_digest,
    rolling_backtest,
)
from pydantic import ValidationError


def backtest(
    frame: pd.DataFrame | None = None,
    *,
    algorithm: str = "seasonal-naive",
    horizon: int = 24,
    plan: BacktestPlan | None = None,
) -> BacktestResult:
    """Rolling backtest of ``algorithm`` on a two-meter synthetic panel (or ``frame``)."""
    spec, original = synthetic_panel(2, 336)
    model = forecast_model(spec, algorithm, horizon=horizon, windows=2)
    assert model.forecast is not None
    return rolling_backtest(
        original if frame is None else frame,
        spec,
        model.forecast,
        model.algorithm,
        forecast_algorithm("seasonal-naive"),
        plan or BacktestPlan(audit_steps=24),
    )


def test_origin_history_scales_and_audit_are_separate() -> None:
    """Origin history scales and audit are separate."""
    result = backtest()
    assert len(result.rows) == 96
    assert result.audit_rows_reserved == 48
    assert result.development_rows == 624
    assert result.training_counts == (528, 576)
    assert (result.rows.ds > result.rows.cutoff).all()
    spec, original = synthetic_panel(2, 336)
    for cutoff, fitted in zip(
        result.candidate_artifact.cutoffs, result.candidate_artifact.models, strict=True
    ):
        assert isinstance(fitted, SeasonalForecaster) and fitted._history is not None
        assert fitted._history.ds.max() == cutoff
        assert len(fitted._history) == len(original[original.model_time <= cutoff])
        for name, group in original[original.model_time <= cutoff].groupby("series_id"):
            y = group.load_kw.to_numpy()
            expected = np.abs(y[24:] - y[:-24]).mean()
            measured = result.rows[(result.rows.cutoff == cutoff) & (result.rows.unique_id == name)]
            assert measured.scale.unique() == pytest.approx([expected])
    assert result.rows.prediction.tolist() == result.rows.baseline.tolist()


def test_validation_target_cannot_change_its_own_origin_fit() -> None:
    """Validation target cannot change its own origin fit."""
    _, frame = synthetic_panel(2, 336)
    before = backtest(frame)
    first = before.candidate_artifact.cutoffs[0]
    frame.loc[frame.model_time > first, "load_kw"] += 1_000_000
    after = backtest(frame)
    a = before.rows[before.rows.cutoff == first]
    b = after.rows[after.rows.cutoff == first]
    assert a.prediction.tolist() == b.prediction.tolist()
    assert a.scale.tolist() == b.scale.tolist()
    assert a.actual.tolist() != b.actual.tolist()


def test_audit_targets_never_enter_backtest_or_scale() -> None:
    """Audit targets never enter backtest or scale."""
    _, frame = synthetic_panel(2, 336)
    before = backtest(frame)
    frame.loc[frame.model_time > before.rows.ds.max(), "load_kw"] += 1_000_000
    after = backtest(frame)
    pd.testing.assert_frame_equal(before.rows, after.rows)
    assert before.panel_digest == after.panel_digest


@pytest.mark.parametrize("problem", ["gap", "unbalanced", "duplicate", "missing", "infinite"])
def test_bad_panels_fail(problem: str) -> None:
    """A gap, unbalanced, duplicate, missing or infinite panel is refused."""
    _, frame = synthetic_panel(2, 336)
    if problem == "gap":
        frame = frame.drop(index=100)
    elif problem == "unbalanced":
        frame = frame.drop(index=0)
    elif problem == "duplicate":
        frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    elif problem == "missing":
        frame.loc[0, "load_kw"] = np.nan
    else:
        frame.loc[0, "load_kw"] = np.inf
    with pytest.raises(ValueError):
        backtest(frame)


def test_zero_scale_cohort_is_chosen_from_training_only() -> None:
    """Zero scale cohort is chosen from training only."""
    _, frame = synthetic_panel(2, 336)
    mask = frame.series_id == "meter-000"
    frame.loc[mask, "load_kw"] = 1.0
    # Variability in future targets must not rescue an ineligible series.
    frame.loc[mask & (frame.model_time > frame.model_time.unique()[263]), "load_kw"] = 500
    result = backtest(frame)
    assert result.excluded_zero_scale_series == ("meter-000",)
    assert result.rows.unique_id.unique().tolist() == ["meter-001"]
    frame.loc[:, "load_kw"] = 1.0
    with pytest.raises(ValueError, match="all series have zero"):
        backtest(frame)


@pytest.mark.parametrize(
    "plan",
    [
        BacktestPlan(audit_steps=24, step_size=12),
        BacktestPlan(audit_steps=300),
        BacktestPlan(audit_steps=24, training_window=24),
    ],
)
def test_invalid_origins_are_rejected(plan: BacktestPlan) -> None:
    """Misaligned steps, an audit longer than the panel or a too-short window are refused."""
    with pytest.raises(ValueError):
        backtest(plan=plan)


@pytest.mark.parametrize("algorithm", ["autoets", "autoarima", "mlforecast-random-forest"])
def test_specialized_adapters_produce_exact_grid_and_diagnostics(algorithm: str) -> None:
    """Library adapters fill the exact forecast grid and report their fit warnings."""
    result = backtest(algorithm=algorithm)
    assert len(result.rows) == 96
    assert np.isfinite(result.rows.prediction).all()
    assert all(isinstance(model.fit_warnings, tuple) for model in result.candidate_artifact.models)
    assert result.rows.groupby(["unique_id", "cutoff"]).horizon_step.max().tolist() == [24] * 4


def test_missing_backend_predictions_fail_before_evaluation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing backend predictions fail before evaluation."""
    original = LibraryForecaster.predict

    def incomplete(self: LibraryForecaster, horizon: int) -> pd.DataFrame:
        """The backend's predictions without their first row."""
        return original(self, horizon).iloc[1:]

    monkeypatch.setattr(LibraryForecaster, "predict", incomplete)
    with pytest.raises(ValueError, match="incomplete predictions"):
        backtest(algorithm="autoets")


def test_week_ahead_grid_uses_nonoverlapping_origins() -> None:
    """Week ahead grid uses nonoverlapping origins."""
    spec, frame = synthetic_panel(2, 1008)
    model = forecast_model(spec, "seasonal-naive", horizon=168, windows=3)
    assert model.forecast is not None
    result = rolling_backtest(
        frame,
        spec,
        model.forecast,
        model.algorithm,
        forecast_algorithm("seasonal-naive"),
        BacktestPlan(audit_steps=168),
    )
    assert len(result.rows) == 1008
    assert result.rows.groupby(["unique_id", "ds"]).size().max() == 1
    assert result.audit_rows_reserved == 336


class Completed(NamedTuple):
    """A finished forecast run and what produced it."""

    root: Path
    prepared: dict[str, str]
    model: ModelContract
    plan: BacktestPlan
    result: ForecastRunResult


@pytest.fixture
def completed(tmp_path: Path) -> Completed:
    """A naive forecast run on the demo database snapshot, completed under ``tmp_path``."""
    prepared = prepare_forecast_demo(tmp_path, 2, 336)
    spec = SnapshotStore(tmp_path / "snapshots").load(prepared["csv_snapshot"])[0].spec
    model = forecast_model(spec, "naive", windows=2)
    plan = BacktestPlan(audit_steps=24)
    result = run_forecast(
        tmp_path, model, forecast_policy(), prepared["database_snapshot"], "run", plan
    )
    return Completed(tmp_path, prepared, model, plan, result)


def test_file_database_parity_and_completed_run_reuse(completed: Completed) -> None:
    """File and database snapshots forecast alike; a completed run is reused, not rerun."""
    root, prepared, model, plan, first = completed
    csv = run_forecast(root, model, forecast_policy(), prepared["csv_snapshot"], "csv", plan)
    assert csv.prediction_digest == first.prediction_digest
    assert csv.candidate.score == first.candidate.score
    assert csv.candidate.panel_digest == first.candidate.panel_digest
    cached = run_forecast(
        root, model, forecast_policy(), prepared["database_snapshot"], "run", plan
    )
    assert cached == first
    assert RunJournal(root / "control.sqlite").status("run")["attempts"] == 1
    assert not (root / "active-model.json").exists()


def test_evidence_rejects_false_summary_and_noncomparable_scales(completed: Completed) -> None:
    """Evidence with a false summary is invalid; rescaled evidence is incomparable."""
    *_, first = completed
    data = first.candidate.model_dump(mode="json")
    data["score"] += 1
    with pytest.raises(ValidationError, match="macro-averaged"):
        ForecastEvaluationRecord.model_validate_json(json.dumps(data))
    data = first.baseline.model_dump(mode="json")
    data["folds"][0]["series"][0]["scale"] *= 2
    changed = ForecastEvaluationRecord.model_validate_json(json.dumps(data))
    decision = assess_candidate(
        forecast_policy(), first.candidate, changed, decided_at=datetime.now(UTC)
    )
    assert decision.reason == "incomparable_evidence"


def test_cached_rows_and_artifact_corruption_are_rejected(completed: Completed) -> None:
    """Changed cached rows or artifact bytes stop a rerun of a completed forecast."""
    root, prepared, model, plan, first = completed
    with duckdb.connect(str(root / "analytics.duckdb")) as conn:
        conn.execute("UPDATE forecast_rows SET prediction=prediction+1 WHERE run_id='run'")
    with pytest.raises(ValueError, match="cached forecast rows"):
        run_forecast(root, model, forecast_policy(), prepared["database_snapshot"], "run", plan)
    (root / "artifacts" / (first.candidate.artifact_sha256 + ".joblib")).write_bytes(b"broken")
    with pytest.raises(ValueError, match="artifact bytes"):
        run_forecast(root, model, forecast_policy(), prepared["database_snapshot"], "run", plan)


def test_forecast_interruption_reconciles_output_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Forecast interruption reconciles output commit."""
    prepared = prepare_forecast_demo(tmp_path, 2, 336)
    spec = SnapshotStore(tmp_path / "snapshots").load(prepared["csv_snapshot"])[0].spec
    model = forecast_model(spec, "naive", windows=2)
    plan = BacktestPlan(audit_steps=24)
    original = RunJournal.finish

    def interrupt(*args: object, **kwargs: object) -> NoReturn:
        """Fail every run completion."""
        raise RuntimeError("injected output interruption")

    monkeypatch.setattr(RunJournal, "finish", interrupt)
    with pytest.raises(RuntimeError, match="injected"):
        run_forecast(tmp_path, model, forecast_policy(), prepared["csv_snapshot"], "recover", plan)
    monkeypatch.setattr(RunJournal, "finish", original)
    result = run_forecast(
        tmp_path, model, forecast_policy(), prepared["csv_snapshot"], "recover", plan
    )
    journal = RunJournal(tmp_path / "control.sqlite")
    assert journal.status("recover")["attempts"] == 2
    with journal._connect() as db:
        ((attempt, payload),) = db.execute(
            "SELECT attempt, payload FROM run_inventories WHERE run_id='recover'"
        ).fetchall()
    assert attempt == 2
    assert json.loads(payload)["result_digest"] == result.digest()
    store = ForecastStore(tmp_path / "analytics.duckdb")
    rows = store.read(result.model_id, result.model_version, result.run_id)
    assert len(rows) == 96
    assert forecast_rows_digest(rows) == result.prediction_digest
    changed = rows.copy()
    changed.loc[changed.index == 0, "prediction"] += 1
    with pytest.raises(ValueError, match="conflict"):
        store.write(result.model_id, result.model_version, result.run_id, changed)


def test_forecast_output_transaction_rolls_back(tmp_path: Path) -> None:
    """Forecast output transaction rolls back."""
    store = ForecastStore(tmp_path / "analytics.duckdb")
    rows = backtest().rows
    with duckdb.connect(str(store.database)) as conn:
        conn.execute("CREATE UNIQUE INDEX injected ON forecast_rows(model_id,run_id)")
    with pytest.raises(duckdb.ConstraintException):
        store.write("demo", "v1", "r1", rows)
    with duckdb.connect(str(store.database)) as conn:
        assert conn.execute("SELECT count(*) FROM forecast_sets").fetchall() == [(0,)]
        assert conn.execute("SELECT count(*) FROM forecast_rows").fetchall() == [(0,)]


def test_parameters_and_external_future_features_are_explicit() -> None:
    """Parameters and external future features are explicit."""
    spec, _ = synthetic_panel(2, 336)
    model = forecast_model(spec)
    assert model.forecast is not None
    data = model.algorithm.model_dump(mode="json")
    data["parameters"] = {"unknown": 1}
    with pytest.raises(ValidationError):
        make_forecaster(type(model.algorithm).model_validate_json(json.dumps(data)), model.forecast)
    data = model.forecast.model_dump(mode="json")
    data["future_features"] = ["hour"]
    forecast = type(model.forecast).model_validate_json(json.dumps(data))
    with pytest.raises(ValueError, match="external future"):
        make_forecaster(model.algorithm, forecast)
