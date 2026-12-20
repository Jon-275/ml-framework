"""Balanced multi-series rolling-origin validation with fixed cohorts and audit reserve."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Annotated

import numpy as np
import pandas as pd
from ml_contracts import AlgorithmSpec, Contract, DatasetSpec, ForecastSpec, canonical_digest
from pydantic import Field

from .data import normalize, row_key
from .forecast_models import FREQUENCIES, Forecaster, make_forecaster


class BacktestPlan(Contract):
    """Reserve audit steps and set the training window and spacing between origins."""

    audit_steps: Annotated[int, Field(ge=1)]
    training_window: Annotated[int, Field(ge=2)] = 672
    step_size: Annotated[int, Field(ge=1)] | None = None


@dataclass(frozen=True)
class ForecastArtifact:
    algorithm: AlgorithmSpec
    forecast: ForecastSpec
    cutoffs: tuple[pd.Timestamp, ...]
    models: tuple[Forecaster, ...]


@dataclass(frozen=True)
class BacktestResult:
    rows: pd.DataFrame
    candidate_artifact: ForecastArtifact
    baseline_artifact: ForecastArtifact
    excluded_zero_scale_series: tuple[str, ...]
    panel_digest: str
    development_rows: int
    audit_rows_reserved: int
    training_counts: tuple[int, ...]


def panel_from_dataset(
    frame: pd.DataFrame, dataset: DatasetSpec, forecast: ForecastSpec
) -> pd.DataFrame:
    normalized = normalize(frame, dataset)
    if forecast.time_column != dataset.time_column or forecast.target != dataset.target:
        raise ValueError("forecast and dataset time/target do not match")
    if dataset.split.strategy != "temporal" or forecast.series_column not in dataset.entity_columns:
        raise ValueError("forecast panel needs temporal splitting and a series entity")
    if forecast.future_features:
        raise ValueError("external future covariates are not implemented")
    panel = normalized[[forecast.series_column, forecast.time_column, forecast.target]].copy()
    panel.columns = ["unique_id", "ds", "y"]
    # Avoid changing the meaning of integer-vs-string identifiers silently.
    if not panel.unique_id.map(lambda value: isinstance(value, str)).all():
        raise ValueError("forecast series IDs must currently be strings")
    panel["y"] = panel.y.astype(float)
    if panel.y.isna().any() or not np.isfinite(panel.y).all():
        raise ValueError("forecast targets must be complete and finite")
    if panel.duplicated(["unique_id", "ds"]).any():
        raise ValueError("duplicate series/timestamp")
    return panel.sort_values(["unique_id", "ds"]).reset_index(drop=True)


def validate_grid(panel: pd.DataFrame, forecast: ForecastSpec) -> pd.DatetimeIndex:
    if panel.empty:
        raise ValueError("empty forecast panel")
    starts, ends, grids = [], [], []
    for _, group in panel.groupby("unique_id", sort=True):
        actual = pd.DatetimeIndex(group.ds)
        expected = pd.date_range(actual.min(), actual.max(), freq=FREQUENCIES[forecast.frequency])
        if not actual.equals(expected):
            raise ValueError("each forecast series must have a complete regular calendar")
        starts.append(actual[0])
        ends.append(actual[-1])
        grids.append(actual)
    if len(set(starts)) != 1 or len(set(ends)) != 1:
        raise ValueError("forecast series must share a balanced calendar")
    return grids[0]


def forecast_rows_digest(frame: pd.DataFrame) -> str:
    required = [
        "unique_id",
        "cutoff",
        "ds",
        "horizon_step",
        "actual",
        "prediction",
        "baseline",
        "scale",
    ]
    if list(frame.columns) != required or frame.empty:
        raise ValueError("invalid forecast output schema")
    if frame[required].isna().any().any() or frame.duplicated(["unique_id", "cutoff", "ds"]).any():
        raise ValueError("forecast output has missing values or duplicate keys")
    for name in ("actual", "prediction", "baseline", "scale"):
        if not np.isfinite(frame[name].to_numpy(dtype=float)).all():
            raise ValueError("nonfinite forecast output")
    if (
        (frame.scale <= 0).any()
        or (frame.horizon_step < 1).any()
        or (frame.ds <= frame.cutoff).any()
    ):
        raise ValueError("invalid forecast scale, origin or horizon")
    digest = hashlib.sha256(b"ml-forecast-rows-v1\n")
    for row in frame.sort_values(["unique_id", "cutoff", "ds"]).itertuples(index=False, name=None):
        digest.update(row_key(row).encode() + b"\n")
    return digest.hexdigest()


def _checked_predictions(model: Forecaster, expected: pd.DataFrame, horizon: int) -> pd.DataFrame:
    result = model.predict(horizon)
    if set(result.columns) != {"unique_id", "ds", "prediction"}:
        raise ValueError("forecaster returned an invalid output schema")
    if result.duplicated(["unique_id", "ds"]).any():
        raise ValueError("forecaster returned duplicate keys")
    if len(result) != len(expected):
        raise ValueError("forecaster returned incomplete predictions")
    joined = expected[["unique_id", "ds"]].merge(
        result, on=["unique_id", "ds"], how="left", validate="one_to_one"
    )
    if joined.prediction.isna().any() or not np.isfinite(joined.prediction).all():
        raise ValueError("forecaster output does not cover the expected target grid")
    return joined


def forecast_window(
    panel: pd.DataFrame,
    grid: pd.DatetimeIndex,
    train_end: int,
    forecast: ForecastSpec,
    plan: BacktestPlan,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp, dict[str, float]]:
    """Reconstruct a fold without fitting or consulting model predictions."""
    season = forecast.seasonal_periods[0] if forecast.seasonal_periods else 1
    training_grid = grid[max(0, train_end - plan.training_window) : train_end]
    target_grid = grid[train_end : train_end + forecast.horizon]
    train = panel[panel.ds.isin(training_grid)].copy()
    expected = panel[panel.ds.isin(target_grid)].copy()
    cutoff = training_grid[-1]
    scales = {}
    for name, group in train.groupby("unique_id", sort=True):
        y = group.y.to_numpy(dtype=float)
        scales[str(name)] = float(np.mean(np.abs(y[season:] - y[:-season])))
    if any(scale <= 0 or not np.isfinite(scale) for scale in scales.values()):
        raise ValueError("MASE scale became zero on the fixed evaluation cohort")
    return train, expected, cutoff, scales


def backtest_windows(
    frame: pd.DataFrame, dataset: DatasetSpec, forecast: ForecastSpec, plan: BacktestPlan
) -> tuple[pd.DataFrame, pd.DatetimeIndex, list[int], tuple[str, ...]]:
    """Resolve the fixed training cohort, calendar, target starts and excluded series."""
    panel = panel_from_dataset(frame, dataset, forecast)
    grid = validate_grid(panel, forecast)
    season = forecast.seasonal_periods[0] if forecast.seasonal_periods else 1
    step = plan.step_size or forecast.horizon
    if step < forecast.horizon:
        raise ValueError("overlapping validation windows are not supported in v1")
    end = len(grid) - plan.audit_steps
    first_end = end - forecast.horizon - (forecast.backtest_windows - 1) * step
    if first_end < 2 * season or plan.training_window < 2 * season:
        raise ValueError("insufficient pre-origin training history")
    fold_ends = [first_end + i * step for i in range(forecast.backtest_windows)]
    first_grid = grid[max(0, first_end - plan.training_window) : first_end]
    initial = panel[panel.ds.isin(first_grid)]
    initial_scales = {}
    for name, group in initial.groupby("unique_id", sort=True):
        y = group.y.to_numpy(dtype=float)
        initial_scales[str(name)] = float(np.mean(np.abs(y[season:] - y[:-season])))
    included = sorted(name for name, scale in initial_scales.items() if scale > 0)
    excluded = tuple(sorted(set(initial_scales) - set(included)))
    if not included:
        raise ValueError("all series have zero MASE scale in first-origin training history")
    panel = panel[panel.unique_id.isin(included)].copy()
    return panel, grid, fold_ends, excluded


def forecast_panel_digest(
    rows: pd.DataFrame,
    dataset: DatasetSpec,
    forecast: ForecastSpec,
    plan: BacktestPlan,
    excluded: tuple[str, ...],
) -> str:
    """Bind the exact scored observations, in origin, series and target order."""
    # Same panel identity for every candidate; includes origins, actual targets,
    # scale policy and expected keys. Predictions are deliberately excluded.
    identities = rows.drop(columns=["prediction", "baseline"])
    panel_hash = hashlib.sha256(b"ml-forecast-panel-v1\n" + forecast.digest().encode() + b"\n")
    for row in identities.itertuples(index=False, name=None):
        panel_hash.update(row_key(row).encode() + b"\n")
    return canonical_digest(
        {
            "panel": panel_hash.hexdigest(),
            "plan": plan.digest(),
            "excluded": list(excluded),
            "dataset": dataset.digest(),
        }
    )


def rolling_backtest(
    frame: pd.DataFrame,
    dataset: DatasetSpec,
    forecast: ForecastSpec,
    algorithm: AlgorithmSpec,
    baseline: AlgorithmSpec,
    plan: BacktestPlan,
) -> BacktestResult:
    # Validate capabilities/parameters before any fit. Each fold gets a fresh instance.
    make_forecaster(algorithm, forecast)
    make_forecaster(baseline, forecast)
    panel, grid, fold_ends, excluded = backtest_windows(frame, dataset, forecast, plan)
    outputs, models, baselines, cutoffs, training_counts = [], [], [], [], []
    for train_end in fold_ends:
        train, expected, cutoff, scales = forecast_window(panel, grid, train_end, forecast, plan)
        model, reference = make_forecaster(algorithm, forecast), make_forecaster(baseline, forecast)
        model.fit(train)
        reference.fit(train)
        prediction = _checked_predictions(model, expected, forecast.horizon)
        reference_prediction = _checked_predictions(reference, expected, forecast.horizon)
        rows = expected.rename(columns={"y": "actual"})[["unique_id", "ds", "actual"]].merge(
            prediction, on=["unique_id", "ds"], validate="one_to_one"
        )
        rows = rows.merge(
            reference_prediction.rename(columns={"prediction": "baseline"}),
            on=["unique_id", "ds"],
            validate="one_to_one",
        )
        rows["cutoff"] = cutoff
        rows["horizon_step"] = rows.groupby("unique_id", sort=False).cumcount() + 1
        rows["scale"] = rows.unique_id.map(scales)
        outputs.append(
            rows[
                [
                    "unique_id",
                    "cutoff",
                    "ds",
                    "horizon_step",
                    "actual",
                    "prediction",
                    "baseline",
                    "scale",
                ]
            ]
        )
        models.append(model)
        baselines.append(reference)
        cutoffs.append(cutoff)
        training_counts.append(len(train))
    rows = pd.concat(outputs, ignore_index=True)
    forecast_rows_digest(rows)
    panel_digest = forecast_panel_digest(rows, dataset, forecast, plan, excluded)
    end, series = len(grid) - plan.audit_steps, len(excluded) + panel.unique_id.nunique()
    return BacktestResult(
        rows,
        ForecastArtifact(algorithm, forecast, tuple(cutoffs), tuple(models)),
        ForecastArtifact(baseline, forecast, tuple(cutoffs), tuple(baselines)),
        excluded,
        panel_digest,
        end * series,
        plan.audit_steps * series,
        tuple(training_counts),
    )
