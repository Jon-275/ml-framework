"""Synthetic panel preparation and task/algorithm model composition."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from ml_adapters import DuckDBSource, FileSource, SnapshotStore, replace_source
from ml_adapters.control import coordinator_lock
from ml_contracts import AlgorithmSpec, DatasetSpec, ForecastSpec, ModelContract, PromotionPolicy
from ml_contracts.base import SafeValueError
from ml_contracts.promotion import DEFAULT_MIN_EVENTS
from ml_framework import algorithm_catalog, table_digest
from ml_framework.forecast_models import forecaster_id


def panel_spec(dataset_id: str = "synthetic-panel") -> DatasetSpec:
    return DatasetSpec.model_validate_json(
        json.dumps(
            {
                "dataset_id": dataset_id,
                "columns": [
                    {"name": "series_id", "dtype": "string"},
                    {"name": "model_time", "dtype": "datetime"},
                    {"name": "load_kw", "dtype": "float", "availability": "after_outcome"},
                    {"name": "hour", "dtype": "integer", "availability": "known_future"},
                ],
                "features": ["hour"],
                "target": "load_kw",
                "primary_key": ["series_id", "model_time"],
                "entity_columns": ["series_id"],
                "time_column": "model_time",
                "split": {"strategy": "temporal"},
            }
        )
    )


def synthetic_panel(
    series: int = 3, periods: int = 1008, seed: int = 7
) -> tuple[DatasetSpec, pd.DataFrame]:
    if not 1 <= series <= 20 or not 96 <= periods <= 18000 or series * periods > 1_000_000:
        raise ValueError("synthetic panel requires 1..20 series, 96..18000 periods, <=1000000 rows")
    rng = np.random.default_rng(seed)
    time = pd.date_range("2020-01-01", periods=periods, freq="h", tz="UTC")
    x = np.arange(periods)
    frames = []
    for index in range(series):
        y = (
            20
            + index * 4
            + 0.002 * x
            + 3 * np.sin(2 * np.pi * x / 24)
            + np.sin(2 * np.pi * x / 168)
            + rng.normal(0, 0.15, periods)
        )
        frames.append(
            pd.DataFrame(
                {
                    "series_id": f"meter-{index:03d}",
                    "model_time": time,
                    "load_kw": np.round(y, 8),
                    "hour": time.hour,
                }
            )
        )
    return panel_spec(), pd.concat(frames, ignore_index=True)


def prepare_forecast_demo(
    workspace: Path, series: int = 3, periods: int = 1008, seed: int = 7
) -> dict[str, str]:
    """Freeze a synthetic hourly panel and return the workspace snapshot identifiers."""
    spec, frame = synthetic_panel(series, periods, seed)
    with coordinator_lock(workspace):
        directory = workspace / "sources"
        directory.mkdir(exist_ok=True)
        identity = f"synthetic-panel-v1-{series}-{periods}-{seed}"
        csv = directory / (identity + ".csv")
        if csv.exists():
            if table_digest(FileSource(csv).read(spec), spec) != table_digest(frame, spec):
                raise ValueError("existing synthetic panel conflicts with requested source")
        else:
            frame.to_csv(csv, index=False)
        database = workspace / "analytics.duckdb"
        replace_source(database, "synthetic_forecast_series", frame, spec)
        store = SnapshotStore(workspace / "snapshots")
        preparation = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        as_of = frame.model_time.max().to_pydatetime()
        csv_id, db_id = identity + "-csv", identity + "-db"
        first = store.freeze(
            FileSource(csv),
            spec,
            csv_id,
            source_version=identity,
            preparation_revision=preparation,
            as_of=as_of,
        )
        second = store.freeze(
            DuckDBSource(database, "synthetic_forecast_series"),
            spec,
            db_id,
            source_version=identity,
            preparation_revision=preparation,
            as_of=as_of,
        )
        if first.logical_digest != second.logical_digest:
            raise ValueError("forecast file/database inputs are not equivalent")
        return {
            "csv_snapshot": csv_id,
            "database_snapshot": db_id,
            "logical_digest": first.logical_digest,
        }


def forecast_algorithm(name: str) -> AlgorithmSpec:
    """The forecasting contract for ``name``, written under its canonical catalog id.

    ``name`` is a catalog forecasting id or an old spelling of one
    (``statsforecast.autoets``); the version is the catalog library's.

    Raises:
        UnknownForecasterError: ``name`` is not a forecaster ``make_forecaster``
            builds (a ``ValueError``).
    """
    algorithm_id = forecaster_id(name)
    return AlgorithmSpec(
        algorithm_id=algorithm_id,
        implementation_version=algorithm_catalog.library_version(algorithm_id),
        task="forecasting",
        capabilities=("forecast",),
    )


def forecast_model(
    dataset: DatasetSpec,
    algorithm: str = "autoets",
    horizon: int = 24,
    windows: int = 3,
    model_id: str = "electricity-forecast",
) -> ModelContract:
    """Describe the forecaster, prediction horizon and validation windows for the panel."""
    forecast = ForecastSpec(
        series_column="series_id",
        time_column="model_time",
        target="load_kw",
        frequency="hourly",
        horizon=horizon,
        seasonal_periods=(24, 168),
        backtest_windows=windows,
    )
    return ModelContract(
        model_id=model_id,
        model_version="0.1.0",
        lifecycle="draft",
        intended_use="Historical multi-series forecasting demonstration.",
        prohibited_uses=("live_operational_decisions",),
        dataset=dataset,
        algorithm=forecast_algorithm(algorithm),
        forecast=forecast,
        promotion_policy_ref=model_id + "-accuracy-v1",
    )


#: Scored forecast rows the electricity promotion test needs: its 24-hour
#: backtest scores 1,440 rows (20 series, 3 origins) and the 168-hour one
#: 10,080, so 1,000.
FORECAST_MIN_EVENTS = 1_000


#: The demo's smallest MASE gain worth an activation. On the default panel (3
#: series, 3 windows, a 24-hour horizon: 216 scored rows) the series bootstrap
#: of AutoARIMA's gain over seasonal naive (0.3162, lower bound 0.2199 at
#: alpha 0.05) has a standard error of about 0.05 MASE, so a smaller gain is noise.
DEMO_FORECAST_MINIMUM_IMPROVEMENT = 0.05


def demo_forecast_policy(
    series: int, windows: int, horizon: int, model_id: str = "electricity-forecast"
) -> PromotionPolicy:
    """The ``forecast-demo`` promotion policy, sized to the panel the demo will score.

    The demo scores ``series * windows * horizon`` rows. The policy needs the
    safe default of 100 events, with a minimum gain of
    :data:`DEMO_FORECAST_MINIMUM_IMPROVEMENT`.

    Raises:
        ValueError: the panel scores fewer rows than 100, so no candidate
            could ever pass: the message says how to enlarge it.
    """
    rows = series * windows * horizon
    if rows < DEFAULT_MIN_EVENTS:
        raise SafeValueError(
            f"the demo panel scores {series} series x {windows} windows x {horizon} hours "
            f"= {rows} rows, fewer than the {DEFAULT_MIN_EVENTS} events the promotion test "
            "needs, so no forecaster could ever be promoted; raise --series or --windows"
        )
    return forecast_policy(
        model_id,
        min_events=DEFAULT_MIN_EVENTS,
        minimum_improvement=DEMO_FORECAST_MINIMUM_IMPROVEMENT,
    )


def forecast_policy(
    model_id: str = "electricity-forecast",
    *,
    min_events: int = FORECAST_MIN_EVENTS,
    minimum_improvement: float = 0.01,
) -> PromotionPolicy:
    """The D3 promotion policy of a forecaster: MASE, bootstrapped over series."""
    return PromotionPolicy(
        schema_version=PromotionPolicy.CURRENT_SCHEMA_VERSION,
        policy_id=model_id + "-accuracy-v1",
        model_id=model_id,
        task="forecasting",
        metric="mase",
        direction="minimize",
        min_events=min_events,
        minimum_improvement=minimum_improvement,
    )
