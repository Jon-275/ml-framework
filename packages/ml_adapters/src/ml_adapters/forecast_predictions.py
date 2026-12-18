"""Atomic origin/series/time keyed forecast output and conflict-checked retries."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from ml_framework.forecasting import forecast_rows_digest

from .duckdb_store import RunOutputLayout, RunOutputStore

COLUMNS = ["unique_id", "cutoff", "ds", "horizon_step", "actual", "prediction", "baseline", "scale"]

LAYOUT = RunOutputLayout(
    sets_table="forecast_sets",
    rows_table="forecast_rows",
    columns=(
        ("unique_id", "VARCHAR"),
        ("cutoff", "TIMESTAMPTZ"),
        ("ds", "TIMESTAMPTZ"),
        ("horizon_step", "INTEGER"),
        ("actual", "DOUBLE"),
        ("prediction", "DOUBLE"),
        ("baseline", "DOUBLE"),
        ("scale", "DOUBLE"),
    ),
    row_key=("unique_id", "cutoff", "ds"),
    conflict_message="same-run forecast conflict or corrupted persisted rows",
)


class ForecastStore(RunOutputStore):
    """Backtest forecast rows (with actuals and scales) per model, version and run."""

    def __init__(self, database: Path) -> None:
        """Open (or create) the forecast tables in ``database``."""
        super().__init__(database, LAYOUT)

    def digest(self, frame: pd.DataFrame) -> str:
        """The forecast-rows digest of ``frame``."""
        return forecast_rows_digest(frame)
