"""Forecast serving outputs deliberately contain no invented actuals or accuracy scales."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from ml_framework.data import row_key

from .duckdb_store import RunOutputLayout, RunOutputStore

COLUMNS = ["unique_id", "cutoff", "ds", "horizon_step", "prediction"]


def serving_digest(frame: pd.DataFrame) -> str:
    """The digest of released forecast rows, after checking their schema and keys.

    Raises:
        ValueError: the columns, keys or predictions are invalid.
    """
    if list(frame.columns) != COLUMNS or frame.empty or frame.isna().any().any():
        raise ValueError("invalid serving forecast schema")
    if (
        frame.duplicated(["unique_id", "cutoff", "ds"]).any()
        or (frame.ds <= frame.cutoff).any()
        or (frame.horizon_step < 1).any()
        or not np.isfinite(frame.prediction).all()
    ):
        raise ValueError("invalid serving forecast keys or predictions")
    digest = hashlib.sha256(b"ml-serving-forecast-v1\n")
    for row in frame.sort_values(["unique_id", "cutoff", "ds"]).itertuples(index=False, name=None):
        digest.update(row_key(row).encode() + b"\n")
    return digest.hexdigest()


LAYOUT = RunOutputLayout(
    sets_table="serving_forecast_sets",
    rows_table="serving_forecast_rows",
    columns=(
        ("unique_id", "VARCHAR"),
        ("cutoff", "TIMESTAMPTZ"),
        ("ds", "TIMESTAMPTZ"),
        ("horizon_step", "INTEGER"),
        ("prediction", "DOUBLE"),
    ),
    row_key=("unique_id", "cutoff", "ds"),
    conflict_message="serving forecast conflict or corruption",
)


class ServingForecastStore(RunOutputStore):
    """Released forecast rows (predictions only) per model, version and run."""

    def __init__(self, database: Path) -> None:
        """Open (or create) the serving forecast tables in ``database``."""
        super().__init__(database, LAYOUT)

    def digest(self, frame: pd.DataFrame) -> str:
        """The serving digest of ``frame``."""
        return serving_digest(frame)
