"""Transactional prediction sets with digest-checked, same-run idempotency."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from ml_framework.outputs import normalize_predictions, prediction_digest

from .duckdb_store import RunOutputLayout, RunOutputStore

LAYOUT = RunOutputLayout(
    sets_table="prediction_sets",
    rows_table="prediction_rows",
    columns=(("row_key", "VARCHAR"), ("predicted_label", "INTEGER"), ("probability", "DOUBLE")),
    row_key=("row_key",),
    conflict_message="same-run prediction conflict or corrupted persisted rows",
)


class PredictionStore(RunOutputStore):
    """Classification predictions (label and probability) per model, version and run."""

    def __init__(self, database: Path) -> None:
        """Open (or create) the prediction tables in ``database``."""
        super().__init__(database, LAYOUT)

    def prepare(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Check and normalize the prediction rows."""
        return normalize_predictions(frame)

    def digest(self, frame: pd.DataFrame) -> str:
        """The prediction digest of ``frame``."""
        return prediction_digest(frame)
