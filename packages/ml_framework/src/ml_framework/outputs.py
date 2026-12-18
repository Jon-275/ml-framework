"""Canonical prediction records independent of database dialect."""

from __future__ import annotations

import hashlib
import math

import pandas as pd

PREDICTION_COLUMNS = ["row_key", "predicted_label", "probability"]


def normalize_predictions(frame: pd.DataFrame) -> pd.DataFrame:
    if list(frame.columns) != PREDICTION_COLUMNS or frame.empty:
        raise ValueError("invalid prediction schema or empty predictions")
    result = frame.copy().sort_values("row_key", kind="stable").reset_index(drop=True)
    if result.isna().any().any() or result["row_key"].duplicated().any():
        raise ValueError("prediction keys must be unique and values non-null")
    if not result["row_key"].map(lambda value: isinstance(value, str)).all():
        raise ValueError("prediction row keys must be strings")
    if not result["predicted_label"].isin([0, 1]).all():
        raise ValueError("invalid binary prediction labels")
    if not result["probability"].map(lambda value: math.isfinite(value) and 0 <= value <= 1).all():
        raise ValueError("invalid probability")
    return result


def prediction_digest(frame: pd.DataFrame) -> str:
    from .data import row_key

    normalized = normalize_predictions(frame)
    digest = hashlib.sha256(b"ml-binary-predictions-v1\n")
    for row in normalized.itertuples(index=False, name=None):
        digest.update(row_key((row[0], int(row[1]), float(row[2]))).encode() + b"\n")
    return digest.hexdigest()
